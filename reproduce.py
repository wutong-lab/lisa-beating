#!/usr/bin/env python3
"""Reproduce the LISA beating figures, Table 2 and Appendix A."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os
import logging
import sys

ROOT = Path(__file__).resolve().parent
PANELS = ("Fig1", "Fig2a", "Fig2b", "Fig3", "FigA1")
BASE = ("numpy", "scipy", "matplotlib", "pandas", "astropy")
INFERENCE = ("bilby", "dynesty", "nessai", "torch", "glasflow", "h5py")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)

    def add(name, help_text):
        ap = actions.add_parser(name, help=help_text, description=help_text)
        ap.add_argument(
            "--out",
            type=Path,
            default=ROOT / "results" / name,
            help=f"Output directory (default: results/{name}).",
        )
        return ap

    figures = add(
        "figures",
        "Compute the four main panels and plot the archived Appendix A posterior.",
    )
    redraw = add("redraw", "Replot data saved by a previous figures run.")
    for ap in (figures, redraw):
        ap.add_argument(
            "--panel",
            choices=PANELS,
            nargs="+",
            default=PANELS,
            help="Select panels, e.g. --panel Fig1 Fig3. Default: all five.",
        )
        ap.add_argument(
            "--posterior",
            type=Path,
            help="Use a Bilby result JSON instead of the archived posterior.",
        )
        ap.add_argument(
            "--raw-labels",
            action="store_true",
            help="Use JSON key signs for the two magnifications.",
        )
    figures.add_argument(
        "--exact",
        action="store_true",
        help="Run a direct FFT at all 20,000 grid cells (slow).",
    )
    redraw.add_argument(
        "--source",
        type=Path,
        default=ROOT / "results/figures",
        help="Input NPZ directory.",
    )
    pop = add(
        "population", "Audit the original Table 2 selection and write the event lists."
    )
    pop.add_argument(
        "--catalog",
        type=Path,
        help="Optionally check against the original full, ordered catalog CSV.",
    )
    check = add(
        "check",
        "Re-evaluate the Appendix A likelihood. Requires the inference environment.",
    )
    check.add_argument(
        "--points",
        type=int,
        default=8,
        help="Number of archived rows to check, 1 to 7013.",
    )
    pilot = add(
        "sample-test", "Exercise Nessai with a tiny budget. Discard this posterior."
    )
    sample = add(
        "sample",
        "Start a long, independent Appendix A inference and draw its corner plot.",
    )
    for ap in (pilot, sample):
        ap.add_argument(
            "--seed",
            type=int,
            default=20260604,
            help="Sampler seed. Does not change the simulated noise.",
        )
        ap.add_argument(
            "--pool",
            type=int,
            default=0,
            help="Worker count on Linux with fork. Default 0 runs serially.",
        )
    sample.add_argument(
        "--resume",
        action="store_true",
        help="Resume only your own trusted checkpoints in --out.",
    )
    verify = actions.add_parser(
        "verify",
        help="Check the installation and inputs, optionally compare fresh results.",
    )
    verify.add_argument(
        "--source",
        type=Path,
        help="Validate a complete figures output against the paper benchmarks.",
    )
    return cli


def main():
    cli = parser()
    a = cli.parse_args()
    if sys.version_info[:2] != (3, 11):
        print("This analysis was tested on CPython 3.11.", file=sys.stderr)
    inference = a.action in {"check", "sample-test", "sample"}
    required = BASE + (INFERENCE if inference else ())
    missing = []
    for package in required:
        try:
            version(package)
        except PackageNotFoundError:
            missing.append(package)
    if missing:
        req = "requirements-inference.txt" if inference else "requirements.txt"
        cli.error(f"Missing {', '.join(missing)}. Run python -m pip install -r {req}")
    if a.action == "check" and not 1 <= a.points <= 7013:
        cli.error("--points must be between 1 and 7013")
    if a.action in {"sample", "sample-test"}:
        import multiprocessing as mp

        if not 0 <= a.seed < 2**32 or a.pool < 0:
            cli.error("Use a 32-bit unsigned seed and a non-negative pool size.")
        if a.pool and (sys.platform != "linux" or mp.get_start_method() != "fork"):
            cli.error("Use serial sampling here. --pool requires Linux with fork.")
    if a.action in {"figures", "redraw"}:
        if len(a.panel) != len(set(a.panel)):
            cli.error("Select each panel only once.")
        if (a.posterior or a.raw_labels) and "FigA1" not in a.panel:
            cli.error("--posterior and --raw-labels require FigA1.")
        if getattr(a, "exact", False) and not set(a.panel).intersection(
            {"Fig2a", "Fig2b"}
        ):
            cli.error("--exact requires at least one Figure 2 panel.")
    for key in ("source", "posterior", "catalog", "out"):
        path = getattr(a, key, None)
        if path is not None:
            setattr(a, key, path.expanduser().resolve())
    if getattr(a, "posterior", None) and not a.posterior.is_file():
        cli.error(f"Bilby result not found: {a.posterior}")
    if hasattr(a, "out"):
        if a.out == ROOT or any(
            a.out.is_relative_to(ROOT / d)
            for d in ("lisa_beating", "data", "ESAOrbit", "docs", ".git", "tests")
        ):
            cli.error(
                "Use a separate output directory outside the source and input directories."
            )
        if a.action == "redraw" and a.out == a.source:
            cli.error("Give --out a directory separate from the cache.")
        a.out.mkdir(parents=True, exist_ok=True)
    # Avoid oversubscribing BLAS when running more than one likelihood worker.
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    # Some packaged fonts have zeroed OpenType timestamps. This only affects font metadata.
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    if a.action == "verify":
        from lisa_beating.validation import verify

        verify(a.source)
    elif a.action == "population":
        from lisa_beating.selection import audit

        audit(a.out, a.catalog)
    elif a.action in {"figures", "redraw"}:
        from lisa_beating.figures import render

        render(
            a.out,
            a.panel,
            cache=getattr(a, "source", None),
            posterior=a.posterior,
            raw_labels=a.raw_labels,
            exact=getattr(a, "exact", False),
        )
    elif a.action == "check":
        from lisa_beating.inference import check

        check(a.out, a.points)
    else:
        from lisa_beating.inference import sample

        quick = a.action == "sample-test"
        path = sample(
            a.out / "inference",
            quick=quick,
            seed=a.seed,
            pool=a.pool,
            resume=getattr(a, "resume", False),
        )
        if quick:
            print("Sampler smoke test only. Do not interpret these samples.")
        else:
            from lisa_beating.figures import render

            render(a.out, ("FigA1",), posterior=path)
    if hasattr(a, "out"):
        print("Output:", a.out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
