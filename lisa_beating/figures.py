"""Compute or reuse numerical arrays. No figures or notebook outputs are read."""

from importlib.metadata import version
import json
import platform
import time

from matplotlib import pyplot as plt
import numpy as np

from . import plots
from .signals import Inspiral, source, grid, delay_scan


def load_cache(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"No cache at {path}. First run python reproduce.py figures --panel {path.stem}"
        )
    with np.load(path, allow_pickle=False) as saved:
        return {key: v.item() if v.ndim == 0 else v for key, v in saved.items()}


def render(out, panels, *, cache=None, posterior=None, raw_labels=False, exact=False):
    start = time.monotonic()
    mode = "figures" if cache is None else "redraw"
    report = {
        "mode": mode,
        "python": platform.python_version(),
        "versions": {
            k: version(k) for k in ("numpy", "scipy", "astropy", "matplotlib", "pandas")
        },
        "panels": {},
    }
    if cache is not None:
        absent = [
            p for p in panels if p != "FigA1" and not (cache / (p + ".npz")).is_file()
        ]
        if absent:
            raise FileNotFoundError(
                "Missing cached arrays. Run python reproduce.py figures --panel "
                + " ".join(absent)
            )
    first = None
    for name in panels:
        print("Rendering", name, flush=True)
        t0 = time.monotonic()
        stem = name
        details = {"source": "cache" if cache else "ESAOrbit"}
        if name == "Fig1":
            plots.waveform(out, cache / "Fig1.npz" if cache else None)
        elif name == "FigA1":
            plots.corner(out, posterior, raw_labels=raw_labels)
            if raw_labels:
                stem += "_raw_labels"
            details = {
                "source": posterior.name if posterior else "BEAT01",
                "raw_labels": raw_labels,
            }
        else:
            if cache:
                data = load_cache(cache / (name + ".npz"))
            else:
                if name in ("Fig2a", "Fig3"):
                    if first is None:
                        first = Inspiral(source(name))
                    model = first
                else:
                    model = Inspiral(source(name))
                data = delay_scan(model) if name == "Fig3" else grid(model, exact=exact)
                np.savez_compressed(out / (name + ".npz"), **data)
                del model
            details.update(
                {k: float(data[k]) for k in ("duration_days", "rho", "threshold")}
            )
            if name == "Fig3":
                plots.delay(out, **data)
            else:
                details.update(
                    direct_comparisons=len(data["checks"]),
                    max_direct_difference=float(data["checks"][:, -1].max()),
                )
                plots.heatmap(out, name, **data)
        plt.close("all")
        for ext in ("pdf", "png"):
            if (out / f"{stem}.{ext}").stat().st_size <= 2000:
                raise ValueError(f"Empty output: {stem}.{ext}")
        details["seconds"] = time.monotonic() - t0
        report["panels"][stem] = details
        print(f"{stem} finished in {details['seconds']:.1f} s", flush=True)
    report["seconds"] = time.monotonic() - start
    filename = (
        "run.json"
        if len(panels) == 5 and not raw_labels
        else "run_" + "_".join(report["panels"]) + ".json"
    )
    (out / filename).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
