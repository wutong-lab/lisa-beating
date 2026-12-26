"""Integrity and numerical regression checks for the published configuration."""

import hashlib

import numpy as np
import pandas as pd
from PIL import Image

from .posterior import load_draws
from .signals import DAY, ROOT, duration, source
from .selection import statuses

# Reference duration in days, SNR and sum of the mismatch grid, in that order.
BENCHMARKS = {
    "Fig2a": (169.0625926925, 483.9993437012, 0.94292125283842),
    "Fig2b": (170.3833112715, 584.5064072060, 0.14001830155695),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    manifest = (ROOT / "data/checksums.sha256").read_text(encoding="utf-8").splitlines()
    _require(len(manifest) == 13, "Unexpected input manifest")
    for line in manifest:
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        # The historical notebook supplies the selection log. No cells are executed.
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(digest == expected, f"Input checksum mismatch: {rel}")
    for path in (ROOT / "ESAOrbit").glob("SC*.dat"):
        arr = np.loadtxt(path)
        _require(arr.shape == (1721, 3) and np.isfinite(arr).all(), str(path))
    meta, df = load_draws()
    _require(df.shape == (7013, 12), "Expected 7,013 archived posterior draws")
    _require(
        len(meta["search_parameter_keys"]) == 10, "Unexpected inference dimensions"
    )
    _require((statuses().status == "ok").sum() == 488, "Unexpected signal log")
    for panel, (days, _, _) in BENCHMARKS.items():
        np.testing.assert_allclose(duration(*source(panel)[:3]) / DAY, days, rtol=1e-7)
    print("Inputs OK: 13 checksums, orbit tables, signal log and 7,013 posterior rows.")


def _panel_files(folder, name):
    pdf = (folder / (name + ".pdf")).read_bytes()
    _require(pdf.startswith(b"%PDF") and b"%%EOF" in pdf[-128:], f"Invalid {name}.pdf")
    with Image.open(folder / (name + ".png")) as im:
        _require(im.format == "PNG" and min(im.size) >= 480, f"Invalid {name}.png")
        thumb = np.asarray(im.convert("RGB").resize((128, 128)))
        _require(np.std(thumb) > 4 and thumb.min() < 145, f"Blank panel {name}")


def _check_grid(name, data):
    days, rho, total = BENCHMARKS[name]
    np.testing.assert_allclose(
        [data["duration_days"], data["rho"]], [days, rho], rtol=1e-6
    )
    np.testing.assert_allclose(data["threshold"], data["rho"] ** -2, rtol=1e-12)
    np.testing.assert_allclose(data["y_vals"], np.linspace(0.01, 1.0, 100))
    np.testing.assert_allclose(data["t_delay_days"], np.linspace(0.1, 50.0, 100))
    grid = data["mismatch_grid"]
    _require(
        grid.shape == (100, 100) and np.all((grid >= 0) & (grid <= 1)),
        f"Invalid grid {name}",
    )
    np.testing.assert_allclose(grid.sum(), total, rtol=1e-5)
    checks = data["checks"]
    _require(checks.shape in ((300, 5), (10000, 5)), f"Invalid FFT checks {name}")
    i, j = checks[:, :2].astype(int).T
    _require(
        np.all((i >= 0) & (i < 100) & (j >= 0) & (j < 100)), "Invalid grid indices"
    )
    _require(len(set(zip(i, j))) == len(i), "Duplicate FFT checks")
    np.testing.assert_allclose(
        checks[:, 4], np.abs(checks[:, 2] - checks[:, 3]), rtol=0, atol=1e-15
    )
    _require(checks[:, 4].max() <= 5e-11, "FFT mismatch")
    np.testing.assert_allclose(grid[i, j], checks[:, 3], rtol=0, atol=5e-11)
    _require(
        np.count_nonzero(j == 99) == 100 and np.max(grid[:, -1]) < 1e-12,
        "Invalid single-image limit",
    )
    print(
        f"{name} OK: SNR {float(data['rho']):.6f}, {len(i)} direct FFT checks, max |difference| {checks[:, 4].max():.3g}."
    )


def _check_posterior(folder):
    meta, frame = load_draws()
    ref = frame[meta["search_parameter_keys"]].copy()
    ref["luminosity_distance"] = np.log10(ref["luminosity_distance"])
    ref["Delta_t_lens"] /= DAY
    ref = ref.rename(
        columns={"luminosity_distance": "log10_DL_Mpc", "Delta_t_lens": "delay_days"}
    )
    out = pd.read_csv(folder / "FigA1_quantiles.csv", index_col="quantile")
    _require(
        out.columns.equals(ref.columns) and list(out.index) == ["q16", "q50", "q84"],
        "Invalid quantile table",
    )
    np.testing.assert_allclose(
        out, np.percentile(ref, [16, 50, 84], axis=0), rtol=1e-11, atol=1e-14
    )
    print(
        f"FigA1 OK: 30 posterior quantiles. Median delay {out.loc['q50', 'delay_days']:.6f} days."
    )


def verify(folder=None):
    """Check inputs, then optionally a complete default 'figures' output."""
    inputs()
    if folder is None:
        return
    for name in ("Fig1", "Fig2a", "Fig2b", "Fig3", "FigA1"):
        _panel_files(folder, name)
    with np.load(folder / "Fig1.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seconds"], np.arange(3005860, 3949350, 10))
        np.testing.assert_allclose(data["tc_seconds"], 12863727.460373, rtol=1e-7)
        np.testing.assert_allclose(
            data["beat"], data["image1"] + data["image2"], rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(
            np.linalg.norm(data["beat"]), 1.582498238523e-22, rtol=1e-5, atol=0
        )
    print("Fig1 OK: two-image superposition on the plotted time interval.")
    for name in BENCHMARKS:
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            _check_grid(name, data)
    with np.load(folder / "Fig3.npz", allow_pickle=False) as data:
        days, rho, _ = BENCHMARKS["Fig2a"]
        np.testing.assert_allclose(
            [data["duration_days"], data["rho"], data["threshold"]],
            [days, rho, rho**-2],
            rtol=1e-6,
        )
        delays = data["Delta_t_list"]
        np.testing.assert_allclose(delays, np.logspace(1, 8, 100))
        inside = delays < days * DAY
        values = data["mismatch_vals"]
        _require(
            values.shape == (100,) and np.all((values >= 0) & (values <= 1)),
            "Invalid delay scan",
        )
        _require(
            inside.sum() == 88 and np.max(values[~inside]) < 1e-12,
            "Invalid time-window limit",
        )
        np.testing.assert_allclose(values.sum(), 7.0064077032506, rtol=1e-5)
    print("Fig3 OK: 88 delays inside and 12 outside the inspiral window.")
    _check_posterior(folder)
    print("All five PDF and PNG panels and default numerical benchmarks passed.")
