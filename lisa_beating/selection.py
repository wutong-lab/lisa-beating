"""Reconstruct Table 2 from the retained event order and the archived signal log."""

from pathlib import Path
import json
import re
import pandas as pd
import numpy as np
from .signals import DAY, duration, ROOT


def statuses():
    book = json.loads((ROOT / "paiping_1.ipynb").read_text(encoding="utf-8"))
    log = "".join("".join(x.get("text", [])) for x in book["cells"][14]["outputs"])
    pieces = re.split(r"===== Processing source ([0-9]+) =====", log)
    rows = []
    for k, description in zip(pieces[1::2], pieces[2::2]):
        nd = re.search(r"有效信号长度:\s*(\d+)", description)
        days = re.search(r"持续时间:\s*(-?\d+\.\d+)", description)
        if nd:
            state = "ok"
        elif "空信号" in description:
            state = "empty"
        elif "index 2048 is out of bounds" in description:
            state = "index_2048"
        else:
            raise ValueError("Unrecognized signal status at row " + k)
        rows.append((int(k), state, int(nd[1]) if nd else 0, float(days[1])))
    result = pd.DataFrame(
        rows, columns=("selected_row", "status", "valid_points", "logged_days")
    )
    np.testing.assert_array_equal(result.selected_row, np.arange(500))
    return result


def audit(out, catalog=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hist = ROOT / "data" / "selection"
    raw = pd.read_csv(hist / "screen.csv.gz", float_precision="round_trip")
    ok = np.isclose(raw.Average_Detectability, 1.0, rtol=1.0e-5) & (raw.Mean_SNR > 8)
    keys = ["m1", "m2", "a1", "a2", "z_merger"]
    selected = pd.read_csv(hist / "draw.csv", float_precision="round_trip")
    rows = selected.pop("catalog_row")
    if not rows.is_unique or not rows.isin(raw.index).all() or not ok.loc[rows].all():
        raise ValueError("Invalid or repeated parent row in the retained draw.")
    if catalog is not None:
        # Optional cross-check against the full original catalog, in its original order.
        original = pd.read_csv(catalog, float_precision="round_trip")
        np.testing.assert_allclose(
            original[raw.columns], raw, rtol=1.0e-12, atol=1.0e-13
        )
        q = original.loc[rows, selected.columns].reset_index(drop=True)
        q["timedelay"] /= DAY
        np.testing.assert_allclose(selected, q, rtol=1.0e-12, atol=1.0e-13)
    s = statuses()
    x = pd.concat([s, rows, selected], axis=1)
    x["duration_days"] = (
        duration(x.m1.to_numpy(), x.m2.to_numpy(), x.z_merger.to_numpy()) / DAY
    )
    np.testing.assert_allclose(x.duration_days, x.logged_days, rtol=0, atol=0.00501)
    valid = x[x.status == "ok"]
    # Cell 17 kept the overlapping subset of the first 196 successful simulations.
    first = valid.iloc[:196].copy()
    overlap = first[first.duration_days >= first.timedelay].copy()
    saved = pd.read_csv(hist / "durations.csv", float_precision="round_trip")
    np.testing.assert_allclose(
        overlap[saved.columns], saved, rtol=3.0e-12, atol=1.0e-13
    )
    res = pd.read_csv(hist / "overlap.csv", float_precision="round_trip")
    np.testing.assert_array_equal(res["index"], np.arange(len(saved)))
    np.testing.assert_allclose(
        res[["m1", "m2", "a1", "a2", "z", "timedelay_days", "duration_days"]],
        saved[keys + ["timedelay", "duration_days"]],
        rtol=1.0e-12,
    )
    eps = np.maximum(0, 1.0 - np.abs(res.overlap))
    threshold = res.snr**-2
    np.testing.assert_allclose(eps, res.mismatch, atol=1.0e-13)
    np.testing.assert_allclose(threshold, res.threshold, rtol=1.0e-10)
    passed = eps > threshold
    np.testing.assert_array_equal(passed, res.distinguishable)
    x["in_196"] = x.index.isin(first.index)
    x["in_92"] = x.index.isin(overlap.index)
    x["identified"] = x.index.isin(overlap.index[passed.to_numpy()])
    actual = (
        len(raw),
        int(ok.sum()),
        len(selected),
        len(valid),
        len(first),
        len(overlap),
        int(passed.sum()),
    )
    if actual != (10000, 6014, 500, 488, 196, 92, 14):
        raise ValueError(f"Unexpected Table 2 selection counts: {actual}")
    x.to_csv(out / "catalog_trace_500.csv", index=False)
    valid_out = x[x.status == "ok"]
    valid_out.to_csv(out / "successful_488.csv", index=False)
    table = res.copy()
    table.insert(0, "catalog_row", overlap.catalog_row.values)
    table.insert(0, "selected_row", overlap.selected_row.values)
    table.to_csv(out / "overlap_and_mismatch_92.csv", index=False)
    table[passed].to_csv(out / "identified_14.csv", index=False)
    report = dict(
        catalog=len(raw),
        eligible=int(ok.sum()),
        selected=len(selected),
        successful=len(valid),
        skipped=s[s.status != "ok"].status.value_counts().to_dict(),
        first=len(first),
        overlap=len(overlap),
        identified=int(passed.sum()),
        fraction_of_196=float(passed.sum() / len(first)),
        fraction_of_92=float(passed.mean()),
        unrecorded_random_angles=True,
        full_catalog_checked=catalog is not None,
    )
    (out / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    return report
