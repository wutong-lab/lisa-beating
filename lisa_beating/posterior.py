"""Load the archived draws or a local Bilby JSON result, without unpickling data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "beat01"


def load_draws(path=None):
    """Return the parameter order, injection, and untransformed Bilby samples."""
    if path is None:
        meta = json.loads((ARCHIVE / "metadata.json").read_text(encoding="utf-8"))
        draws = pd.read_csv(ARCHIVE / "posterior.csv.gz", float_precision="round_trip")
        if len(draws) != meta["num_samples"]:
            raise ValueError(
                "The number of posterior rows does not match metadata.json."
            )
    else:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or "posterior" not in meta:
            raise ValueError("Expected a Bilby JSON result with a posterior.")
        table = meta["posterior"]
        draws = pd.DataFrame(table.get("content", table))

    names = meta["search_parameter_keys"]
    if len(names) < 2 or len(set(names)) != len(names) or len(draws) < 3:
        raise ValueError("Expected at least two unique parameters and three samples.")
    if not np.isfinite(draws[names].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite posterior values.")
    if "luminosity_distance" in names and (draws.luminosity_distance <= 0).any():
        raise ValueError("Luminosity distance must be positive.")
    return meta, draws
