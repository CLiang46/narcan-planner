"""Uncertainty analysis: Monte Carlo over planning assumptions and one-at-a-time (tornado) sensitivity."""
from dataclasses import replace

import numpy as np
import pandas as pd

from model import Assumptions

from parameters import RANGES  # (low, mode, high); labeled estimates, see parameters.py


def kit_factor(a: Assumptions) -> float:
    return (1 + a.nonfatal_per_death) * a.witnessed_share * a.coverage_target * a.kits_per_event


def monte_carlo(table: pd.DataFrame, share_col: str = "opioid_share", n: int = 5000, seed: int = 0) -> dict:
    """Propagate assumption ranges and per-county predictive intervals to total kits needed.

    Returns percentile summary of national/total kits and the sampled draws.
    """
    rng = np.random.default_rng(seed)
    base = Assumptions()
    draws = {k: rng.triangular(lo, mode, hi, n) for k, (lo, mode, hi) in RANGES.items()}
    factor = (1 + draws["nonfatal_per_death"]) * draws["witnessed_share"] * draws["coverage_target"] \
        * draws["kits_per_event"]
    # Approximate county predictive spread as independent normals from the 90% interval, then sum.
    mean = table["projected_deaths"] * table[share_col]
    sd = (table["projected_high"] - table["projected_low"]) * table[share_col] / (2 * 1.645)
    deaths_total = rng.normal(mean.sum(), np.sqrt((sd ** 2).sum()), n)
    kits = deaths_total * factor
    return {"p5": np.percentile(kits, 5), "p50": np.percentile(kits, 50), "p95": np.percentile(kits, 95),
            "draws": kits, "factor_draws": draws, "baseline_factor": kit_factor(base)}


def tornado(table: pd.DataFrame, a: Assumptions = Assumptions(), share_col: str = "opioid_share") -> pd.DataFrame:
    """Total kits when each assumption moves to its low/high bound, others at defaults."""
    deaths = (table["projected_deaths"] * table[share_col]).sum()
    base = deaths * kit_factor(a)
    rows = []
    for k, (lo, _, hi) in RANGES.items():
        low, high = (deaths * kit_factor(replace(a, **{k: v})) for v in (lo, hi))
        rows.append({"assumption": k, "low_value": lo, "high_value": hi, "kits_at_low": low, "kits_at_high": high,
                     "swing": abs(high - low), "baseline": base})
    return pd.DataFrame(rows).sort_values("swing", ascending=False)
