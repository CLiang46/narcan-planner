"""Optimal kit allocation maximizing expected deaths averted under diminishing returns.

Model: county i has D_i opioid deaths/yr. Giving it k kits averts  D_i * eff * (1 - exp(-k / S_i))  deaths,
where S_i is its kit "saturation scale" (kits needed for target coverage). Marginal return falls with k, so
the optimum equalizes marginal benefit across counties (water-filling) subject to the budget, a per-county
cap, and an optional equity floor that reserves part of the budget for high-vulnerability areas.
"""
import numpy as np
import pandas as pd


def averted(deaths, scale, kits, eff):
    return deaths * eff * (1 - np.exp(-kits / np.maximum(scale, 1e-9)))


def _waterfill(a: np.ndarray, scale: np.ndarray, cap: np.ndarray, budget: float) -> np.ndarray:
    """Maximize sum a_i*(1-exp(-k_i/s_i)) s.t. sum k_i = budget, 0<=k_i<=cap_i (bisection on the multiplier)."""
    if budget >= cap.sum():
        return cap.copy()

    def alloc(lam):
        return np.clip(scale * np.log(np.maximum(a / (scale * lam), 1e-300)), 0, cap)

    lo, hi = 1e-12, float((a / scale).max())
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if alloc(mid).sum() > budget:
            lo = mid
        else:
            hi = mid
    return alloc(hi)


def optimize(table: pd.DataFrame, budget: float, effectiveness: float = 0.6, cap_multiple: float = 2.0,
             equity_share: float = 0.0, deaths_col: str = "projected_opioid_deaths") -> pd.DataFrame:
    """Return table with `opt_kits`, `opt_averted`, and a proportional baseline for comparison.

    equity_share: fraction of the budget distributed in proportion to need x vulnerability first.
    """
    t = table.copy().reset_index(drop=True)
    D = t[deaths_col].to_numpy(float)
    S = np.maximum(t["kits_needed"].to_numpy(float), 1.0)
    cap = cap_multiple * S

    floor = np.zeros(len(t))
    if equity_share > 0:
        v = t["vulnerability"].fillna(t["vulnerability"].median()).fillna(0.5).to_numpy(float) \
            if "vulnerability" in t else 1.0
        w = S * (0.5 + v)
        floor = np.minimum(equity_share * budget * w / w.sum(), cap)
    rest = budget - floor.sum()
    # Marginal benefit at k0 = floor is D*eff/S*exp(-floor/S); water-fill the remainder on residual curves.
    a = D * effectiveness
    a_res = a * np.exp(-floor / S)
    extra = _waterfill(a_res, S, cap - floor, rest)
    t["opt_kits"] = np.floor(floor + extra)
    prop = budget * S / S.sum()
    t["prop_kits"] = np.floor(np.minimum(prop, cap))
    t["opt_averted"] = averted(D, S, t["opt_kits"], effectiveness)
    t["prop_averted"] = averted(D, S, t["prop_kits"], effectiveness)
    return t
