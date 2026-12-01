"""Policy-evaluation sketch: effect of a state policy (e.g. naloxone access law) on overdose deaths.

Two-way fixed-effects difference-in-differences on log state deaths, plus an event-study.
Policy adoption dates are NOT bundled: supply a CSV `state,adopted` (YYYY-MM-DD) from a verified source
(e.g. a legal database). With staggered adoption, plain TWFE can be biased under heterogeneous effects;
treat results as exploratory and check the event-study pre-trends before reading anything causally.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def prepare(series: pd.DataFrame, adoption: pd.DataFrame) -> pd.DataFrame:
    """series: st_abbrev, date, deaths (12-month-ending). adoption: state, adopted."""
    s = series.copy()
    s["date"] = pd.to_datetime(s["date"])
    a = adoption.rename(columns={"state": "st_abbrev"}).copy()
    a["adopted"] = pd.to_datetime(a["adopted"])
    s = s.merge(a, on="st_abbrev", how="left")
    s["log_deaths"] = np.log(s["deaths"].clip(lower=1))
    s["treated"] = (s["adopted"].notna() & (s["date"] >= s["adopted"])).astype(int)
    s["rel_months"] = ((s["date"].dt.year - s["adopted"].dt.year) * 12
                       + (s["date"].dt.month - s["adopted"].dt.month))
    s["t"] = s["date"].dt.strftime("%Y-%m")
    return s


def did(series: pd.DataFrame, adoption: pd.DataFrame) -> dict:
    """Treatment effect (percent change in deaths) with a cluster-robust 95% CI."""
    s = prepare(series, adoption)
    m = smf.ols("log_deaths ~ treated + C(st_abbrev) + C(t)", s).fit(
        cov_type="cluster", cov_kwds={"groups": s["st_abbrev"]})
    b, (lo, hi) = m.params["treated"], m.conf_int().loc["treated"]
    return {"effect_pct": (np.exp(b) - 1) * 100, "ci_low_pct": (np.exp(lo) - 1) * 100,
            "ci_high_pct": (np.exp(hi) - 1) * 100, "n_states": s["st_abbrev"].nunique(),
            "n_treated": int(s.loc[s["adopted"].notna(), "st_abbrev"].nunique())}


def event_study(series: pd.DataFrame, adoption: pd.DataFrame, window: int = 24, bin_width: int = 6) -> pd.DataFrame:
    """Coefficients for binned months relative to adoption (reference: the bin just before adoption)."""
    s = prepare(series, adoption).reset_index(drop=True)
    inwin = s["adopted"].notna() & s["rel_months"].between(-window, window - 1)
    s["bin"] = np.where(inwin, (s["rel_months"] // bin_width) * bin_width, np.nan)
    s.loc[s["bin"] == -bin_width, "bin"] = np.nan
    names = {}
    for b in sorted(s["bin"].dropna().unique()):
        col = f"b{'m' if b < 0 else 'p'}{abs(int(b))}"
        s[col] = (s["bin"] == b).astype(float)
        names[col] = int(b)
    m = smf.ols(f"log_deaths ~ {' + '.join(names)} + C(st_abbrev) + C(t)", s).fit(
        cov_type="cluster", cov_kwds={"groups": s["st_abbrev"]})
    ci = m.conf_int()
    rows = [{"months_from_adoption": v, "effect_pct": (np.exp(m.params[c]) - 1) * 100,
             "ci_low_pct": (np.exp(ci.loc[c, 0]) - 1) * 100, "ci_high_pct": (np.exp(ci.loc[c, 1]) - 1) * 100}
            for c, v in names.items()]
    return pd.DataFrame(rows).sort_values("months_from_adoption")
