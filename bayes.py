"""Empirical-Bayes hierarchical negative-binomial model for county overdose deaths.

Prior: each county's expected deaths ~ Gamma with mean from a covariate model (log-linear NB regression
on social vulnerability + state fixed effects, population offset). Posterior given observed deaths is
conjugate Gamma, so means and credible intervals are exact, and small counties borrow strength from
similar counties in the same state.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA = Path(__file__).parent / "data"
COVARIATES = ["EP_POV150", "EP_UNEMP", "EP_NOHSDP", "EP_UNINSUR", "EP_AGE65", "EP_DISABL", "EP_NOVEH",
              "EP_MINRTY", "log_density"]


def load_svi() -> pd.DataFrame:
    s = pd.read_csv(DATA / "svi.csv", dtype={"fips": str})
    s["log_density"] = np.log1p(s["E_TOTPOP"] / s["AREA_SQMI"].replace(0, np.nan))
    return s[["fips", "RPL_THEMES"] + COVARIATES]


def neighbor_feature(g: pd.DataFrame, k: int = 8) -> pd.Series:
    """Mean smoothed log death rate of each county's k nearest neighbours (excluding itself), indexed like g."""
    from siting import haversine_km
    xy = g[["fips"]].merge(pd.read_csv(DATA / "county_coords.csv", dtype={"fips": str}), on="fips", how="left")
    lat, lon = xy["lat"].to_numpy(float), xy["lon"].to_numpy(float)
    ok = ~np.isnan(lat)
    rate = (g["deaths"].to_numpy(float) + 0.5) / g["population"].to_numpy(float)
    out = np.full(len(g), np.nan)
    idx = np.flatnonzero(ok)
    for start in range(0, len(idx), 400):
        rows = idx[start:start + 400]
        d = haversine_km(lat[rows, None], lon[rows, None], lat[None, idx], lon[None, idx])
        d[np.arange(len(rows)), start + np.arange(len(rows))] = np.inf  # exclude self
        near = np.argpartition(d, k, axis=1)[:, :k]
        out[rows] = np.log(rate[idx][near].mean(axis=1))
    return pd.Series(out, index=g.index).fillna(np.nanmedian(out))


def _design(g: pd.DataFrame, svi: pd.DataFrame, spatial: bool = False) -> pd.DataFrame:
    x = g[["fips", "st_abbrev"]].merge(svi, on="fips", how="left")
    cols = list(COVARIATES)
    if spatial:
        x["nbr_lograte"] = neighbor_feature(g).to_numpy()
        cols.append("nbr_lograte")
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
        x[c] = (x[c].fillna(x[c].median()) - x[c].mean()) / (x[c].std() or 1)
    states = pd.get_dummies(x["st_abbrev"], drop_first=True, dtype=float)
    return sm.add_constant(pd.concat([x[cols], states], axis=1), has_constant="add")


def fit_posterior(g: pd.DataFrame, svi: pd.DataFrame, level: float = 0.9, discount: float = 0.2,
                  spatial: bool = False) -> pd.DataFrame:
    """g needs fips, st_abbrev, deaths, population, trend.

    Returns posterior mean annual deaths and a predictive interval for next year's count (conjugate
    Gamma-Poisson => negative binomial predictive), including Poisson noise, scaled by `trend`.
    spatial=True adds the neighbouring counties' smoothed rate as a covariate.
    """
    y = g["deaths"].to_numpy(float)
    off = np.log(g["population"].to_numpy(float))
    X = _design(g, svi, spatial)

    pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(maxiter=100)
    mu = pois.mu
    alpha = max(float(np.sum(((y - mu) ** 2 - mu) / mu ** 2) / (len(y) - X.shape[1])), 1e-3)
    nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(maxiter=100)
    prior_mean = nb.mu

    r = 1.0 / alpha
    # Year-to-year drift is not in the conjugate model; `discount` < 1 down-weights the observed count
    # so intervals widen to match backtest coverage (mean is unchanged).
    shape = discount * (r + y)
    rate = discount * (r / prior_mean + 1.0)
    trend = g["trend"].to_numpy(float)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    p = rate / (rate + trend)
    return pd.DataFrame({
        "fips": g["fips"].to_numpy(),
        "bayes_mean": shape / rate,
        "bayes_low": stats.nbinom.ppf(lo, shape, p),
        "bayes_high": stats.nbinom.ppf(hi, shape, p),
        "prior_mean": prior_mean,
    })
