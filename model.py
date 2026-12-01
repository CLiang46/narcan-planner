"""Estimate county overdose burden and naloxone (Narcan) need.

Note: the CDC county series counts ALL drug overdose deaths (most involve
fentanyl, but it is not fentanyl-specific). Counts are 12-month-ending totals; values of 1-9 are
suppressed and imputed at SUPPRESSED_IMPUTE.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bayes import fit_posterior, load_svi
from parameters import mid

DATA = Path(__file__).parent / "data"
SUPPRESSED_IMPUTE = 5.0


@dataclass
class Assumptions:
    # Defaults are labeled ESTIMATES defined in parameters.py
    nonfatal_per_death: float = mid("nonfatal_per_death")
    witnessed_share: float = mid("witnessed_share")
    kits_per_event: float = mid("kits_per_event")
    coverage_target: float = mid("coverage_target")
    trend_months: int = 12             # window used for trend estimate
    shrinkage_strength: float = 20.0   # prior strength (pseudo person-years x 1e5 scale) for rate smoothing


def load_places() -> pd.DataFrame:
    p = pd.read_csv(DATA / "places.csv", dtype={"place_id": str, "fips": str})
    return p


def load() -> pd.DataFrame:
    cdc = pd.read_csv(DATA / "cdc_overdoses.csv", dtype={"fips": str})
    cdc["monthendingdate"] = pd.to_datetime(cdc["monthendingdate"])
    cdc["suppressed"] = cdc["provisional_drug_overdose"].isna()
    cdc["deaths"] = cdc["provisional_drug_overdose"].fillna(SUPPRESSED_IMPUTE)
    pop = pd.read_csv(DATA / "population.csv", dtype={"fips": str})
    return cdc.merge(pop, on="fips", how="inner")


def load_shares() -> pd.DataFrame:
    """Latest state share of overdose deaths involving synthetic opioids (fentanyl) and any opioid."""
    s = pd.read_csv(DATA / "state_drug_shares.csv")
    s["date"] = pd.to_datetime(s["date"])
    return s


def shares_as_of(shares: pd.DataFrame, as_of) -> pd.DataFrame:
    s = shares[shares["date"] <= as_of]
    return s[s["date"] == s["date"].max()][["st_abbrev", "fentanyl_share", "opioid_share"]]


def county_table(df: pd.DataFrame, a: Assumptions, as_of=None, shares: pd.DataFrame | None = None,
                 basis: str = "opioid", method: str = "bayes", trends: dict | None = None,
                 spatial: bool = False, events_by_state: pd.Series | None = None,
                 county_shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """basis: 'opioid' (naloxone reverses all opioids), 'fentanyl' (synthetic opioids only) or 'all'.

    method: 'bayes' (covariate-informed hierarchical NB, with 90% intervals) or 'simple' (national shrinkage).
    trends: optional state -> 12-month growth factor (e.g. from forecast.state_trends); else national trend.
    spatial: add the neighbouring-county rate as a covariate in the Bayesian model.
    events_by_state: optional state -> overdose events per death (e.g. from ed_ratio); else a.nonfatal_per_death.
    county_shares: optional local data with columns fips, fentanyl_share and/or opioid_share overriding the
        state-level mix for those counties.
    """
    last = pd.Timestamp(as_of) if as_of is not None else df["monthendingdate"].max()
    n = a.trend_months
    recent = df[df["monthendingdate"] == last]
    prior = df[df["monthendingdate"] == last - pd.DateOffset(months=n)]

    # Each CDC row is already a 12-month-ending count, so use the latest row as annual deaths.
    g = recent.groupby("fips").agg(
        countyname=("countyname", "first"),
        st_abbrev=("st_abbrev", "first"),
        deaths=("deaths", "sum"),
        population=("population", "first"),
        suppressed=("suppressed", "max"),
    ).reset_index()
    g["prior_deaths"] = g["fips"].map(prior.groupby("fips")["deaths"].sum()).fillna(0)
    g["raw_rate_per_100k"] = g["deaths"] / g["population"] * 1e5

    trend = g["deaths"].sum() / max(g["prior_deaths"].sum(), 1)
    g["trend"] = g["st_abbrev"].map(trends).fillna(trend) if trends else trend

    if method == "bayes":
        post = fit_posterior(g, load_svi(), spatial=spatial)
        g = g.merge(post, on="fips")
        base, base_lo, base_hi = g["bayes_mean"], g["bayes_low"], g["bayes_high"]
        g = g.merge(load_svi()[["fips", "RPL_THEMES"]].rename(columns={"RPL_THEMES": "vulnerability"}),
                    on="fips", how="left")
    else:
        # Gamma-Poisson shrinkage toward the national rate stabilises small counties.
        nat_rate = g["deaths"].sum() / g["population"].sum()
        k = a.shrinkage_strength * 1e3
        base = (g["deaths"] + nat_rate * k) / (g["population"] + k) * g["population"]
        base_lo = base_hi = base
        g["vulnerability"] = np.nan
    g["rate_per_100k"] = base / g["population"] * 1e5
    g["projected_deaths"] = base * g["trend"]
    if method == "bayes":  # predictive interval already includes the trend and Poisson noise
        g["projected_low"], g["projected_high"] = base_lo, base_hi
    else:
        g["projected_low"] = g["projected_high"] = g["projected_deaths"]

    # County drug mix is unavailable, so apply the state's share to its counties.
    g["fentanyl_share"] = g["opioid_share"] = 1.0
    if shares is not None:
        g = g.drop(columns=["fentanyl_share", "opioid_share"]).merge(
            shares_as_of(shares, last), on="st_abbrev", how="left")
        g[["fentanyl_share", "opioid_share"]] = g[["fentanyl_share", "opioid_share"]].fillna(
            g[["fentanyl_share", "opioid_share"]].mean())
    if county_shares is not None:
        cs = county_shares.set_index("fips")
        for col in ("fentanyl_share", "opioid_share"):
            if col in cs:
                g[col] = g["fips"].map(cs[col]).fillna(g[col])
    g["projected_fentanyl_deaths"] = g["projected_deaths"] * g["fentanyl_share"]
    g["projected_opioid_deaths"] = g["projected_deaths"] * g["opioid_share"]
    share = {"opioid": g["opioid_share"], "fentanyl": g["fentanyl_share"], "all": 1.0}[basis]
    epd = g["st_abbrev"].map(events_by_state).fillna(a.nonfatal_per_death) if events_by_state is not None \
        else a.nonfatal_per_death
    g["events_per_death"] = epd
    kit_factor = (1 + epd) * a.witnessed_share * a.coverage_target * a.kits_per_event
    need_deaths = g["projected_deaths"] * share
    g["est_events"] = need_deaths * (1 + epd)
    g["kits_needed"] = np.ceil(need_deaths * kit_factor)
    g["kits_low"] = np.ceil(g["projected_low"] * share * kit_factor)
    g["kits_high"] = np.ceil(g["projected_high"] * share * kit_factor)
    g["kits_per_1k_pop"] = g["kits_needed"] / g["population"] * 1e3
    g["low_confidence"] = g["suppressed"]
    return g.drop(columns=["prior_deaths"]).sort_values("kits_needed", ascending=False)


def municipality_table(county_alloc: pd.DataFrame, places: pd.DataFrame,
                       weights: pd.Series | None = None) -> pd.DataFrame:
    """Downscale county results to places (cities/towns/CDPs) by population share.

    No national municipality-level overdose data exists, so every place inherits its county's rate; an
    optional `weights` series (place_id -> relative risk, default 1) shifts burden within a county.
    The county population not covered by listed places becomes a 'Balance of county' row.
    """
    p = places.copy()
    p["weight"] = p["place_id"].map(weights).fillna(1.0) if weights is not None else 1.0
    listed = p.groupby("fips")["population"].sum()
    bal = county_alloc[["fips", "population"]].copy()
    bal["population"] = (bal["population"] - bal["fips"].map(listed).fillna(0)).clip(lower=0)
    bal = bal[bal["population"] > 0].assign(place_id=lambda d: d["fips"] + "-balance",
                                              place="Balance of county (unincorporated/other)", weight=1.0)
    p = pd.concat([p[["place_id", "place", "fips", "population", "weight"]], bal], ignore_index=True)
    p["share"] = p["population"] * p["weight"]
    p["share"] = p["share"] / p.groupby("fips")["share"].transform("sum")

    c = county_alloc.drop(columns=["population"]).rename(columns={"countyname": "county"})
    m = p.merge(c, on="fips", how="inner")
    for col in ["projected_deaths", "projected_fentanyl_deaths", "projected_opioid_deaths", "est_events",
                "kits_needed", "kits_low", "kits_high", "existing_kits", "unmet", "allocated"]:
        m[col] = m[col] * m["share"]
    m["rate_per_100k"] = m["projected_deaths"] / m["population"] * 1e5
    m["kits_per_1k_pop"] = m["kits_needed"] / m["population"] * 1e3
    return m.sort_values("kits_needed", ascending=False)


def allocate(table: pd.DataFrame, budget: int, existing: pd.Series | None = None) -> pd.DataFrame:
    """Split a kit budget across counties in proportion to unmet need."""
    t = table.copy()
    t["existing_kits"] = t["fips"].map(existing).fillna(0) if existing is not None else 0
    t["unmet"] = (t["kits_needed"] - t["existing_kits"]).clip(lower=0)
    total = t["unmet"].sum()
    t["allocated"] = np.floor(budget * t["unmet"] / total) if total else 0
    return t.sort_values("allocated", ascending=False)
