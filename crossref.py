"""Cross-reference open indicators against CDC overdose deaths.

All results are ecological (county level) associations, not causal effects.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OPEN = Path("data/open")
INDICATORS = {  # column -> (file, label, per-capita?)
    "ems_overdose_dispatch_naloxone": ("pa_ems.csv", "EMS naloxone given on overdose dispatches", True),
    "drug_arrests": ("pa_arrests.csv", "Drug arrests (PA)", True),
    "drug_incidents": ("pa_arrests.csv", "Drug seizure incidents (PA)", True),
    "ed_drug_od_rate_per10k": ("pa_ed.csv", "ED drug-overdose visit rate (PA, per 10k pop.)", False),
    "ed_opioid_od_rate_per10k": ("pa_ed.csv", "ED opioid-overdose visit rate (PA, per 10k pop.)", False),
    "drug_arrests_ny": ("ny_arrests.csv", "Drug arrests (NY)", True),
}


def deaths_by_year(path: str = "data/cdc_overdoses.csv") -> pd.DataFrame:
    """Calendar-year deaths = 12-month-ending count at each December month end."""
    d = pd.read_csv(path, dtype={"fips": str}, usecols=["fips", "monthendingdate", "provisional_drug_overdose"])
    d["monthendingdate"] = pd.to_datetime(d["monthendingdate"])
    d = d[d["monthendingdate"].dt.month == 12]
    d["year"] = d["monthendingdate"].dt.year
    return d.groupby(["fips", "year"], as_index=False)["provisional_drug_overdose"].max().rename(
        columns={"provisional_drug_overdose": "cdc_deaths"})


def panel(extra: pd.DataFrame | None = None, open_dir: Path = OPEN) -> pd.DataFrame:
    """County-year panel: CDC deaths + population + every open indicator (+ optional user metrics).

    extra: tidy DataFrame with columns fips, year and any number of numeric metric columns
    (jail bookings, commitments, local EMS calls...).
    """
    p = deaths_by_year()
    pop = pd.read_csv("data/population.csv", dtype={"fips": str})
    p = p.merge(pop, on="fips", how="left")
    for col, (fname, _, _) in INDICATORS.items():
        f = open_dir / fname
        if not f.exists():
            continue
        d = pd.read_csv(f, dtype={"fips": str})
        src = "drug_arrests" if col == "drug_arrests_ny" else col
        if src not in d.columns:
            continue
        d = d[["fips", "year", src]].rename(columns={src: col})
        p = p.merge(d, on=["fips", "year"], how="left")
    if extra is not None and len(extra):
        p = p.merge(extra, on=["fips", "year"], how="left")
    return p


def correlations(p: pd.DataFrame, min_n: int = 10, extra_cols: list | None = None) -> pd.DataFrame:
    """Spearman correlation of indicator vs CDC deaths across counties, pooled per state/year.

    Count indicators are compared as per-capita rates against death rates so that county size
    does not drive the result.
    """
    rows = []
    items = dict(INDICATORS)
    for c in extra_cols or []:
        items[c] = (None, c, True)
    for col, (_, label, per_cap) in items.items():
        if col not in p.columns:
            continue
        d = p.dropna(subset=[col, "cdc_deaths", "population"]).copy()
        d = d[d["population"] > 0]
        x = d[col] / d["population"] * 1e5 if per_cap else d[col]
        y = d["cdc_deaths"] / d["population"] * 1e5
        d = d.assign(_x=x, _y=y).dropna(subset=["_x", "_y"])
        d["state"] = d["fips"].str[:2]
        for (st, yr), g in d.groupby(["state", "year"]):
            if len(g) >= min_n and g["_x"].nunique() > 2 and g["_y"].nunique() > 2:
                rho, pv = spearmanr(g["_x"], g["_y"])
                rows.append(dict(indicator=label, state_fips=st, year=int(yr), n_counties=len(g), spearman_rho=rho, p_value=pv))
    return pd.DataFrame(rows)


def events_per_death_lower_bound(p: pd.DataFrame) -> pd.DataFrame:
    """PA EMS naloxone administrations on overdose dispatches per CDC death.

    EMS is only one of several naloxone channels and administrations are not unique
    overdose events, so this is a floor on reversals per death, not an estimate of events.
    """
    d = p.dropna(subset=["ems_overdose_dispatch_naloxone", "cdc_deaths"])
    d = d[d["cdc_deaths"] > 0]
    g = d.groupby("year").agg(ems=("ems_overdose_dispatch_naloxone", "sum"), deaths=("cdc_deaths", "sum"), counties=("fips", "nunique"))
    g["ems_naloxone_per_death"] = g["ems"] / g["deaths"]
    return g.reset_index()


def coverage(p: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in p.columns if c not in ("fips", "year", "cdc_deaths", "population")]
    latest = p[p["year"] == p["year"].max()]
    return pd.DataFrame({"column": cols, "counties_with_data_any_year": [p.loc[p[c].notna(), "fips"].nunique() for c in cols],
                         "years": [", ".join(map(str, sorted(p.loc[p[c].notna(), "year"].unique()))) for c in cols]})


if __name__ == "__main__":
    pn = panel()
    print(coverage(pn).to_string(index=False))
    print(correlations(pn).round(3).to_string(index=False))
    print(events_per_death_lower_bound(pn).round(2).to_string(index=False))
