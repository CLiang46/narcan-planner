"""Overdose deaths by demographic group.

Two views, with different strengths:
- state_demographics(): actual deaths by sex, age and race/ethnicity (CDC NCHS, state level, latest year in that dataset).
- county_groups(): CDC provisional county deaths grouped by county income/poverty and minority-share quartile (SVI).
  County groups are ecological: they describe counties, not individuals of a given income or race.
"""
from pathlib import Path

import pandas as pd
import requests

NCHS = "https://data.cdc.gov/resource/xbxb-epbu.json"
OUT = Path("data/open/state_demographics.csv")


def fetch_state_demographics() -> pd.DataFrame:
    rows, off = [], 0
    while True:
        r = requests.get(NCHS, params={"$limit": 50000, "$offset": off, "$where": "year >= '2014'"},
                         headers={"User-Agent": "narcan-planner"}, timeout=120)
        r.raise_for_status()
        c = r.json()
        rows += c
        if len(c) < 50000:
            break
        off += 50000
    d = pd.DataFrame(rows)
    for col in ["deaths", "population", "crude_death_rate", "age_adjusted_rate"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["age_group"] = d["age_group"].str.replace("\ufffd", "-", regex=False).str.replace("\u2013", "-", regex=False)
    d = d.rename(columns={"race_and_hispanic_origin": "race_ethnicity"})
    d = d[["state", "year", "sex", "age_group", "race_ethnicity", "deaths", "population", "crude_death_rate", "age_adjusted_rate"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    return d


def state_demographics(state: str = "United States", year: int | None = None, by: str = "race_ethnicity") -> pd.DataFrame:
    """Rows for one dimension (race_ethnicity, sex or age_group), holding the other two at 'all'.

    CDC publishes these splits only for the United States; states have totals only.
    """
    d = pd.read_csv(OUT)
    d = d[d["year"] == (year or d["year"].max())]
    d = d[d["state"] == state]
    all_vals = {"race_ethnicity": "All Races-All Origins", "sex": "Both Sexes", "age_group": "All Ages"}
    for dim, v in all_vals.items():
        if dim != by:
            d = d[d[dim] == v]
    d = d[d[by] != all_vals[by]] if by in all_vals else d
    return d[["state", "year", by, "deaths", "population", "crude_death_rate", "age_adjusted_rate"]].reset_index(drop=True)


def county_groups(dimension: str = "poverty", year_end: str | None = None) -> pd.DataFrame:
    """Latest 12-month CDC deaths grouped by county quartile of poverty (EP_POV150) or minority share (EP_MINRTY)."""
    col = {"poverty": "EP_POV150", "minority": "EP_MINRTY", "unemployment": "EP_UNEMP", "uninsured": "EP_UNINSUR",
           "no_hs_diploma": "EP_NOHSDP"}[dimension]
    c = pd.read_csv("data/cdc_overdoses.csv", dtype={"fips": str}, usecols=["fips", "monthendingdate", "provisional_drug_overdose"])
    c = c.dropna(subset=["provisional_drug_overdose"])
    last = c["monthendingdate"].max()
    c = c[c["monthendingdate"] == last].groupby("fips", as_index=False)["provisional_drug_overdose"].max()
    s = pd.read_csv("data/svi.csv", dtype={"fips": str})[["fips", col]]
    s = s[s[col] >= 0]
    pop = pd.read_csv("data/population.csv", dtype={"fips": str})
    # all counties get a group so population is complete; counties with suppressed deaths count as 0 deaths
    d = s.merge(pop, on="fips").merge(c, on="fips", how="left")
    d["suppressed"] = d["provisional_drug_overdose"].isna()
    d["deaths"] = d["provisional_drug_overdose"].fillna(0)
    d["group"] = pd.qcut(d[col], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    g = d.groupby("group", observed=True).agg(counties=("fips", "size"), population=("population", "sum"), deaths=("deaths", "sum"),
                                              suppressed_counties=("suppressed", "sum"), median_value=(col, "median")).reset_index()
    g["deaths_per_100k"] = g["deaths"] / g["population"] * 1e5
    g["dimension"] = f"{dimension} ({col}, % of residents)"
    g["as_of"] = str(last)[:10]
    return g[["dimension", "group", "median_value", "counties", "population", "deaths", "deaths_per_100k", "suppressed_counties", "as_of"]]


def all_county_groups() -> pd.DataFrame:
    return pd.concat([county_groups(k) for k in ["poverty", "minority", "unemployment", "uninsured", "no_hs_diploma"]], ignore_index=True)


if __name__ == "__main__":
    fetch_state_demographics()
    for b in ["race_ethnicity", "sex", "age_group"]:
        print(state_demographics(by=b).to_string())
    print(all_county_groups().round(2).to_string())
