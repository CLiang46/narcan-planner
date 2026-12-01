"""FastAPI service exposing county and municipal naloxone-need estimates.

Run: uvicorn api:app --reload   (docs at /docs)
"""
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from forecast import state_trends
from model import Assumptions, allocate, county_table, load, load_places, load_shares, municipality_table

app = FastAPI(title="Narcan Planner API", version="1.0")


@lru_cache(maxsize=16)
def _tables(basis: str, method: str, budget: int):
    df = load()
    t = county_table(df, Assumptions(), shares=load_shares(), basis=basis, method=method,
                     trends=state_trends(df["monthendingdate"].max()))
    alloc = allocate(t, budget)
    return alloc, municipality_table(alloc, load_places())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/counties")
def counties(state: Optional[str] = Query(None, min_length=2, max_length=2), limit: int = Query(50, le=3200),
             basis: str = "opioid", method: str = "bayes", budget: int = 100_000):
    alloc, _ = _tables(basis, method, budget)
    t = alloc if state is None else alloc[alloc["st_abbrev"] == state.upper()]
    cols = [c for c in ["fips", "countyname", "st_abbrev", "population", "projected_deaths", "projected_low",
                        "projected_high", "kits_needed", "kits_low", "kits_high", "allocated"] if c in t]
    return t[cols].head(limit).round(2).to_dict("records")


@app.get("/counties/{fips}")
def county(fips: str, basis: str = "opioid", method: str = "bayes", budget: int = 100_000):
    alloc, muni = _tables(basis, method, budget)
    row = alloc[alloc["fips"] == fips.zfill(5)]
    if row.empty:
        raise HTTPException(404, "unknown county FIPS")
    places = muni[muni["fips"] == fips.zfill(5)]
    return {"county": row.iloc[0].to_dict(), "municipalities": places.round(2).to_dict("records")}
