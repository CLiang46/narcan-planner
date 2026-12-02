"""Existing naloxone kits from public sources, with per-county data-coverage flags.

Only sources that publish county-level kit counts are included. No national dataset exists, so most counties
have NO data (shown as 'none', not 0). Public figures here are CUMULATIVE distributions, not current stock.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
FILE = DATA / "existing_kits_public.csv"

SOURCES = {
    "PA": {"name": "PA Commission on Crime and Delinquency, Naloxone First Responder Program",
           "url": "https://data.pa.gov/resource/xqrx-inrr.json",
           "meaning": "cumulative kits provided to EMS, fire and law enforcement since 2017 (not current stock)"},
}


def fetch_pa() -> pd.DataFrame:
    import requests
    rows = requests.get(SOURCES["PA"]["url"], params={"$limit": 1000}, timeout=60).json()
    d = pd.DataFrame(rows)
    d["fips"] = d["state_fips_code"].astype(str).str.zfill(2) + d["county_fips_code"].astype(str).str.zfill(3)
    d["kits"] = pd.to_numeric(d["cumulative_kits_provided"], errors="coerce")
    d = d.dropna(subset=["kits"])
    return pd.DataFrame({"fips": d["fips"], "kits": d["kits"], "source": "PA PCCD first-responder program",
                         "kind": "cumulative first-responder kits",
                         "as_of": pd.to_datetime(d["reporting_period"], errors="coerce").astype(str)})


def fetch_all() -> pd.DataFrame:
    out = pd.concat([fetch_pa()], ignore_index=True)
    DATA.mkdir(exist_ok=True)
    out.to_csv(FILE, index=False)
    return out


def load_public() -> pd.DataFrame:
    if not FILE.exists():
        return pd.DataFrame(columns=["fips", "kits", "source", "kind", "as_of"])
    return pd.read_csv(FILE, dtype={"fips": str})


def combine(public: pd.DataFrame | None, uploaded: pd.DataFrame | None) -> tuple[pd.Series, pd.Series]:
    """Return (kits by fips, coverage label by fips). Uploaded values override public ones."""
    kits, cov = {}, {}
    if public is not None and len(public):
        for f, k in public.groupby("fips")["kits"].sum().items():
            kits[f], cov[f] = float(k), "public data"
    if uploaded is not None and len(uploaded):
        for f, k in uploaded.groupby("fips")["kits"].sum().items():
            kits[f], cov[f] = float(k), "uploaded"
    return pd.Series(kits, dtype=float), pd.Series(cov, dtype=object)


def template(counties: pd.DataFrame) -> str:
    t = counties[["fips", "countyname", "st_abbrev"]].copy()
    t["kits"] = ""
    return t.sort_values(["st_abbrev", "countyname"]).to_csv(index=False)


if __name__ == "__main__":
    r = fetch_all()
    print(len(r), "counties with public kit data;", r["kits"].sum(), "kits")
