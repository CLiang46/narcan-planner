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
    "RI": {"name": "RI Dept of Health, kits distributed by municipality, all sources",
           "url": "https://services1.arcgis.com/dkWT1XL4nglP5MLP/arcgis/rest/services/",
           "meaning": "kits distributed in one calendar year; municipalities rolled up to county"},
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


RI_COUNTY = {
    "44001": ["Barrington", "Bristol", "Warren"],
    "44003": ["Coventry", "East Greenwich", "Warwick", "West Greenwich", "West Warwick"],
    "44005": ["Jamestown", "Little Compton", "Middletown", "Newport", "New Shoreham", "Portsmouth", "Tiverton"],
    "44009": ["Charlestown", "Exeter", "Hopkinton", "Narragansett", "North Kingstown", "Richmond",
              "South Kingstown", "Westerly"],
}
RI_URL = ("https://services1.arcgis.com/dkWT1XL4nglP5MLP/arcgis/rest/services/"
          "Municipal_Count_of_Naloxone_Kits_Distributed_by_Year_All_Sources/FeatureServer/0/query")
RI_YEAR = "2024"  # latest year with all 39 municipalities reporting (2025 has 37)


def fetch_ri() -> pd.DataFrame:
    import requests
    r = requests.get(RI_URL, params={"where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json"},
                     timeout=60).json()
    d = pd.DataFrame([f["attributes"] for f in r["features"]])
    d = d[d["Year"].astype(str) == RI_YEAR]
    town_fips = {t: f for f, ts in RI_COUNTY.items() for t in ts}
    d["fips"] = d["Municipality"].map(lambda t: town_fips.get(t, "44007"))  # remaining towns are Providence County
    g = d.groupby("fips")["Count_"].sum().reset_index().rename(columns={"Count_": "kits"})
    return g.assign(source="RI Dept of Health municipal kit counts (all sources)",
                    kind=f"kits distributed in {RI_YEAR}", as_of=f"{RI_YEAR}-12-31")


def fetch_ky(year: int = 2025) -> pd.DataFrame:
    """Kentucky RADOR-KY naloxone distributions by county (unofficial dashboard API; unit not confirmed)."""
    import requests
    r = requests.get("https://rador-ky.uky.edu/api/data/measure_data_county", params={"id": "ad.nlx.02"},
                     headers={"Authorization": "Bearer public"}, timeout=120).json()
    d = pd.DataFrame(r["outData"])
    d = d[(d["year"] == year) & d["quarter"].isna() & d["month"].isna() & (d["issuppressed"] == 0)]
    d = d[d["Reporterid"].astype(str).str.match(r"^21\d{3}$") & (d["Reporterid"].astype(str) <= "21239")
          & (d["Reporterid"].astype(str) != "21000")]
    g = d.groupby(d["Reporterid"].astype(str))["numerator"].sum().reset_index()
    g.columns = ["fips", "kits"]
    return g.assign(source="RADOR-KY naloxone distribution (unofficial dashboard API)",
                    kind=f"naloxone distributions in {year}; unit (kits vs doses) not confirmed",
                    as_of=f"{year}-12-31")


def fetch_all() -> pd.DataFrame:
    out = pd.concat([fetch_pa(), fetch_ri(), fetch_ky()], ignore_index=True)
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
