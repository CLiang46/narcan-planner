"""Download CDC provisional county overdose deaths and Census county population."""
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
STATE = "https://data.cdc.gov/resource/xkb8-kh2a.csv"
PLACES = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/cities/totals/sub-est2024.csv"
SVI = "https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_place_national.zip"
GAZ_COUNTY = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_counties_national.zip"
DRUGS = "https://data.cdc.gov/resource/8hzs-zshh.csv"
GEOJSON = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
CDC = "https://data.cdc.gov/resource/gb4e-yj24.csv?$limit=500000"
CENSUS = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv"


def main():
    DATA.mkdir(exist_ok=True)
    cdc = pd.read_csv(CDC, dtype={"fips": str})
    cdc = cdc[["fips", "countyname", "st_abbrev", "monthendingdate", "provisional_drug_overdose"]].copy()
    cdc["fips"] = cdc["fips"].str.zfill(5)
    cdc.to_csv(DATA / "cdc_overdoses.csv", index=False)

    pop = pd.read_csv(CENSUS, encoding="latin-1", dtype={"STATE": str, "COUNTY": str})
    pop = pop[pop["SUMLEV"] == 50].copy()
    pop["fips"] = pop["STATE"].str.zfill(2) + pop["COUNTY"].str.zfill(3)
    pop = pop.rename(columns={"POPESTIMATE2024": "population"})[["fips", "population"]]
    pop.to_csv(DATA / "population.csv", index=False)

    fetch_state_shares()
    fetch_places()
    fetch_extras()
    try:
        import existing
        existing.fetch_all()
    except Exception as e:
        print("existing-kit sources skipped:", e)
    try:
        import opendata
        print(opendata.fetch_all().to_string(index=False))
    except Exception as e:
        print("open-data sources skipped:", e)
    try:
        import demographics
        demographics.fetch_state_demographics()
    except Exception as e:
        print("demographics skipped:", e)
    print(f"cdc rows={len(cdc)}, counties with population={len(pop)}")
    if not (DATA / "counties.geojson").exists():
        urllib.request.urlretrieve(GEOJSON, DATA / "counties.geojson")


def fetch_extras():
    """SVI covariates, place centroids, and state total deaths (used by the model, siting and forecasts)."""
    svi = pd.read_csv(SVI, dtype={"FIPS": str})
    svi = svi[["FIPS", "AREA_SQMI", "E_TOTPOP", "EP_POV150", "EP_UNEMP", "EP_NOHSDP", "EP_UNINSUR",
               "EP_AGE65", "EP_DISABL", "EP_NOVEH", "EP_MINRTY", "RPL_THEMES"]].copy()
    svi["FIPS"] = svi["FIPS"].str.zfill(5)
    svi = svi.replace(-999, pd.NA).rename(columns={"FIPS": "fips"})
    svi.to_csv(DATA / "svi.csv", index=False)

    import io
    import zipfile
    raw = urllib.request.urlopen(urllib.request.Request(GAZ, headers={"User-Agent": "narcan-planner"})).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        gz = pd.read_csv(z.open(z.namelist()[0]), sep="\t", dtype={"GEOID": str})
    gz.columns = [c.strip() for c in gz.columns]
    gz[["GEOID", "INTPTLAT", "INTPTLONG"]].rename(
        columns={"GEOID": "geoid", "INTPTLAT": "lat", "INTPTLONG": "lon"}).to_csv(DATA / "place_coords.csv", index=False)

    where = "indicator='Number of Drug Overdose Deaths'"
    q = urllib.parse.urlencode({"$where": where, "$limit": 200000})
    raw = pd.read_csv(f"{STATE}?{q}")
    raw["deaths"] = pd.to_numeric(raw["data_value"].astype(str).str.replace(",", ""), errors="coerce")
    raw["date"] = pd.to_datetime(raw["year"].astype(str) + "-" + raw["month"].astype(str) + "-01") \
        + pd.offsets.MonthEnd(0)
    raw[raw["state"] != "US"][["state", "date", "deaths"]].dropna().rename(columns={"state": "st_abbrev"}) \
        .to_csv(DATA / "state_deaths.csv", index=False)
    print("extras fetched")
    fetch_more()


def fetch_more():
    """County centroids (spatial model) and national/regional deaths by specific drug (drug-mix trends)."""
    import io
    import zipfile
    raw = urllib.request.urlopen(urllib.request.Request(GAZ_COUNTY, headers={"User-Agent": "narcan-planner"})).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        gz = pd.read_csv(z.open(z.namelist()[0]), sep="\t", dtype={"GEOID": str})
    gz.columns = [c.strip() for c in gz.columns]
    gz[["GEOID", "INTPTLAT", "INTPTLONG"]].rename(
        columns={"GEOID": "fips", "INTPTLAT": "lat", "INTPTLONG": "lon"}).to_csv(DATA / "county_coords.csv", index=False)

    q = urllib.parse.urlencode({"$where": "time_period='12 month-ending'", "$limit": 200000})
    d = pd.read_csv(f"{DRUGS}?{q}")
    d["date"] = pd.to_datetime(d["month_ending_date"])
    d[["jurisdiction_occurrence", "drug_involved", "date", "drug_overdose_deaths"]].rename(
        columns={"jurisdiction_occurrence": "area", "drug_involved": "drug", "drug_overdose_deaths": "deaths"}) \
        .to_csv(DATA / "drug_trends.csv", index=False)
    print("county coords and drug trends fetched")


def fetch_places():
    """Census place populations split by county (a place spanning counties gets one row per county part)."""
    s = pd.read_csv(PLACES, encoding="latin-1", dtype=str)
    s = s[s["SUMLEV"] == "157"].copy()
    s["fips"] = s["STATE"] + s["COUNTY"]
    s["place_id"] = s["fips"] + "-" + s["PLACE"]
    s["population"] = s["POPESTIMATE2024"].astype(int)
    s = s.rename(columns={"NAME": "place"})
    s[["place_id", "place", "fips", "population"]].to_csv(DATA / "places.csv", index=False)
    print(f"places={len(s)}")


def fetch_state_shares():
    """State-level 12-month-ending deaths by drug class -> fentanyl/opioid share of all overdose deaths."""
    inds = ["Number of Drug Overdose Deaths", "Synthetic opioids, excl. methadone (T40.4)",
            "Opioids (T40.0-T40.4,T40.6)"]
    where = " OR ".join(f"indicator='{i}'" for i in inds)
    q = urllib.parse.urlencode({"$where": where, "$limit": 200000})
    raw = pd.read_csv(f"{STATE}?{q}")
    raw["data_value"] = pd.to_numeric(raw["data_value"].astype(str).str.replace(",", ""), errors="coerce")
    raw["date"] = pd.to_datetime(raw["year"].astype(str) + "-" + raw["month"].astype(str) + "-01") \
        + pd.offsets.MonthEnd(0)
    wide = raw.pivot_table(index=["state", "date"], columns="indicator", values="data_value").reset_index()
    wide = wide[wide["state"] != "US"].rename(columns={"state": "st_abbrev"})
    wide["fentanyl_share"] = wide["Synthetic opioids, excl. methadone (T40.4)"] / wide["Number of Drug Overdose Deaths"]
    wide["opioid_share"] = wide["Opioids (T40.0-T40.4,T40.6)"] / wide["Number of Drug Overdose Deaths"]
    wide = wide.dropna(subset=["fentanyl_share", "opioid_share"])
    wide[["st_abbrev", "date", "fentanyl_share", "opioid_share"]].to_csv(DATA / "state_drug_shares.csv", index=False)
    print(f"state share rows={len(wide)}")


if __name__ == "__main__":
    main()
