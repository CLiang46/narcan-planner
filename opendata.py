"""Open third-party data: registry, fetchers, and tidy outputs in data/open/.

Every fetcher returns a DataFrame and is wrapped by fetch_all(), so one failing
source never breaks the pipeline. Sources that cannot be fetched anonymously
(CDC WONDER, NEMSIS, SUDORS, commitments, jail bookings) are listed in SOURCES
with access='request' and have ready-to-send drafts in DATA_REQUESTS.md.
"""
import re
from pathlib import Path

import pandas as pd
import requests

OUT = Path("data/open")
HEADERS = {"User-Agent": "narcan-planner (open-data research)"}

# access: api = fetched automatically; request = needs a data request or user file
SOURCES = [
    dict(key="pa_ems", name="PA EMS naloxone administrations (overdose dispatches)", publisher="PA Dept. of Health via data.pa.gov",
         url="https://data.pa.gov/resource/wst4-3int", kind="EMS calls", level="county-year", access="api", states="PA"),
    dict(key="pa_arrests", name="PA opioid/drug seizures and arrests", publisher="PA State Police via data.pa.gov",
         url="https://data.pa.gov/resource/wmgc-6qvd", kind="drug enforcement", level="county-year", access="api", states="PA"),
    dict(key="pa_ed", name="PA ED visits for drug overdose (rate per 10,000 pop.)", publisher="PA Dept. of Health via data.pa.gov",
         url="https://data.pa.gov/resource/svnp-capx", kind="hospital ED", level="county-year", access="api", states="PA"),
    dict(key="ny_arrests", name="NY adult drug arrests by county", publisher="NY DCJS via data.ny.gov",
         url="https://data.ny.gov/resource/rikd-mt35", kind="drug enforcement", level="county-year", access="api", states="NY"),
    dict(key="city_arrests", name="Drug arrests/incidents: Los Angeles, Chicago, Montgomery Co. MD",
         publisher="City/county open data portals", url="https://data.lacity.org/resource/x4fz-zcf7", kind="drug enforcement",
         level="city-year (approximate keyword filters)", access="api", states="CA, IL, MD"),
    dict(key="cms_sdud", name="Medicaid State Drug Utilization: naloxone", publisher="CMS via data.medicaid.gov",
         url="https://data.medicaid.gov/dataset/61729e5a-7aa8-448c-8903-ba3e0cd0ea3c", kind="dispensing (Medicaid only)",
         level="state-year", access="api", states="all"),
    dict(key="openfda_ndc", name="Naloxone products registered with FDA (NDC)", publisher="openFDA",
         url="https://api.fda.gov/drug/ndc.json", kind="product catalog", level="product", access="api", states="national"),
    dict(key="samhsa_locator", name="SAMHSA treatment facility locator", publisher="SAMHSA FindTreatment.gov",
         url="https://findtreatment.gov/locator/exportsAsJson/v2", kind="treatment capacity", level="facility",
         access="api (unreliable; returned no rows when tested)", states="all"),
    dict(key="cdc_wonder", name="CDC WONDER final multiple-cause mortality", publisher="CDC NCHS",
         url="https://wonder.cdc.gov/mcd.html", kind="deaths by drug type", level="county-year", access="request", states="all"),
    dict(key="sudors", name="SUDORS / DOSE (state overdose surveillance)", publisher="CDC",
         url="https://www.cdc.gov/overdose-prevention/data-research/facts-stats/sudors-dashboard-fatal-overdose-data.html",
         kind="death circumstances", level="state", access="request", states="funded states"),
    dict(key="nemsis", name="NEMSIS national EMS dataset", publisher="NEMSIS TAC",
         url="https://nemsis.org/using-ems-data/request-research-data/", kind="EMS calls", level="agency/county", access="request", states="all"),
    dict(key="nsduh", name="NSDUH substate estimates", publisher="SAMHSA",
         url="https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health", kind="survey use rates",
         level="state/substate", access="download", states="all"),
    dict(key="ahrf", name="HRSA Area Health Resources Files", publisher="HRSA",
         url="https://data.hrsa.gov/topics/health-workforce/ahrf", kind="health workforce/facilities", level="county", access="download", states="all"),
    dict(key="nibrs", name="FBI NIBRS drug arrests by agency", publisher="FBI Crime Data Explorer",
         url="https://cde.ucr.cjis.gov/", kind="drug enforcement", level="agency", access="request (free API key)", states="all"),
    dict(key="commitments", name="Involuntary/voluntary treatment commitments", publisher="State courts/health depts.",
         url="", kind="commitments", level="county", access="request (public records; no open dataset found)", states="MA, FL, KY, others"),
    dict(key="jail_bookings", name="Jail bookings with drug charges", publisher="County sheriffs",
         url="", kind="bookings", level="county", access="request (public records) or user upload", states="varies"),
]


def _soda(domain: str, ident: str, params: dict, page: int = 50000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        p = {**params, "$limit": page, "$offset": offset}
        r = requests.get(f"https://{domain}/resource/{ident}.json", params=p, headers=HEADERS, timeout=120)
        r.raise_for_status()
        chunk = r.json()
        rows += chunk
        if len(chunk) < page:
            return pd.DataFrame(rows)
        offset += page


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower().replace("saint", "st"))


def county_name_map() -> dict:
    """(state, normalized county name) -> 5-digit FIPS, from the CDC file already downloaded."""
    d = pd.read_csv("data/cdc_overdoses.csv", dtype=str, usecols=["fips", "countyname", "st_abbrev"]).drop_duplicates("fips")
    return {(r.st_abbrev, _norm(re.sub(r"(?i)\s+(county|parish)$", "", r.countyname))): r.fips for r in d.itertuples()}


def fetch_pa_ems() -> pd.DataFrame:
    d = _soda("data.pa.gov", "wst4-3int", {
        "$select": "calendar_year,incident_county_fips_code,complaint_by_dispatch,count(*) as n",
        "$group": "calendar_year,incident_county_fips_code,complaint_by_dispatch"})
    d["fips"] = "42" + d["incident_county_fips_code"].astype(int).astype(str).str.zfill(3)
    d["year"] = d["calendar_year"].astype(int)
    d["n"] = d["n"].astype(int)
    d["overdose"] = d["complaint_by_dispatch"].str.contains("Overdose", case=False, na=False)
    g = d.groupby(["fips", "year"]).apply(
        lambda x: pd.Series({"ems_naloxone_admins": x["n"].sum(), "ems_overdose_dispatch_naloxone": x.loc[x["overdose"], "n"].sum()}),
        include_groups=False).reset_index()
    return g


def fetch_pa_arrests() -> pd.DataFrame:
    d = _soda("data.pa.gov", "wmgc-6qvd", {
        "$select": "year,fips_county_code,sum(incident_count) as incidents,sum(arrests) as arrests",
        "$group": "year,fips_county_code"})
    d["fips"] = "42" + d["fips_county_code"].astype(str).str.zfill(3)
    d["year"] = d["year"].astype(int)
    return d.assign(drug_incidents=d["incidents"].astype(float), drug_arrests=d["arrests"].astype(float))[
        ["fips", "year", "drug_incidents", "drug_arrests"]]


def fetch_pa_ed() -> pd.DataFrame:
    where = ("age_group='All Ages' AND race_group='All Races' AND gender='All Genders' "
             "AND type_of_rate like '%home location%' AND overdose_type in('Any Drug Overdose','Any Opioid Overdose')")
    d = _soda("data.pa.gov", "svnp-capx", {"$where": where, "$select": "county_fips_code,year,overdose_type,rate"})
    d["fips"] = "42" + d["county_fips_code"].astype(str).str.zfill(3)
    d["rate"] = pd.to_numeric(d["rate"], errors="coerce")
    d["year"] = d["year"].astype(int)
    d["col"] = d["overdose_type"].map({"Any Drug Overdose": "ed_drug_od_rate_per10k", "Any Opioid Overdose": "ed_opioid_od_rate_per10k"})
    return d.groupby(["fips", "year", "col"])["rate"].mean().unstack("col").reset_index()


def fetch_ny_arrests() -> pd.DataFrame:
    d = _soda("data.ny.gov", "rikd-mt35", {"$select": "county,year,drug_felony,drug_misdemeanor"})
    m = county_name_map()
    d["fips"] = d["county"].map(lambda c: m.get(("NY", _norm(c))))
    d = d.dropna(subset=["fips"])
    d["year"] = d["year"].astype(int)
    d["drug_arrests"] = pd.to_numeric(d["drug_felony"], errors="coerce") + pd.to_numeric(d["drug_misdemeanor"], errors="coerce")
    return d[["fips", "year", "drug_arrests"]].groupby(["fips", "year"], as_index=False).sum()


def fetch_city_arrests() -> pd.DataFrame:
    out = []
    la = _soda("data.lacity.org", "x4fz-zcf7", {"$select": "date_extract_y(arst_date) as year,count(*) as n",
                                                "$where": "grp_description='Narcotic Drug Laws'", "$group": "year"})
    out.append(la.assign(place="Los Angeles (city) PD", fips="06037", metric="narcotic drug law arrests"))
    mc = _soda("data.montgomerycountymd.gov", "4g4c-7xsi", {"$select": "date_extract_y(date) as year,count(*) as n",
                                                            "$where": "crimename2='Drug/Narcotic Violations'", "$group": "year"})
    out.append(mc.assign(place="Montgomery County MD police", fips="24031", metric="drug/narcotic violation incidents"))
    ch = _soda("data.cityofchicago.org", "dpt3-jri9", {
        "$select": "date_extract_y(arrest_date) as year,count(*) as n",
        "$where": "upper(charge_1_description) like '%CONTROLLED SUB%' OR upper(charge_1_description) like '%CANNABIS%' "
                  "OR upper(charge_1_description) like '%NARCOTIC%' OR upper(charge_1_description) like '%HEROIN%'",
        "$group": "year"})
    out.append(ch.assign(place="Chicago PD (keyword filter on lead charge)", fips="17031", metric="drug-charge arrests"))
    d = pd.concat(out, ignore_index=True)
    d["year"], d["n"] = d["year"].astype(int), d["n"].astype(int)
    return d[["fips", "place", "metric", "year", "n"]]


def fetch_cms_sdud() -> pd.DataFrame:
    ids = {2023: "d890d3a9-6b00-43fd-8b31-fcba4c8e2909", 2024: "61729e5a-7aa8-448c-8903-ba3e0cd0ea3c", 2025: "158a1baa-5506-400a-8ec3-97756f0b0536"}
    rows = []
    for yr, ident in ids.items():
        offset = 0
        while True:
            r = requests.post(f"https://data.medicaid.gov/api/1/datastore/query/{ident}/0", headers=HEADERS, timeout=120,
                              json={"conditions": [{"property": "product_name", "value": "%NALOXONE%", "operator": "LIKE"}],
                                    "limit": 5000, "offset": offset})
            r.raise_for_status()
            res = r.json().get("results", [])
            rows += res
            if len(res) < 5000:
                break
            offset += 5000
    d = pd.DataFrame(rows)
    for c in ["units_reimbursed", "number_of_prescriptions", "medicaid_amount_reimbursed"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["state"].str.len() == 2]
    return d.groupby(["state", "year"], as_index=False)[["units_reimbursed", "number_of_prescriptions", "medicaid_amount_reimbursed"]].sum()


def fetch_openfda() -> pd.DataFrame:
    rows, skip = [], 0
    while True:
        r = requests.get("https://api.fda.gov/drug/ndc.json", params={"search": "generic_name:naloxone", "limit": 100, "skip": skip},
                         timeout=60, headers=HEADERS)
        if r.status_code != 200:
            break
        res = r.json()["results"]
        rows += [{"product_ndc": x.get("product_ndc"), "brand_name": x.get("brand_name"), "labeler": x.get("labeler_name"),
                  "dosage_form": x.get("dosage_form"), "route": ",".join(x.get("route", []) or []),
                  "marketing_category": x.get("marketing_category")} for x in res]
        skip += 100
        if len(res) < 100:
            break
    return pd.DataFrame(rows)


def fetch_samhsa() -> pd.DataFrame:
    rows = []
    for page in range(1, 400):
        r = requests.get("https://findtreatment.gov/locator/exportsAsJson/v2", headers=HEADERS, timeout=60,
                         params={"sAddr": "19104", "limitType": 2, "limitValue": 5000, "pageSize": 100, "page": page, "sType": "SA"})
        j = r.json() if r.ok else {}
        if not j.get("rows"):
            break
        rows += j["rows"]
    if not rows:
        raise RuntimeError("SAMHSA locator returned no rows")
    return pd.DataFrame(rows)


FETCHERS = {"pa_ems": fetch_pa_ems, "pa_arrests": fetch_pa_arrests, "pa_ed": fetch_pa_ed, "ny_arrests": fetch_ny_arrests,
            "city_arrests": fetch_city_arrests, "cms_sdud": fetch_cms_sdud, "openfda_ndc": fetch_openfda, "samhsa_locator": fetch_samhsa}


def fetch_all(only=None) -> pd.DataFrame:
    """Fetch every API source; write data/open/<key>.csv and data/open/status.csv; never raises."""
    OUT.mkdir(parents=True, exist_ok=True)
    status = []
    for key, fn in FETCHERS.items():
        if only and key not in only:
            continue
        try:
            d = fn()
            d.to_csv(OUT / f"{key}.csv", index=False)
            status.append(dict(key=key, status="ok", rows=len(d), error=""))
        except Exception as e:  # keep the pipeline alive
            status.append(dict(key=key, status="failed", rows=0, error=str(e)[:200]))
    s = pd.DataFrame(status)
    s["fetched_at"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    s.to_csv(OUT / "status.csv", index=False)
    return s


def registry() -> pd.DataFrame:
    """SOURCES joined with the latest fetch status (manual sources show 'manual')."""
    r = pd.DataFrame(SOURCES)
    p = OUT / "status.csv"
    st = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["key", "status", "rows", "fetched_at"])
    r = r.merge(st[["key", "status", "rows", "fetched_at"]], on="key", how="left")
    r["status"] = r["status"].fillna("manual")
    return r


if __name__ == "__main__":
    print(fetch_all().to_string(index=False))
