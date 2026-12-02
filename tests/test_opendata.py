import pandas as pd

import crossref
import opendata


def test_norm_matches_name_variants():
    assert opendata._norm("St. Lawrence") == opendata._norm("Saint Lawrence")


def test_registry_flags_manual_sources():
    r = opendata.registry()
    assert r.loc[r["key"] == "nemsis", "status"].iloc[0] == "manual"
    assert set(r["access"].str.split().str[0]) >= {"api", "request"}


def test_correlation_detects_monotone_relation_and_skips_small_groups():
    n = 30
    fips = [f"42{i:03d}" for i in range(n)]
    p = pd.DataFrame({"fips": fips, "year": 2022, "population": 100_000, "cdc_deaths": range(10, 10 + n),
                      "drug_arrests": [x * 2 for x in range(n)]})
    out = crossref.correlations(p)
    assert abs(out["spearman_rho"].iloc[0] - 1.0) < 1e-9
    assert crossref.correlations(p.head(5)).empty


def test_events_per_death_floor():
    p = pd.DataFrame({"fips": ["42001", "42003"], "year": 2021, "cdc_deaths": [10.0, 30.0],
                      "ems_overdose_dispatch_naloxone": [20.0, 20.0]})
    assert crossref.events_per_death_lower_bound(p)["ems_naloxone_per_death"].iloc[0] == 1.0
