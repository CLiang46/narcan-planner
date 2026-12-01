import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import Assumptions, allocate, municipality_table  # noqa: E402
from optimize import averted, optimize  # noqa: E402
from siting import coverage_gaps, haversine_km, suggest_sites  # noqa: E402
from uncertainty import RANGES, tornado  # noqa: E402


def toy(n=6, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.integers(20_000, 500_000, n).astype(float)
    d = rng.poisson(pop * 3e-4).astype(float) + 10
    t = pd.DataFrame({"fips": [f"01{i:03d}" for i in range(n)], "countyname": [f"C{i}" for i in range(n)],
                      "population": pop, "projected_deaths": d, "projected_fentanyl_deaths": d * 0.4,
                      "projected_opioid_deaths": d * 0.6, "opioid_share": 0.6, "est_events": d * 11,
                      "vulnerability": rng.random(n)})
    t["kits_needed"] = np.ceil(t["projected_opioid_deaths"] * 44)
    t["kits_low"], t["kits_high"] = t["kits_needed"] * 0.8, t["kits_needed"] * 1.2
    return t


def test_allocate_spends_at_most_budget():
    out = allocate(toy(), 10_000)
    assert 0 < out["allocated"].sum() <= 10_000


def test_existing_kits_zero_out_unmet_need():
    t = toy()
    out = allocate(t, 10_000, pd.Series({"01000": 1e9}))
    assert out.loc[out["fips"] == "01000", "unmet"].iloc[0] == 0
    assert out.loc[out["fips"] == "01000", "allocated"].iloc[0] == 0


def test_municipal_split_conserves_county_totals():
    t = allocate(toy(2), 5_000)
    places = pd.DataFrame({"place_id": ["01000-1", "01000-2", "01001-1"], "place": list("ABC"),
                           "fips": ["01000", "01000", "01001"], "population": [1000.0, 2000.0, 500.0]})
    m = municipality_table(t, places)
    for col in ["projected_deaths", "kits_needed"]:
        got = m.groupby("fips")[col].sum().sort_index().to_numpy()
        assert got == pytest.approx(t.set_index("fips")[col].sort_index().to_numpy())


def test_risk_weights_shift_burden_within_county():
    t = allocate(toy(1), 5_000)
    places = pd.DataFrame({"place_id": ["01000-1", "01000-2"], "place": ["A", "B"],
                           "fips": ["01000"] * 2, "population": [1000.0, 1000.0]})
    m = municipality_table(t, places, pd.Series({"01000-1": 3.0})).set_index("place_id")
    assert m.loc["01000-1", "kits_needed"] > m.loc["01000-2", "kits_needed"]


def test_optimizer_respects_budget_and_beats_proportional():
    t = toy(40)
    budget = 0.5 * t["kits_needed"].sum()
    o = optimize(t, budget)
    assert o["opt_kits"].sum() <= budget + 1
    assert o["opt_averted"].sum() >= o["prop_averted"].sum() * 0.999  # toy data makes proportional near-optimal; allow rounding
    assert (o["opt_kits"] <= 2 * o["kits_needed"] + 1).all()


def test_equity_floor_still_respects_budget():
    t = toy(40)
    budget = 0.3 * t["kits_needed"].sum()
    assert optimize(t, budget, equity_share=0.5)["opt_kits"].sum() <= budget + 1


def test_averted_is_increasing_and_concave():
    a = averted(5, 10, np.array([0, 10, 20, 30.0]), 0.6)
    assert (np.diff(a) > 0).all() and (np.diff(a, 2) < 0).all()


def test_haversine_known_distance():
    assert haversine_km(34.05, -118.24, 37.77, -122.42) == pytest.approx(559, rel=0.02)


def test_siting_flags_and_picks_uncovered_high_need_place():
    p = pd.DataFrame({"place": ["near", "far"], "lat": [34.0, 35.0], "lon": [-118.0, -118.0],
                      "kits_needed": [100.0, 500.0]})
    ph = pd.DataFrame({"name": ["rx"], "lat": [34.0], "lon": [-118.0]})
    gaps = coverage_gaps(p, ph, 8.0)
    assert gaps.iloc[0]["place"] == "far" and gaps.iloc[0]["gap"]
    assert suggest_sites(p, ph, 1, 8.0).iloc[0]["place"] == "far"


def test_tornado_sorted_and_covers_assumptions():
    tor = tornado(toy())
    assert set(tor["assumption"]) == set(RANGES)
    assert tor["swing"].is_monotonic_decreasing
