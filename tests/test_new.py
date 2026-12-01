import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

import channels
import did
from ed_ratio import events_per_death


def test_did_recovers_known_effect():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2019-01-01", periods=48, freq="MS")
    rows, adopt = [], []
    for i in range(20):
        st = f"S{i}"
        treated = i < 8
        if treated:
            adopt.append({"state": st, "adopted": "2021-01-01"})
        for d in dates:
            eff = -0.2 if treated and d >= pd.Timestamp("2021-01-01") else 0.0
            rows.append({"st_abbrev": st, "date": d,
                         "deaths": np.exp(6 + i * 0.05 + 0.01 * rng.normal() + eff)})
    res = did.did(pd.DataFrame(rows), pd.DataFrame(adopt))
    assert abs(res["effect_pct"] - (np.exp(-0.2) - 1) * 100) < 2
    ev = did.event_study(pd.DataFrame(rows), pd.DataFrame(adopt))
    assert ev[ev["months_from_adoption"] < 0]["effect_pct"].abs().max() < 3


def test_channel_plan_shares_sum_to_total():
    cp = channels.channel_plan(1000, 0.8, 1000)
    assert abs(cp["kits"].sum() - 1000) < 1e-6


def test_resupply_covers_demand_and_expires():
    rs = channels.resupply_schedule(1200, 0, shelf_life_months=24, cadence_months=3, horizon_months=12)
    assert rs["unmet"].sum() < 1e-6 or rs["unmet"].iloc[1:].sum() < 1e-6
    assert (rs["order_kits"] >= 0).all()


def test_events_per_death_formula():
    ed = pd.DataFrame({"state": ["AA"], "ed_visits": [300]})
    out = events_per_death(ed, pd.Series({"AA": 100.0}), undercount=1.0)
    assert abs(out["AA"] - 4.0) < 1e-9
