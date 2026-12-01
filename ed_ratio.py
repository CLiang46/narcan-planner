"""Derive state-specific overdose events per death from emergency-department (ED) visit counts.

Public ED data (e.g. CDC DOSE) is not served through a stable API, so this takes an optional CSV
`state,ed_visits` (annual overdose ED visits; match the deaths basis you use).
events_per_death = (ED visits * undercount + deaths) / deaths: an event is either a death or a nonfatal
presentation. ED visits miss nonfatal events that never reach a hospital, so `undercount` scales them up
(an ESTIMATE, see parameters.py).
"""
import pandas as pd

from parameters import mid


def events_per_death(ed: pd.DataFrame, deaths_by_state: pd.Series, undercount: float | None = None,
                     bounds: tuple[float, float] = (2.0, 40.0)) -> pd.Series:
    f = mid("ed_undercount") if undercount is None else undercount
    d = ed.set_index("state")["ed_visits"].astype(float)
    common = d.index.intersection(deaths_by_state.index)
    out = (d[common] * f + deaths_by_state[common]) / deaths_by_state[common].clip(lower=1)
    return out.clip(*bounds).rename("events_per_death")
