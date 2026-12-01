"""Drug-mix trends: national/regional overdose deaths by specific drug (CDC VSRR, 12-month-ending).

Naloxone reverses opioid overdoses but not xylazine sedation (or stimulant overdoses), so a rising non-opioid
co-involvement share changes messaging (rescue breathing, calling EMS) as well as kit need.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
DRUGS = ["Fentanyl", "Xylazine", "Methamphetamine", "Cocaine", "Heroin"]


def load_trends() -> pd.DataFrame:
    return pd.read_csv(DATA / "drug_trends.csv", parse_dates=["date"])


def drug_series(area: str = "United States", drugs=DRUGS) -> pd.DataFrame:
    d = load_trends()
    d = d[(d["area"] == area) & d["drug"].isin(drugs)]
    return d.pivot_table(index="date", columns="drug", values="deaths").sort_index()


def xylazine_share_of_fentanyl(area: str = "United States") -> pd.Series:
    """Deaths naming xylazine per death naming fentanyl; an upper-bound proxy for co-involvement
    (xylazine deaths almost always also involve an opioid, but this is not computed record by record)."""
    s = drug_series(area, ["Fentanyl", "Xylazine"])
    return (s["Xylazine"] / s["Fentanyl"]).rename("xylazine_per_fentanyl_death")


def areas() -> list[str]:
    return sorted(load_trends()["area"].unique(), key=lambda a: (a != "United States", a))
