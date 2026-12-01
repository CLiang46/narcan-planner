"""Data validation checks run after download (fail loudly on schema or range problems)."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


def validate() -> list[str]:
    errs = []
    cdc = pd.read_csv(DATA / "cdc_overdoses.csv", dtype={"fips": str})
    pop = pd.read_csv(DATA / "population.csv", dtype={"fips": str})
    places = pd.read_csv(DATA / "places.csv", dtype={"fips": str})
    shares = pd.read_csv(DATA / "state_drug_shares.csv")

    if not cdc["fips"].str.fullmatch(r"\d{5}").all():
        errs.append("cdc: malformed FIPS")
    if (cdc["provisional_drug_overdose"].dropna() < 0).any():
        errs.append("cdc: negative death counts")
    if (pop["population"] <= 0).any() or pop["fips"].duplicated().any():
        errs.append("population: non-positive or duplicate counties")
    if len(set(cdc["fips"]) - set(pop["fips"])) > 0.05 * cdc["fips"].nunique():
        errs.append("cdc/population: >5% of CDC counties lack population")
    num = shares.select_dtypes("number")
    share_cols = [c for c in num if "share" in c]
    if share_cols and not num[share_cols].stack().between(0, 1.5).all():
        errs.append("state shares: outside plausible range")
    if (places["population"] < 0).any():
        errs.append("places: negative population")
    return errs


if __name__ == "__main__":
    problems = validate()
    print("OK" if not problems else "\n".join(problems))
    raise SystemExit(1 if problems else 0)
