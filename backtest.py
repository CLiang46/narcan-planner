"""Backtest: project county deaths 12 months ahead and compare with what CDC later reported.

Compares naive (repeat last value), simple shrinkage, Bayesian covariate model, and Bayesian + state ETS trends.
"""
import pandas as pd
from pathlib import Path

from forecast import load_state_series, state_trends
from model import Assumptions, county_table, load


def backtest(df: pd.DataFrame, a: Assumptions = Assumptions(), min_deaths: float = 20, step: int = 3,
             use_ets: bool = True) -> pd.DataFrame:
    dates = [pd.Timestamp(d) for d in sorted(df["monthendingdate"].unique())]
    have = set(dates)
    wide = load_state_series()
    rows = []
    keep = []
    for d in dates[::-1][::step]:
        target = d + pd.DateOffset(months=12)
        if target not in have or d - pd.DateOffset(months=12) not in have:
            continue
        actual = df[(df["monthendingdate"] == target) & ~df["suppressed"]][["fips", "deaths"]]
        variants = {"simple": county_table(df, a, as_of=d, method="simple"),
                    "bayes": county_table(df, a, as_of=d, method="bayes"),
                    "bayes_spatial": county_table(df, a, as_of=d, method="bayes", spatial=True)}
        if use_ets:
            variants["bayes_ets"] = county_table(df, a, as_of=d, method="bayes",
                                                 trends=state_trends(d, 12, wide))
            variants["bayes_spatial_ets"] = county_table(df, a, as_of=d, method="bayes", spatial=True,
                                                         trends=state_trends(d, 12, wide))
        base = variants["simple"]
        m = base[["fips", "deaths"]].rename(columns={"deaths": "deaths_now"}).merge(actual, on="fips")
        for name, t in variants.items():
            m = m.merge(t[["fips", "projected_deaths", "projected_low", "projected_high"]].rename(
                columns={"projected_deaths": name, "projected_low": name + "_lo", "projected_high": name + "_hi"}),
                on="fips")
        m = m[m["deaths"] >= min_deaths]
        if m.empty:
            continue
        keep.append(m.assign(as_of=d))
        err = lambda col: (abs(m[col] - m["deaths"]) / m["deaths"]).mean()
        row = {"as_of": d, "counties": len(m), "naive_mape": err("deaths_now")}
        for name in variants:
            row[name + "_mape"] = err(name)
        row["bayes_coverage90"] = ((m["deaths"] >= m["bayes_lo"]) & (m["deaths"] <= m["bayes_hi"])).mean()
        row["spatial_coverage90"] = ((m["deaths"] >= m["bayes_spatial_ets_lo"])
                                     & (m["deaths"] <= m["bayes_spatial_ets_hi"])).mean() if use_ets else None
        rows.append(row)
    backtest.county_detail = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    return pd.DataFrame(rows).sort_values("as_of")


if __name__ == "__main__":
    res = backtest(load())
    res.to_csv(Path(__file__).parent / "data" / "backtest.csv", index=False)
    backtest.county_detail.to_csv(Path(__file__).parent / "data" / "backtest_counties.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(res.drop(columns=["as_of", "counties"]).mean().round(3))
