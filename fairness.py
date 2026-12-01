"""Error analysis: do backtest errors differ across county groups (vulnerability, density, minority share, size)?"""
from pathlib import Path

import pandas as pd

from bayes import load_svi

DATA = Path(__file__).parent / "data"


def by_group(detail: pd.DataFrame, model: str = "bayes_ets") -> pd.DataFrame:
    """Error metrics by quartile of each grouping variable. bias = mean signed percent error."""
    svi = load_svi()[["fips", "RPL_THEMES", "log_density", "EP_MINRTY"]]
    d = detail.merge(svi, on="fips", how="left")
    d["ape"] = (d[model] - d["deaths"]).abs() / d["deaths"]
    d["signed_pct_err"] = (d[model] - d["deaths"]) / d["deaths"]
    d["in_interval"] = (d["deaths"] >= d[model + "_lo"]) & (d["deaths"] <= d[model + "_hi"])
    out = []
    for col, label in [("RPL_THEMES", "Social vulnerability"), ("log_density", "Population density"),
                       ("EP_MINRTY", "Percent minority population"), ("deaths", "County deaths (size)")]:
        q = pd.qcut(pd.to_numeric(d[col], errors="coerce"), 4,
                    labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], duplicates="drop")
        g = d.groupby(q, observed=True).agg(counties=("fips", "size"), mape=("ape", "mean"),
                                            bias=("signed_pct_err", "mean"), coverage90=("in_interval", "mean"))
        g.insert(0, "group", label)
        out.append(g.reset_index(names="quartile"))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    detail = pd.read_csv(DATA / "backtest_counties.csv", dtype={"fips": str})
    res = by_group(detail)
    res.to_csv(DATA / "fairness.csv", index=False)
    print(res.round(3).to_string(index=False))
