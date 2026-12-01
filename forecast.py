"""State-level damped-trend exponential smoothing forecasts of 12-month-ending overdose deaths."""
from pathlib import Path

import numpy as np
import pandas as pd
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing

DATA = Path(__file__).parent / "data"


def load_state_series() -> pd.DataFrame:
    s = pd.read_csv(DATA / "state_deaths.csv", parse_dates=["date"])
    return s.pivot_table(index="date", columns="st_abbrev", values="deaths").sort_index()


def ets_factor(series: pd.Series, horizon: int = 12) -> float:
    """Forecast value at +horizon divided by the latest value."""
    y = series.dropna()
    if len(y) < 24 or y.iloc[-1] <= 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(np.log(y.to_numpy()), trend="add", damped_trend=True).fit()
        return float(np.exp(fit.forecast(horizon)[-1] - np.log(y.iloc[-1])))


def state_trends(as_of, horizon: int = 12, wide: pd.DataFrame | None = None) -> dict:
    """Map state -> projected ratio of deaths `horizon` months after as_of (NaN-free)."""
    wide = load_state_series() if wide is None else wide
    hist = wide[wide.index <= pd.Timestamp(as_of)]
    out = {st: ets_factor(hist[st], horizon) for st in hist.columns}
    return {k: v for k, v in out.items() if np.isfinite(v)}


def backtest(horizon: int = 12, step: int = 3) -> pd.DataFrame:
    wide = load_state_series()
    rows = []
    for i in range(36, len(wide) - horizon, step):
        d = wide.index[i]
        t = state_trends(d, horizon, wide)
        now, later = wide.iloc[i], wide.iloc[i + horizon]
        prev = wide.iloc[i - horizon]
        common = [s for s in t if s in later.index and later[s] > 0 and prev.get(s, 0) > 0]
        nat = now[common].sum() / prev[common].sum()
        ets = np.array([now[s] * t[s] for s in common])
        act = later[common].to_numpy()
        rows.append({
            "as_of": d,
            "ets_mape": np.mean(abs(ets - act) / act),
            "naive_mape": np.mean(abs(now[common].to_numpy() - act) / act),
            "national_trend_mape": np.mean(abs(now[common].to_numpy() * nat - act) / act),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = backtest()
    print(res.tail(8).to_string(index=False))
    print(res[["ets_mape", "naive_mape", "national_trend_mape"]].mean().round(3))
