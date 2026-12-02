## Assumptions and caveats

**Data**
- County deaths: CDC VSRR provisional county overdose deaths (all drugs, 12-month-ending). Counts of 1-9 are suppressed and imputed as 5 (flagged `low_confidence`).
- Drug mix: CDC VSRR state-level deaths by drug class. Fentanyl share = synthetic opioids excl. methadone (T40.4) / all overdose deaths; opioid share = T40.0-T40.4,T40.6. The state share is applied to every county in the state, so within-state differences in drug mix are not captured. T40.4 is dominated by illicit fentanyl but is not strictly fentanyl-only.
- Population: Census 2024 county estimates.

**Planning parameters (labeled ESTIMATES: analyst approximations, not sourced or measured)**
All live in `parameters.py` with a low/mid/high range, a status label and a note on how to improve each.
- Overdose events per death: 10 (range 4-20). ESTIMATE.
- Share witnessed: 50% (30-70%). ESTIMATE.
- Kits per event: 2 (1-3). ESTIMATE.
- Reversal effectiveness (optimizer): 0.6 (0.4-0.8). ESTIMATE.
- Coverage target: 80% (60-100%). POLICY CHOICE, not measurable.
- The ranges drive the Monte Carlo and tornado analyses, so results are reported as ranges, not points. Treat any single kit number as an order-of-magnitude planning figure. To upgrade an estimate: derive events per death from state ED visit data (CDC DOSE), and cite studies for the rest, then set `status` in `parameters.py`.

**Model**
- `bayes` (default): empirical-Bayes hierarchical negative-binomial. A GLM on CDC Social Vulnerability Index (2022) covariates, log population density and state fixed effects gives each county a prior mean; the county's observed count updates it (conjugate gamma posterior). Predictive intervals for next year's count use a negative binomial; shape/rate are discounted by 0.2 to widen them (tuned on backtests, ~90% empirical coverage of the 90% interval). `simple` shrinks toward the national rate only.
- Trend: damped-trend exponential smoothing (ETS) on each state's monthly overdose series, applied as a multiplier to its counties (optional). State-level only, so county-specific trend shifts are missed.
- Backtest (counties with >=20 deaths, rolling origins, duplicate-FIPS bug fixed): MAPE naive 0.250, simple shrinkage 0.234, Bayes 0.245, Bayes+spatial 0.245, Bayes+ETS 0.227, Bayes+spatial+ETS 0.227. 90% intervals cover ~91% (Bayes) and ~93% (spatial+ETS). The neighbor-county feature adds almost nothing because state fixed effects already absorb it. Coverage is lowest (~84%) in the largest counties; see MODEL_CARD.md.
- Optimizer: assumes diminishing returns, benefit = deaths x effectiveness x (1 - exp(-kits/need)). Effectiveness (0.6) and the curve shape are assumptions. Per-county cap and equity floor are policy choices.
- Uncertainty: Monte Carlo and tornado analysis sample the planning parameters over the ranges in `uncertainty.RANGES`, which are judgement-based, not literature-derived.
- Siting: pharmacy locations come live from OpenStreetMap (incomplete in places); distance is straight-line from Census place centroids, not travel time.
- Need is a planning estimate, not clinical guidance, and does not model supply by pharmacy/standing orders, shelf life, or which settings (jails, shelters, EMS) matter most.
- Events per death (default 10) is still an unsourced estimate. PA EMS data gives only a floor (about 1 to 1.5 EMS naloxone administrations per death, 2020 to 2021), because EMS is one of many channels.
- Existing supply: upload a CSV with columns `fips,kits` to subtract it from need before allocating. Public data is bundled only for PA (cumulative since 2017, as of 2021-03-31), RI (2024 distributions) and KY (2025 distributions, unit unconfirmed): 189 of 3,133 counties. These are flows, not current stock, so they may over- or under-state supply. Counties without data are treated as 0, making their unmet need an upper bound. Uploads override public data.
- Municipalities: Census place populations (county parts) are used to split each county's estimate by population share, plus a "Balance of county" row. No public national municipal overdose counts exist, so every place in a county gets the same rate. Optionally upload `place_id,weight` (relative risk, default 1) to shift burden within a county using local data (e.g., EMS runs or poverty). Places in New England/NJ/NY-style townships are covered only as Census places.
