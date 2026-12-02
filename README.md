# Narcan Planner

Estimates overdose burden for every US county and municipality and recommends how many naloxone (Narcan) kits to distribute, with uncertainty, an allocation optimizer, and pharmacy-gap siting.

## Features
- **Bayesian county model**: hierarchical negative binomial on CDC SVI covariates with predictive intervals; state-level ETS trend forecasts.
- **County and municipality views**: a place explorer with kit-calculation breakdown and trend; municipalities are population-share downscaled (no public municipal overdose data exists).
- **Optimization**: water-filling allocation of a fixed kit budget that maximizes expected deaths averted, with an equity floor, compared against proportional allocation.
- **Uncertainty**: Monte Carlo ranges and tornado sensitivity on the planning assumptions.
- **Siting**: live OpenStreetMap pharmacy query, coverage gaps and greedy suggestions for new distribution sites.
- **Backtest**: rolling-origin comparison against naive and simple baselines.
- **Engineering**: Streamlit app, FastAPI service, pytest suite, data validation, Dockerfile, GitHub Actions CI.

## Run
```
pip install -r requirements.txt
python fetch_data.py       # downloads CDC, Census, SVI data into data/
python validate.py         # schema and range checks
streamlit run app.py       # UI
uvicorn api:app            # API, docs at /docs (e.g. /counties/04013)
python backtest.py         # regenerates data/backtest.csv
pytest -q tests
```
Docker: `docker build -t narcan . && docker run -p 8501:8501 narcan`.

## Headline results (default assumptions, latest CDC data)
- About 61.7k projected overdose deaths nationally over the next 12 months and about 339k kits needed. Maricopa County, AZ has the largest need (~11.7k kits).
- Backtest (counties with >=20 deaths): MAPE naive 0.250, simple shrinkage 0.234, Bayes 0.245, Bayes+ETS 0.227. 90% intervals cover ~91%.

## Additional features
- Drug-mix trends incl. xylazine (US/HHS regions), neighbor-county spatial option, scenario comparison, channel split and resupply planning (all channel numbers are ESTIMATES), PDF county briefs, exploratory difference-in-differences policy evaluation (upload adoption dates; none bundled), fairness error analysis (`python fairness.py`).
- Optional uploads: state ED visits (derives events per death), county drug mix. Neither is publicly available as an API, so neither is bundled.
- Docs: `MODEL_CARD.md`, `POLICY_BRIEF.md`. Deploy: see "Deploy" below.

## Demographics
`demographics.py` (Demographics tab) tables deaths by community characteristic: counties are grouped into quartiles of poverty, minority share, unemployment, uninsured and no-HS-diploma (SVI/ACS), with CDC deaths per 100k. Deaths per 100k rise with minority share and unemployment; poverty is not monotone. These are ecological (county-level) and suppressed counties (under 10 deaths) count as 0, understating rates. Race, ethnicity, sex and age splits of deaths come from CDC NCHS and exist only nationally, only through 2016, with Black, White and Hispanic categories only. No public county-level race or income breakdown of overdose deaths exists.

## Open data and cross-reference
`python opendata.py` fetches open third-party data into `data/open/` (also run by `fetch_data.py` and the weekly refresh): PA EMS naloxone administrations, PA drug arrests/seizures and ED overdose visit rates, NY drug arrests by county, LA/Chicago/Montgomery Co. MD drug arrests, Medicaid naloxone utilization (state, Medicaid only), and the FDA naloxone product list. SAMHSA's treatment locator is wired in but returned no rows when tested. `crossref.py` joins these to CDC deaths and reports per-state, per-year Spearman correlations (the app's "Open data & cross-reference" tab). Findings so far: PA ED overdose rates and EMS naloxone track CDC deaths (rho about 0.4 to 0.66); drug arrests barely do (mostly not significant). PA EMS gives an empirical floor of roughly 1 to 1.5 naloxone administrations per death, which is a lower bound only. These are ecological associations, not causal. Sources with no anonymous API (CDC WONDER, NEMSIS, SUDORS, NIBRS, commitments, jail bookings) have draft requests in [DATA_REQUESTS.md](DATA_REQUESTS.md); none has been sent, and no open dataset for treatment commitments or jail bookings was found. Uploaded files for these plug into the same tab.

## Existing naloxone supply
No national county-level dataset of kits in circulation exists. `existing.py` pulls the real public county data found: PA (cumulative first-responder kits since 2017, data to 2021), RI (kits distributed 2024, municipalities rolled up to counties), KY (naloxone distributions 2025 from the unofficial RADOR-KY dashboard API; kits-vs-doses unit unconfirmed). That is 189 of 3,133 counties. None is current stock. All other counties show 0 because data is missing, so their unmet need is an upper bound; upload `fips,kits` (template in the sidebar) to override. States with only dispensing, EMS-administration, location or state-total data (e.g. CT, NY, VT, VA, ME, IN, MD, WI) are not used as county kit counts.

## Deploy
Push to GitHub, then create an app on Streamlit Community Cloud pointing at `app.py`. The app downloads data on first start if `data/` is empty. `.github/workflows/refresh.yml` refreshes data weekly.
- Honest finding: covariates do not improve point accuracy over simple shrinkage; they provide calibrated intervals. At a 100k-kit budget, optimized allocation barely beats proportional (5,815 vs 5,805 deaths averted) because need and benefit are nearly proportional.

## Limitations
See [ASSUMPTIONS.md](ASSUMPTIONS.md). Kit-planning parameters (events per death, witnessed share, kits per event, coverage) are unsourced placeholders; replace them with local data before decisions. Municipal figures inherit their county's rate. This is a planning aid, not clinical guidance.

## Data sources
CDC VSRR provisional overdose deaths (county and state), Census population and place estimates, CDC/ATSDR Social Vulnerability Index, Census Gazetteer, OpenStreetMap, data.pa.gov (PA naloxone kits), RI Dept. of Health ArcGIS (RI kits), RADOR-KY (KY naloxone distributions).
