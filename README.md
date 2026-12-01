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

## Deploy
Push to GitHub, then create an app on Streamlit Community Cloud pointing at `app.py`. The app downloads data on first start if `data/` is empty. `.github/workflows/refresh.yml` refreshes data weekly.
- Honest finding: covariates do not improve point accuracy over simple shrinkage; they provide calibrated intervals. At a 100k-kit budget, optimized allocation barely beats proportional (5,815 vs 5,805 deaths averted) because need and benefit are nearly proportional.

## Limitations
See [ASSUMPTIONS.md](ASSUMPTIONS.md). Kit-planning parameters (events per death, witnessed share, kits per event, coverage) are unsourced placeholders; replace them with local data before decisions. Municipal figures inherit their county's rate. This is a planning aid, not clinical guidance.

## Data sources
CDC VSRR provisional overdose deaths (county and state), Census population and place estimates, CDC/ATSDR Social Vulnerability Index, Census Gazetteer, OpenStreetMap.
