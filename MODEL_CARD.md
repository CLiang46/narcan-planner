# Model card

## Intended use
Planning-level estimates of county and municipal naloxone need and allocation for public-health analysts. Not for clinical decisions, individual risk scoring, or enforcement.

## Data
CDC VSRR provisional county overdose deaths (12-month-ending), CDC state drug-class mix, CDC Social Vulnerability Index, Census population and places, CDC drug-involvement trends (US/HHS regions). Suppressed counts (1-9) are imputed at 5.

## Models
Hierarchical negative-binomial (covariates + state effects, optional neighbor-county feature), simple shrinkage baseline, state-level ETS trend adjustment. Kit need = deaths x drug share x (1 + events per death) x witnessed share x coverage target x kits per event. Four of these multipliers are unsourced ESTIMATES (see `parameters.py`) and dominate the uncertainty.

## Performance (rolling-origin backtest, counties with >=20 deaths)
MAPE: naive 0.250, simple 0.234, Bayes 0.245, Bayes+ETS 0.227. 90% interval coverage ~91-93%.

## Fairness / subgroup checks (Bayes+ETS, `python fairness.py`, `data/fairness.csv`)
- Mean signed error is positive (about +2% to +10%) in every group: the model tends to over-project.
- Coverage is lowest in the largest counties (~84%) and the densest quartile (~86%), so intervals there are too narrow.
- MAPE is higher in small, rural, low-density counties (about 0.25-0.29) than in large ones (0.16).
- Highest-vulnerability counties have slightly lower MAPE (0.218) and coverage ~90%, so no sign of worse accuracy there, but this checks accuracy against reported deaths only, not whether reporting itself is equitable.

## Limitations
- Municipal values are population-share downscaling; no public municipal overdose data exists.
- County drug mix is the state mix applied to counties unless a county file is uploaded.
- Death data under-count in places with poor death-certificate drug specificity.
- No causal claims: the policy-evaluation tab is exploratory and needs user-supplied adoption dates.
- Naloxone does not reverse xylazine or non-opioid overdoses.
- Existing-kit data exists publicly for only PA, RI and KY (189 of 3,133 counties; flows, not stock). Elsewhere unmet need is an upper bound unless the user uploads counts.
- Cross-referenced open indicators (EMS, ED, arrests) cover only PA, NY and a few city agencies; associations are ecological and arrests reflect enforcement as much as use. CDC suppression of counts under 10 drops small counties from the comparisons.
