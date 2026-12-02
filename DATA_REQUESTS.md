# Data requests

These sources have no anonymous API. Each draft below is ready to adapt and send. They must come from you: they need your name, affiliation, and in some cases a signed data use agreement. Nothing here has been submitted. Aggregate counts only; never request patient-level or identifiable records.

Once you have a file, upload it in the app (tab "Open data & cross-reference") as a CSV with `fips`, `year`, and numeric columns such as `jail_bookings`, `commitments_involuntary`, `commitments_voluntary`, `ems_calls`.

## 1. NEMSIS (national EMS data, suspected overdose calls and naloxone use)
- Where: https://nemsis.org/using-ems-data/request-research-data/
- Ask for: aggregate counts by county and year of 911 responses with a primary or secondary impression of poisoning/overdose, and of naloxone administration, 2018 to latest.
- Notes: the public research dataset is free but needs a request and agreement; not every agency reports, so coverage varies.

## 2. CDC WONDER (final deaths by drug type and county)
- Where: https://wonder.cdc.gov/mcd.html (no usable API for county-level data)
- Query: Multiple Cause of Death, group by County and Year, ICD-10 underlying cause X40-X44, X60-X64, X85, Y10-Y14; add multiple cause T40.4 (synthetic opioids, mainly fentanyl), T40.1, T40.2, T43.6, T40.5.
- Export as tab-delimited, then save fips, year, deaths as a CSV. Counts under 10 are suppressed.

## 3. SUDORS / DOSE (circumstances of death, nonfatal ED)
- Where: CDC Overdose Data to Action dashboards (SUDORS, DOSE). The state health department holds county detail.
- Draft: "I am building an open naloxone-planning tool. Could you share aggregate counts of fatal overdoses by county and year with circumstance flags (bystander present, naloxone administered), with small cells suppressed per your policy?"

## 4. FBI NIBRS (drug arrests by agency)
- Get a free API key at https://api.data.gov/signup/ then use the Crime Data Explorer API (https://cde.ucr.cjis.gov/). Agency-level, not county; participation is incomplete.

## 5. SAMHSA NSDUH and HRSA AHRF (bulk downloads)
- NSDUH substate tables: https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health
- AHRF county file: https://data.hrsa.gov/topics/health-workforce/ahrf
- Download, save the county columns you need as CSV, upload as above.

## 6. Public-records requests (commitments, jail bookings, local EMS)
No open dataset was found for treatment commitments or jail bookings with drug charges. Relevant statutes by state: Massachusetts Section 35 (M.G.L. c.123 s.35), Florida Marchman Act (Fla. Stat. ch. 397), Kentucky Casey's Law (KRS 222.430 to 222.437). Other states have equivalents; ask the court clerk or health department.

Template (edit brackets):

> To: [Records custodian, agency name]
> Under [state public records law], I request aggregate, de-identified counts for [county/state], by month or quarter for [years]:
> 1. Petitions filed and orders granted for involuntary substance-use treatment commitment, by type of order.
> 2. Voluntary admissions to publicly funded substance-use treatment, if tracked.
> 3. Jail bookings where a drug charge (possession, distribution, paraphernalia) was the lead or any charge, by county.
> 4. EMS responses coded as suspected overdose/poisoning, and naloxone administrations.
> Please provide the data as CSV or Excel. I do not request any names or identifying information; suppress cells under [10] if required. I am willing to pay reasonable fees up to $[amount].
> [Name, affiliation, contact]

## Status log
Record each request here: date sent, agency, reference number, outcome.

| Date | Agency | Request | Reference | Outcome |
|------|--------|---------|-----------|---------|
|      |        |         |           |         |
