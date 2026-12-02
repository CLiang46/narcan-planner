import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from forecast import state_trends
from model import Assumptions, allocate, county_table, load, load_places, load_shares, municipality_table
from optimize import optimize
from siting import attach_coords, coverage_gaps, fetch_pharmacies, haversine_km, suggest_sites
from parameters import PARAMS, mid
from uncertainty import RANGES, monte_carlo, tornado

st.set_page_config(page_title="Narcan Planner", layout="wide")


def _ensure_data():
    if not (Path(__file__).parent / "data" / "counties.geojson").exists():
        import fetch_data
        with st.spinner("First run: downloading public data (a few minutes)..."):
            fetch_data.main()


_ensure_data()
st.title("County naloxone (Narcan) need planner")
st.caption("CDC provisional overdose deaths + state drug-class mix + CDC Social Vulnerability + Census population. "
           "County fentanyl figures apply each state's share to its counties (estimate). "
           "Planning parameters in the sidebar are labeled ESTIMATES (unsourced approximations), not measured values.")


def _slider(key, label, lo, hi):
    p = PARAMS[key]
    return st.sidebar.slider(f"{label} [{'estimate' if 'ESTIMATE' in p.status else 'policy'}]", lo, hi, p.mid,
                             help=f"{p.status}. {p.meaning}. Plausible range {p.low}-{p.high}. "
                                  f"To improve: {p.how_to_improve}.")


a = Assumptions(
    nonfatal_per_death=_slider("nonfatal_per_death", "Overdose events per death", 1.0, 30.0),
    witnessed_share=_slider("witnessed_share", "Share of events witnessed", 0.1, 1.0),
    kits_per_event=_slider("kits_per_event", "Kits used per event", 1.0, 4.0),
    coverage_target=_slider("coverage_target", "Coverage target", 0.1, 1.0),
)
basis_label = st.sidebar.radio(
    "Deaths used for need",
    ["Opioid-involved (naloxone reverses all opioids)", "Fentanyl / synthetic opioids only", "All drug overdoses"])
basis = {"O": "opioid", "F": "fentanyl", "A": "all"}[basis_label[0]]
method = {"B": "bayes", "S": "simple"}[st.sidebar.radio(
    "Model", ["Bayesian (covariates + intervals)", "Simple shrinkage"])[0]]
use_ets = st.sidebar.checkbox("State-level forecast trends (ETS)", value=True)
use_spatial = st.sidebar.checkbox("Add neighbor-county feature (spatial)", value=False,
                                  help="Adds mean rate of the 8 nearest counties as a covariate. Backtest shows little gain.")
budget = st.sidebar.number_input("Kit budget to allocate", 0, 100_000_000, 100_000, step=10_000)
use_public = st.sidebar.checkbox("Include public existing-kit data (PA, RI, KY only)", value=True,
                                 help="PA: cumulative first-responder kits since 2017 (data to 2021). RI: kits "
                                      "distributed in 2024. KY: naloxone distributions in 2025 (unit not confirmed). "
                                      "None is current stock; no other state publishes county kit counts "
                                      "in machine-readable form.")
upload = st.sidebar.file_uploader("Existing kits CSV (fips,kits) - overrides public data", type="csv")
edupload = st.sidebar.file_uploader("State ED visits CSV (state,ed_visits) - optional", type="csv")
shupload = st.sidebar.file_uploader("County drug-mix CSV (fips,fentanyl_share,opioid_share) - optional", type="csv")
wupload = st.sidebar.file_uploader("Municipal risk weights CSV (place_id,weight)", type="csv")


@st.cache_data
def get_data():
    return load(), load_shares()


@st.cache_data
def get_geojson():
    return json.loads((Path(__file__).parent / "data" / "counties.geojson").read_text())


@st.cache_data
def get_trends(as_of):
    return state_trends(as_of)


@st.cache_data
def get_table(a, basis, method, use_ets, spatial=False, ebs=None, cshares=None):
    d, s = get_data()
    return county_table(d, a, shares=s, basis=basis, method=method, spatial=spatial,
                        events_by_state=ebs, county_shares=cshares,
                        trends=get_trends(d["monthendingdate"].max()) if use_ets else None)


@st.cache_data
def get_backtest():
    f = Path(__file__).parent / "data" / "backtest.csv"
    return pd.read_csv(f, parse_dates=["as_of"]) if f.exists() else None


df, shares = get_data()
ebs = None
if edupload is not None:
    from ed_ratio import events_per_death
    _d = df[df["monthendingdate"] == df["monthendingdate"].max()]
    ebs = events_per_death(pd.read_csv(edupload), _d.groupby("st_abbrev")["deaths"].sum())
cshares = None
if shupload is not None:
    cshares = pd.read_csv(shupload, dtype={"fips": str})
    cshares["fips"] = cshares["fips"].str.zfill(5)
table = get_table(a, basis, method, use_ets, use_spatial, ebs, cshares)
states = sorted(table["st_abbrev"].unique())
sel = st.sidebar.multiselect("States", states)
if sel:
    table = table[table["st_abbrev"].isin(sel)]

import existing as ex_mod
ex_up = None
if upload is not None:
    ex_up = pd.read_csv(upload, dtype={"fips": str})
    ex_up["fips"] = ex_up["fips"].str.zfill(5)
    ex_up = ex_up.dropna(subset=["kits"])
existing, ex_cov = ex_mod.combine(ex_mod.load_public() if use_public else None, ex_up)
alloc = allocate(table, budget, existing)
alloc["existing_data"] = alloc["fips"].map(ex_cov).fillna("none")
st.sidebar.download_button("Download existing-kits template", ex_mod.template(table), "existing_kits_template.csv")
weights = None
if wupload is not None:
    w = pd.read_csv(wupload, dtype={"place_id": str})
    weights = w.set_index("place_id")["weight"]
muni = municipality_table(alloc, load_places(), weights)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Projected deaths (next 12 mo)", f"{table['projected_deaths'].sum():,.0f}")
c2.metric("Projected fentanyl deaths (est.)", f"{table['projected_fentanyl_deaths'].sum():,.0f}")
c3.metric("Kits needed", f"{table['kits_needed'].sum():,.0f}")
c4.metric("Unmet need", f"{alloc['unmet'].sum():,.0f}")
n_cov = int((alloc["existing_data"] != "none").sum())
st.caption(f"Existing-kit data covers {n_cov} of {len(alloc)} counties; the rest show 0 because data is "
           "missing, not because no kits exist, so their unmet need is an upper bound.")

(tab_map, tab_table, tab_explore, tab_opt, tab_site, tab_unc, tab_bt, tab_mix, tab_chan, tab_pol,
 tab_scn, tab_demo, tab_open, tab_notes) = st.tabs(
    ["Map", "Table", "Explore a place", "Optimize", "Siting", "Uncertainty", "Backtest", "Drug mix",
     "Channels & resupply", "Policy evaluation", "Scenarios", "Demographics", "Open data & cross-reference", "Assumptions"])

with tab_map:
    metric = st.selectbox("Color by", ["kits_per_1k_pop", "kits_needed", "rate_per_100k", "unmet"])
    fig = px.choropleth(alloc, geojson=get_geojson(), locations="fips", color=metric,
                        hover_name="countyname", hover_data=["st_abbrev", "kits_needed", "allocated"],
                        scope="usa", color_continuous_scale="YlOrRd",
                        range_color=(0, alloc[metric].quantile(0.98)))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")

cols = ["countyname", "st_abbrev", "population", "raw_rate_per_100k", "rate_per_100k", "projected_deaths",
        "projected_fentanyl_deaths", "kits_needed", "existing_kits", "existing_data", "unmet", "allocated",
        "low_confidence"]
with tab_table:
    level = st.radio("Level", ["County", "Municipality"], horizontal=True)
    if level == "County":
        st.dataframe(alloc[cols].round(1), width="stretch", hide_index=True)
        st.download_button("Download CSV", alloc[cols].to_csv(index=False), "allocation.csv")
    else:
        mcols = ["place", "county", "st_abbrev", "population", "rate_per_100k", "projected_deaths",
                 "projected_fentanyl_deaths", "kits_needed", "unmet", "allocated"]
        q = st.text_input("Search municipality")
        mt = muni[muni["place"].str.contains(q, case=False)] if q else muni
        st.caption("Municipal values are population-share downscaling of county estimates, not local counts.")
        st.dataframe(mt[mcols].round(1), width="stretch", hide_index=True)
        st.download_button("Download CSV", mt[mcols].to_csv(index=False), "municipal_allocation.csv")

with tab_explore:
    st.caption("Inspect any county or municipality: how its estimate is built, its trend, and its neighbors.")
    sc1, sc2, sc3 = st.columns(3)
    st_sel = sc1.selectbox("State", sorted(alloc["st_abbrev"].unique()))
    cs = alloc[alloc["st_abbrev"] == st_sel].sort_values("countyname")
    cty = sc2.selectbox("County", cs["countyname"])
    crow = cs[cs["countyname"] == cty].iloc[0]
    mm = muni[muni["fips"] == crow["fips"]].sort_values("population", ascending=False)
    pick = sc3.selectbox("Municipality", ["(whole county)"] + mm["place"].tolist())
    r = crow if pick == "(whole county)" else mm[mm["place"] == pick].iloc[0]
    is_muni = pick != "(whole county)"
    natl = alloc["rate_per_100k"]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Population", f"{r['population']:,.0f}")
    lo_hi = f"90% range {r['projected_low']:,.0f}-{r['projected_high']:,.0f}" if method == "bayes" else None
    e2.metric("Projected deaths / yr", f"{r['projected_deaths']:,.1f}", lo_hi, delta_color="off")
    e3.metric("Kits needed", f"{r['kits_needed']:,.0f}",
              f"range {r['kits_low']:,.0f}-{r['kits_high']:,.0f}" if method == "bayes" else None, delta_color="off")
    e4.metric("Death rate per 100k", f"{r['rate_per_100k']:.1f}",
              f"{(natl < r['rate_per_100k']).mean():.0%} of counties are lower", delta_color="off")
    if is_muni:
        st.info(f"{pick} inherits {cty} County's rate; its share of the county is {r['share']:.1%} by population"
                + (" (risk-weighted)." if weights is not None else "."))
    if crow["low_confidence"]:
        st.warning("County deaths were suppressed (1-9) and imputed; treat this estimate as low confidence.")
    if crow["existing_data"] == "none":
        st.info("No existing-kit data for this county (shown as 0). Unmet need is an upper bound.")
    else:
        st.info(f"Existing kits come from {crow['existing_data']}: {crow['existing_kits']:,.0f}. "
                "Public figures are cumulative first-responder kits, not current stock.")

    st.markdown("**How the kit number is built**")
    steps = pd.DataFrame({
        "step": ["Projected deaths (all drugs)", "of which fentanyl (est.)", "of which any opioid (est.)",
                 "Estimated overdose events", "Kits needed", "Existing kits", "Unmet need", "Budget allocation"],
        "value": [r["projected_deaths"], r["projected_fentanyl_deaths"], r["projected_opioid_deaths"],
                  r["est_events"], r["kits_needed"], r["existing_kits"], r["unmet"], r["allocated"]]})
    st.dataframe(steps.round(1), width="stretch", hide_index=True)

    hist = df[df["fips"] == crow["fips"]].sort_values("monthendingdate")
    st.markdown(f"**{cty} County: 12-month-ending overdose deaths (all drugs)**")
    st.line_chart(hist.set_index("monthendingdate")["deaths"])
    if len(mm):
        st.markdown(f"**Municipalities in {cty} County**")
        st.dataframe(mm[["place", "population", "projected_deaths", "kits_needed", "allocated"]].round(1),
                     width="stretch", hide_index=True)

with tab_bt:
    st.write("Each row projects county deaths 12 months ahead from that date, then compares with CDC's later "
             "count (counties with >= 20 deaths). MAPE = mean absolute percent error; naive = repeat last value.")
    bt = get_backtest()
    if bt is None:
        st.info("Run `python backtest.py` to generate the backtest (takes a few minutes).")
    else:
        mape = [c for c in bt.columns if c.endswith("_mape")]
        st.dataframe(bt[mape].mean().rename("mean MAPE").to_frame().T.style.format("{:.1%}"), width="stretch")
        st.metric("90% interval coverage (Bayesian)", f"{bt['bayes_coverage90'].mean():.0%}")
        st.line_chart(bt.set_index("as_of")[mape])
        st.dataframe(bt, width="stretch", hide_index=True)
        fair = Path(__file__).parent / "data" / "fairness.csv"
        if fair.exists():
            st.markdown("**Error by county group (Bayesian + ETS)** - bias is mean signed percent error")
            st.dataframe(pd.read_csv(fair).round(3), width="stretch", hide_index=True)

with tab_opt:
    st.write("Maximizes expected deaths averted for the budget using diminishing returns per county "
             "(see `optimize.py`), compared with allocating in proportion to need.")
    o1, o2, o3 = st.columns(3)
    eff = o1.slider("Reversal effectiveness [estimate] (deaths averted per covered event)", 0.1, 1.0,
                    mid("effectiveness"), help=PARAMS["effectiveness"].status)
    cap = o2.slider("Max kits per county (x its need)", 1.0, 4.0, 2.0)
    eq = o3.slider("Equity floor (share of budget by vulnerability)", 0.0, 0.5, 0.2)
    opt = optimize(table.assign(existing_kits=0), budget, eff, cap, eq)
    m1, m2, m3 = st.columns(3)
    m1.metric("Deaths averted (optimized)", f"{opt['opt_averted'].sum():,.0f}")
    m2.metric("Deaths averted (proportional)", f"{opt['prop_averted'].sum():,.0f}")
    m3.metric("Gain", f"{opt['opt_averted'].sum() - opt['prop_averted'].sum():+,.0f}")
    ocols = ["countyname", "st_abbrev", "kits_needed", "vulnerability", "opt_kits", "prop_kits", "opt_averted"]
    st.dataframe(opt.sort_values("opt_kits", ascending=False)[ocols].round(2), width="stretch", hide_index=True)
    st.download_button("Download optimized plan", opt[ocols].to_csv(index=False), "optimized_plan.csv")

with tab_site:
    st.write("Finds places far from a pharmacy (OpenStreetMap) that carry high need and suggests new "
             "distribution sites by greedy max-coverage. Needs internet (Overpass API).")
    k1, k2, k3 = st.columns(3)
    s_state = k1.selectbox("State ", sorted(alloc["st_abbrev"].unique()), key="s_state")
    s_cs = alloc[alloc["st_abbrev"] == s_state].sort_values("countyname")
    s_cty = k2.selectbox("County ", s_cs["countyname"], key="s_cty")
    thr = k3.slider("Coverage radius (km)", 2.0, 25.0, 8.0)
    if st.button("Analyze coverage"):
        row = s_cs[s_cs["countyname"] == s_cty].iloc[0]
        pl = attach_coords(muni[muni["fips"] == row["fips"]]).dropna(subset=["lat", "lon"])
        if pl.empty:
            st.warning("No place coordinates for this county.")
        else:
            clat, clon = pl["lat"].mean(), pl["lon"].mean()
            radius = float(haversine_km(clat, clon, pl["lat"], pl["lon"]).max()) + thr + 5
            try:
                ph = fetch_pharmacies(clat, clon, radius)
            except Exception as e:
                st.error(f"Could not reach Overpass: {e}")
            else:
                gaps = coverage_gaps(pl, ph, thr)
                st.metric("Pharmacies found", len(ph))
                st.metric("Places beyond radius", f"{int(gaps['gap'].sum())} of {len(gaps)}")
                st.dataframe(gaps[["place", "population", "kits_needed", "nearest_pharmacy_km", "gap"]].round(1),
                             width="stretch", hide_index=True)
                sites = suggest_sites(pl, ph, 3, thr)
                st.markdown("**Suggested new distribution sites**")
                st.dataframe(sites.round(2), width="stretch", hide_index=True)
                mp = pd.concat([ph.assign(kind="pharmacy")[["lat", "lon", "kind"]],
                                sites.assign(kind="suggested")[["lat", "lon", "kind"]]])
                st.map(mp)

with tab_unc:
    st.write("Monte Carlo over the planning assumptions (triangular ranges) and model predictive intervals.")
    mc = monte_carlo(table, {"opioid": "opioid_share", "fentanyl": "fentanyl_share", "all": "opioid_share"}[basis])
    u1, u2, u3 = st.columns(3)
    u1.metric("Kits needed, 5th pct", f"{mc['p5']:,.0f}")
    u2.metric("Median", f"{mc['p50']:,.0f}")
    u3.metric("95th pct", f"{mc['p95']:,.0f}")
    st.plotly_chart(px.histogram(x=mc["draws"], nbins=60, labels={"x": "Total kits needed"}), width="stretch")
    st.markdown("**Sensitivity (tornado): total kits when each assumption moves across its range**")
    tor = tornado(table, a, {"opioid": "opioid_share", "fentanyl": "fentanyl_share", "all": "opioid_share"}[basis])
    fig = px.bar(tor.melt(id_vars=["assumption", "baseline"], value_vars=["kits_at_low", "kits_at_high"]),
                 y="assumption", x="value", color="variable", barmode="group", orientation="h")
    st.plotly_chart(fig, width="stretch")
    st.caption("Ranges: " + "; ".join(f"{k} {lo}-{hi}" for k, (lo, _, hi) in RANGES.items())
               + ". All are labeled estimates (analyst approximations, unsourced); see parameters.py.")

with tab_mix:
    import drugmix
    if not (Path(__file__).parent / "data" / "drug_trends.csv").exists():
        st.info("Run `python fetch_data.py` to download drug trends.")
    else:
        area = st.selectbox("Area (US or HHS region; CDC publishes no state series)", drugmix.areas())
        ds = drugmix.drug_series(area)
        st.markdown("**12-month-ending overdose deaths by drug involved** (deaths can involve several drugs)")
        st.line_chart(ds)
        xr = drugmix.xylazine_share_of_fentanyl(area).dropna()
        if len(xr):
            st.metric("Xylazine-involved deaths per fentanyl-involved death (latest)", f"{xr.iloc[-1]:.1%}")
        st.warning("Xylazine is not an opioid: naloxone does not reverse it. Naloxone still reverses the opioid "
                   "(fentanyl) part, so kits remain useful, but responders should also provide rescue breathing "
                   "and call EMS. County-level drug mix is not public; upload one in the sidebar if you have it.")

with tab_chan:
    import channels
    st.write("Splits the kits across distribution channels and plans resupply. Channel shares and relative "
             "effectiveness are ESTIMATES (analyst guesses, unsourced), editable below.")
    total = float(table["kits_needed"].sum())
    scope = st.radio("Scope", ["Current selection", "One county"], horizontal=True)
    if scope == "One county":
        cs_ = alloc.sort_values(["st_abbrev", "countyname"])
        lab = cs_["countyname"] + ", " + cs_["st_abbrev"]
        total = float(cs_.loc[lab[lab == st.selectbox("County", lab)].index[0], "kits_needed"])
    st.metric("Kits to distribute", f"{total:,.0f}")
    ch_cols = st.columns(len(channels.CHANNELS))
    shr = {n: c.number_input(n, 0.0, 1.0, v[0], 0.05) for (n, v), c in zip(channels.CHANNELS.items(), ch_cols)}
    cp = channels.channel_plan(total, mid("effectiveness"), total, shr)
    st.dataframe(cp.round(2), width="stretch", hide_index=True)
    st.markdown("**Resupply schedule**")
    r1, r2, r3, r4 = st.columns(4)
    shelf = r1.select_slider("Shelf life (months) [estimate]", channels.SHELF_LIFE_MONTHS, value=36)
    cad = r2.slider("Order every (months)", 1, 12, 3)
    hz = r3.slider("Horizon (months)", 6, 48, 24)
    have = r4.number_input("Kits already on hand", 0, 10_000_000, 0)
    rs = channels.resupply_schedule(total, have, shelf, cad, hz)
    st.line_chart(rs.set_index("month")[["order_kits", "on_hand_end", "expired"]])
    st.dataframe(rs.round(0), width="stretch", hide_index=True)

with tab_pol:
    import did
    st.write("Exploratory difference-in-differences on state deaths. Upload adoption dates "
             "(`state,adopted` with YYYY-MM-DD); none are bundled. Not causal proof: check pre-trends.")
    pu = st.file_uploader("Policy adoption CSV", type="csv", key="pol")
    if pu is not None:
        ad = pd.read_csv(pu)
        sdf = (df.groupby(["st_abbrev", "monthendingdate"])["deaths"].sum().reset_index()
               .rename(columns={"monthendingdate": "date"}))
        try:
            res = did.did(sdf, ad)
            st.metric("Estimated effect on deaths", f"{res['effect_pct']:+.1f}%",
                      f"95% CI {res['ci_low_pct']:+.1f}% to {res['ci_high_pct']:+.1f}%", delta_color="off")
            ev = did.event_study(sdf, ad)
            st.plotly_chart(px.line(ev, x="months_from_adoption", y=["effect_pct", "ci_low_pct", "ci_high_pct"]),
                            width="stretch")
        except Exception as e:
            st.error(f"Could not estimate: {e}")

with tab_scn:
    st.write("Save the current settings and results, then compare runs side by side.")
    if "scenarios" not in st.session_state:
        st.session_state["scenarios"] = []
    nm = st.text_input("Scenario name", f"Scenario {len(st.session_state['scenarios']) + 1}")
    if st.button("Save current scenario"):
        st.session_state["scenarios"].append({
            "name": nm, "basis": basis, "model": method, "spatial": use_spatial,
            "events/death": a.nonfatal_per_death, "witnessed": a.witnessed_share, "kits/event": a.kits_per_event,
            "coverage": a.coverage_target, "budget": budget,
            "deaths": table["projected_deaths"].sum(), "kits needed": table["kits_needed"].sum(),
            "unmet": alloc["unmet"].sum()})
    if st.session_state["scenarios"]:
        sc = pd.DataFrame(st.session_state["scenarios"])
        st.dataframe(sc.round(2), width="stretch", hide_index=True)
        st.bar_chart(sc.set_index("name")[["kits needed", "unmet"]])
        if st.button("Clear scenarios"):
            st.session_state["scenarios"] = []
            st.rerun()
    st.markdown("**Export a county brief (PDF)**")
    ex1, ex2 = st.columns(2)
    e_st = ex1.selectbox("State", sorted(alloc["st_abbrev"].unique()), key="x_st")
    e_cs = alloc[alloc["st_abbrev"] == e_st].sort_values("countyname")
    e_cty = ex2.selectbox("County", e_cs["countyname"], key="x_cty")
    e_row = e_cs[e_cs["countyname"] == e_cty].iloc[0]
    from report import county_brief_pdf
    e_m = muni[muni["fips"] == e_row["fips"]].sort_values("kits_needed", ascending=False)
    st.download_button("Download PDF brief", county_brief_pdf(e_row, e_m, a, basis),
                       f"{e_cty}_{e_st}_brief.pdf", "application/pdf")

with tab_demo:
    import demographics
    st.subheader("Deaths by community characteristics (current)")
    st.caption("CDC provisional deaths for the latest 12 months, grouping all counties into quartiles by an SVI/ACS measure. "
               "These describe counties, not individuals (ecological). Counties with CDC-suppressed counts (under 10) are counted "
               "as 0 deaths, so rates are understated, most in low-population groups; the suppressed column shows how many.")
    cg = demographics.all_county_groups().round(2)
    dim_pick = st.selectbox("Characteristic", cg["dimension"].unique())
    st.dataframe(cg[cg["dimension"] == dim_pick], width="stretch", hide_index=True)
    with st.expander("All characteristics"):
        st.dataframe(cg, width="stretch", hide_index=True)
    st.download_button("Download county-group table", cg.to_csv(index=False), "deaths_by_county_group.csv", "text/csv")
    st.subheader("Deaths by race/ethnicity, sex and age (national)")
    st.caption("CDC NCHS publishes these splits only nationally, and the latest year in that dataset is 2016, before the "
               "fentanyl surge. Use for patterns, not current levels. County-level race data is not public for overdose deaths.")
    if demographics.OUT.exists():
        by = st.radio("Break down by", ["race_ethnicity", "sex", "age_group"], horizontal=True)
        st.dataframe(demographics.state_demographics(by=by).round(2), width="stretch", hide_index=True)
    else:
        st.info("Run `python demographics.py` to fetch the national table.")

with tab_open:
    import crossref
    import opendata
    st.subheader("Open data sources")
    st.caption("Fetched automatically where an anonymous API exists; the rest need a data request "
               "(drafts in DATA_REQUESTS.md) or your own file.")
    st.dataframe(opendata.registry()[["name", "publisher", "kind", "level", "states", "access", "status", "rows", "url"]],
                 width="stretch", hide_index=True)
    st.subheader("Cross-reference with CDC overdose deaths")
    st.caption("County-level (ecological) associations between CDC deaths and each indicator, per state and year. "
               "Correlation is not causation, and CDC suppresses counts under 10, which drops small counties.")
    up = st.file_uploader("Optional: your own metric file (CSV with fips, year, and numeric columns such as "
                          "jail_bookings, commitments_involuntary, commitments_voluntary, ems_calls)", type="csv", key="xref_up")
    extra = pd.read_csv(up, dtype={"fips": str}) if up else None
    extra_cols = [c for c in extra.columns if c not in ("fips", "year")] if extra is not None else []
    pn = crossref.panel(extra)
    cr = crossref.correlations(pn, extra_cols=extra_cols)
    if cr.empty:
        st.info("No open indicators fetched yet. Run `python opendata.py`.")
    else:
        cr["state"] = cr["state_fips"]
        st.dataframe(cr.drop(columns="state_fips").round(3), width="stretch", hide_index=True)
        fig = px.line(cr, x="year", y="spearman_rho", color="indicator", markers=True,
                      title="Spearman correlation with CDC overdose death rate (per-capita)")
        st.plotly_chart(fig, width="stretch")
    epd = crossref.events_per_death_lower_bound(pn)
    if len(epd):
        st.subheader("Empirical floor for events per death (PA only)")
        st.dataframe(epd.round(2), width="stretch", hide_index=True)
        st.caption("EMS naloxone administrations on overdose dispatches per CDC death. EMS is one channel among many, "
                   "so this is a lower bound on reversals per death, not an estimate of events per death.")
    with st.expander("Data coverage by indicator"):
        st.dataframe(crossref.coverage(pn), width="stretch", hide_index=True)
    st.download_button("Download county-year panel (CSV)", pn.to_csv(index=False), "county_year_panel.csv", "text/csv")

with tab_notes:
    st.markdown(Path(__file__).with_name("ASSUMPTIONS.md").read_text())
