"""CSV and one-page PDF brief exports for a county (and its municipalities)."""
import pandas as pd
from fpdf import FPDF

from parameters import PARAMS


def _ascii(s: str) -> str:
    return str(s).encode("latin-1", "replace").decode("latin-1")


def county_brief_pdf(county: pd.Series, munis: pd.DataFrame, assumptions, basis: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _ascii(f"Naloxone planning brief: {county['countyname']}, {county['st_abbrev']}"), ln=1)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, "Planning estimate from CDC provisional overdose deaths, Census population and CDC "
                         "Social Vulnerability data. Not clinical guidance.")
    pdf.ln(2)
    rows = [("Population", f"{county['population']:,.0f}"),
            ("Projected overdose deaths (12 mo)",
             f"{county['projected_deaths']:,.0f} (90% interval {county['projected_low']:,.0f}-"
             f"{county['projected_high']:,.0f})"),
            (f"Deaths used for need ({basis})", f"{county.get('projected_opioid_deaths', float('nan')):,.0f} opioid-involved"),
            ("Kits needed", f"{county['kits_needed']:,.0f} (range {county['kits_low']:,.0f}-{county['kits_high']:,.0f})"),
            ("Kits per 1,000 residents", f"{county['kits_per_1k_pop']:,.1f}")]
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Key figures", ln=1)
    pdf.set_font("Helvetica", "", 10)
    for k, v in rows:
        pdf.cell(70, 6, _ascii(k))
        pdf.cell(0, 6, _ascii(v), ln=1)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Largest municipalities by kit need", ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(90, 6, "Place")
    pdf.cell(35, 6, "Population")
    pdf.cell(0, 6, "Kits needed", ln=1)
    for _, r in munis.head(10).iterrows():
        pdf.cell(90, 5, _ascii(r["place"])[:48])
        pdf.cell(35, 5, f"{r['population']:,.0f}")
        pdf.cell(0, 5, f"{r['kits_needed']:,.0f}", ln=1)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Planning assumptions (all ESTIMATES unless marked policy)", ln=1)
    pdf.set_font("Helvetica", "", 9)
    vals = {"nonfatal_per_death": assumptions.nonfatal_per_death, "witnessed_share": assumptions.witnessed_share,
            "kits_per_event": assumptions.kits_per_event, "coverage_target": assumptions.coverage_target}
    for k, v in vals.items():
        p = PARAMS[k]
        tag = "policy choice" if "POLICY" in p.status else "estimate, unsourced"
        pdf.cell(0, 5, _ascii(f"{p.meaning}: {v} ({tag}; plausible {p.low}-{p.high})"), ln=1)
    pdf.ln(2)
    pdf.multi_cell(0, 4.5, "Municipal figures split the county estimate by population share; no public municipal "
                           "overdose data exists, so places inherit the county rate.")
    return bytes(pdf.output())


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
