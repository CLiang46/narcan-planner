"""Single registry of planning parameters that are ESTIMATES, not measured or sourced values.

Every value is an analyst approximation (rough order of magnitude from general knowledge of the harm-reduction
literature, not looked up or cited). Each carries a low/mid/high range used by the uncertainty analysis and
a label shown in the app. Replace `mid`/range and set `status` to "sourced" once a citation is verified.
"""
from dataclasses import dataclass

ESTIMATE = "ESTIMATE (analyst approximation, unsourced)"
POLICY = "POLICY CHOICE (not a measurable quantity)"


@dataclass(frozen=True)
class Param:
    low: float
    mid: float
    high: float
    status: str
    meaning: str
    how_to_improve: str


PARAMS = {
    "nonfatal_per_death": Param(4.0, 10.0, 20.0, ESTIMATE, "Overdose events (incl. nonfatal) per overdose death",
                                "Divide state ED opioid-overdose visits (CDC DOSE) by deaths"),
    "witnessed_share": Param(0.3, 0.5, 0.7, ESTIMATE, "Share of events with someone present who could give naloxone",
                             "Published overdose-circumstance studies or local surveys"),
    "kits_per_event": Param(1.0, 2.0, 3.0, ESTIMATE, "Kits (2-pack) used per reversal event",
                            "Naloxone program data or EMS administration counts"),
    "coverage_target": Param(0.6, 0.8, 1.0, POLICY, "Share of witnessed events to have a kit on hand for",
                             "Set by the planning agency"),
    "effectiveness": Param(0.4, 0.6, 0.8, ESTIMATE, "Deaths averted per covered overdose event (optimizer)",
                           "Evaluations of community naloxone distribution"),
    "ed_undercount": Param(1.0, 1.3, 2.0, ESTIMATE, "Multiplier for nonfatal events that never reach an ED",
                           "Survey data on overdoses managed without medical care"),
}

RANGES = {k: (p.low, p.mid, p.high) for k, p in PARAMS.items() if k in
          ("nonfatal_per_death", "witnessed_share", "kits_per_event", "coverage_target")}


def mid(name: str) -> float:
    return PARAMS[name].mid
