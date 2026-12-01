"""Distribution-channel split and resupply scheduling. All channel numbers are labeled ESTIMATES."""
import numpy as np
import pandas as pd

from parameters import ESTIMATE

# channel -> (default share of kits, effectiveness multiplier vs. the baseline effectiveness)
CHANNELS = {
    "Pharmacies / standing orders": (0.35, 0.8),
    "EMS and first responders": (0.15, 1.2),
    "Harm-reduction & treatment orgs": (0.25, 1.3),
    "Jails / reentry programs": (0.10, 1.4),
    "Shelters / community orgs": (0.10, 1.0),
    "Schools / campuses": (0.05, 0.6),
}
STATUS = ESTIMATE
SHELF_LIFE_MONTHS = (24, 36, 48)  # low, mid, high; ESTIMATE, check the product label


def channel_plan(total_kits: float, base_effectiveness: float, deaths_scale: float,
                 shares: dict[str, float] | None = None) -> pd.DataFrame:
    """Split kits across channels; expected deaths averted use diminishing returns on kits/need."""
    shares = shares or {k: v[0] for k, v in CHANNELS.items()}
    tot = sum(shares.values()) or 1.0
    rows = []
    for name, (_, mult) in CHANNELS.items():
        kits = total_kits * shares.get(name, 0.0) / tot
        eff = min(base_effectiveness * mult, 1.0)
        rows.append({"channel": name, "share": shares.get(name, 0.0) / tot, "kits": kits,
                     "relative_effectiveness": mult,
                     "expected_deaths_averted": deaths_scale * eff * (1 - np.exp(-kits / max(total_kits, 1)))})
    return pd.DataFrame(rows)


def resupply_schedule(annual_need: float, existing_kits: float = 0.0, shelf_life_months: int = 36,
                      cadence_months: int = 3, horizon_months: int = 24, spoilage_buffer: float = 0.05) -> pd.DataFrame:
    """Month-by-month orders so stock covers demand, using the oldest kits first and counting expiries.

    Existing stock is assumed to be half-way through its shelf life. New deliveries arrive every
    `cadence_months`, sized to cover the next period's demand (plus a buffer) net of stock on hand.
    """
    monthly = annual_need / 12
    batches = [[existing_kits, shelf_life_months / 2.0]] if existing_kits > 0 else []  # [qty, months to expiry]
    rows = []
    for m in range(1, horizon_months + 1):
        order = 0.0
        if (m - 1) % cadence_months == 0:
            on_hand = sum(q for q, _ in batches)
            order = max(monthly * cadence_months * (1 + spoilage_buffer) - on_hand, 0.0)
            if order > 0:
                batches.append([order, float(shelf_life_months)])
        need = monthly
        for b in sorted(batches, key=lambda b: b[1]):
            use = min(b[0], need)
            b[0] -= use
            need -= use
        expired = sum(q for q, e in batches if e <= 1)
        batches = [[q, e - 1] for q, e in batches if e > 1 and q > 1e-9]
        rows.append({"month": m, "order_kits": order, "demand": monthly, "unmet": need,
                     "expired": expired, "on_hand_end": sum(q for q, _ in batches)})
    return pd.DataFrame(rows)
