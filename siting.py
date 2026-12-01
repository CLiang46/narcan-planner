"""Distribution-site siting: find places far from a pharmacy that carry high naloxone need.

Pharmacies come from OpenStreetMap via the Overpass API (queried per county on demand); place centroids come
from the Census Gazetteer. Gaps are measured as straight-line distance to the nearest pharmacy.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
OVERPASS = "https://overpass-api.de/api/interpreter"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def load_coords() -> pd.DataFrame:
    return pd.read_csv(DATA / "place_coords.csv", dtype={"geoid": str})


def attach_coords(muni: pd.DataFrame) -> pd.DataFrame:
    """Add lat/lon (place_id is state+county+'-'+place code; gazetteer GEOID is state+place)."""
    m = muni.copy()
    m["geoid"] = m["place_id"].str[:2] + m["place_id"].str.split("-").str[1].fillna("")
    return m.merge(load_coords(), on="geoid", how="left")


def fetch_pharmacies(lat: float, lon: float, radius_km: float = 40, timeout: int = 60) -> pd.DataFrame:
    q = f'[out:json][timeout:{timeout}];node["amenity"="pharmacy"](around:{int(radius_km * 1000)},{lat},{lon});out;'
    r = requests.post(OVERPASS, data={"data": q}, timeout=timeout + 10,
                      headers={"User-Agent": "narcan-planner/1.0"})
    r.raise_for_status()
    els = r.json().get("elements", [])
    return pd.DataFrame([{"name": e.get("tags", {}).get("name", "Pharmacy"), "lat": e["lat"], "lon": e["lon"]}
                         for e in els], columns=["name", "lat", "lon"])


def _nearest_km(p: pd.DataFrame, pharmacies: pd.DataFrame) -> np.ndarray:
    if pharmacies.empty:
        return np.full(len(p), np.inf)
    d = haversine_km(p["lat"].to_numpy()[:, None], p["lon"].to_numpy()[:, None],
                     pharmacies["lat"].to_numpy()[None, :], pharmacies["lon"].to_numpy()[None, :])
    return d.min(axis=1)


def coverage_gaps(places: pd.DataFrame, pharmacies: pd.DataFrame, threshold_km: float = 8.0) -> pd.DataFrame:
    """places needs lat, lon, kits_needed. Adds nearest_pharmacy_km, a gap flag and a priority score."""
    p = places.dropna(subset=["lat", "lon"]).copy()
    p["nearest_pharmacy_km"] = _nearest_km(p, pharmacies)
    p["gap"] = p["nearest_pharmacy_km"] > threshold_km
    p["priority"] = p["kits_needed"] * np.minimum(p["nearest_pharmacy_km"], 4 * threshold_km) / threshold_km
    return p.sort_values("priority", ascending=False)


def suggest_sites(places: pd.DataFrame, pharmacies: pd.DataFrame, k: int = 3, threshold_km: float = 8.0) -> pd.DataFrame:
    """Greedy max-coverage: repeatedly pick the place covering the most uncovered need within threshold."""
    p = places.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    covered = _nearest_km(p, pharmacies) <= threshold_km
    dist = haversine_km(p["lat"].to_numpy()[:, None], p["lon"].to_numpy()[:, None],
                        p["lat"].to_numpy()[None, :], p["lon"].to_numpy()[None, :])
    need = p["kits_needed"].to_numpy(float)
    picks = []
    for _ in range(k):
        gain = ((dist <= threshold_km) & ~covered[None, :]).astype(float) @ need
        if gain.size == 0 or gain.max() <= 0:
            break
        j = int(gain.argmax())
        picks.append({"place": p.loc[j, "place"], "lat": p.loc[j, "lat"], "lon": p.loc[j, "lon"],
                      "newly_covered_kits_of_need": gain[j]})
        covered |= dist[j] <= threshold_km
    return pd.DataFrame(picks)
