"""Synthetic field data used by the new parts (A, B, C, D, E additions).

The Kaggle crop_yield.csv has no NDVI, soil probes, irrigation logs or soil type,
so these generators create clearly-labelled *simulated* data for those inputs.
"""
import numpy as np
import pandas as pd

REGIONS = ["North", "South", "East", "West"]
SOILS = ["loam", "clay", "sandy", "silt"]


def make_zones(n_zones=8, seed=47):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "zone_id": [f"Z{i:02d}" for i in range(n_zones)],
        "region": rng.choice(REGIONS, n_zones),
        "soil_type": rng.choice(SOILS, n_zones),
        "x": rng.uniform(0, 100, n_zones).round(2),
        "y": rng.uniform(0, 100, n_zones).round(2),
        "area_ha": rng.uniform(2, 12, n_zones).round(2),
    })


def make_ndvi(zones, start="2024-04-01", days=180, every=5, seed=47):
    """Satellite NDVI passes every ~5 days, with hour-level jitter."""
    rng = np.random.default_rng(seed)
    n = days // every
    base = pd.date_range(start, periods=n, freq=f"{every}D")
    rows = []
    for z in zones["zone_id"]:
        t = np.arange(n) / n
        ndvi = 0.2 + 0.65 * np.sin(np.pi * t) ** 1.5 + rng.normal(0, 0.03, n)
        jitter = pd.to_timedelta(rng.integers(0, 12, n), unit="h")
        rows.append(pd.DataFrame({"ts": base + jitter, "zone_id": z,
                                  "ndvi": np.clip(ndvi, 0, 0.95)}))
    return pd.concat(rows).sort_values("ts").reset_index(drop=True)


def make_irrigation_logs(zones, start="2024-04-01", days=180, seed=47):
    rng = np.random.default_rng(seed + 1)
    t0 = pd.Timestamp(start)
    rows = []
    for z in zones["zone_id"]:
        k = rng.integers(15, 25)
        offs = np.sort(rng.uniform(0, days, k))
        rows.append(pd.DataFrame({
            "ts": t0 + pd.to_timedelta(offs, unit="D"),
            "zone_id": z,
            "volume_mm": rng.uniform(10, 40, k).round(1)}))
    return pd.concat(rows).sort_values("ts").reset_index(drop=True)


def make_weather(start="2024-04-01", days=180, seed=47):
    rng = np.random.default_rng(seed + 2)
    d = pd.date_range(start, periods=days, freq="D")
    doy = np.arange(days)
    return pd.DataFrame({
        "ts": d,
        "t_mean": 24 + 6 * np.sin(2 * np.pi * doy / 365 * 2) + rng.normal(0, 1.5, days),
        "rh": np.clip(60 + rng.normal(0, 12, days), 20, 95),
        "u2": np.clip(rng.normal(2.0, 0.7, days), 0.3, 6),
        "rn": np.clip(rng.normal(14, 3, days), 3, 25),     # MJ m-2 day-1
        "rain_mm": np.where(rng.random(days) < 0.2, rng.exponential(8, days), 0.0),
        "p_kpa": 101.3,
    })


def make_probe_logs(zones, start="2024-04-01", days=180, seed=47):
    rng = np.random.default_rng(seed + 3)
    d = pd.date_range(start, periods=days, freq="D") + pd.Timedelta(hours=6)
    rows = []
    for z in zones["zone_id"]:
        m = 0.25 + 0.08 * np.sin(np.arange(days) / 9) + rng.normal(0, 0.015, days)
        rows.append(pd.DataFrame({"ts": d, "zone_id": z,
                                  "moisture": np.clip(m, 0.05, 0.45)}))
    return pd.concat(rows).sort_values("ts").reset_index(drop=True)


def make_field_trials(n=600, seed=47):
    """Nitrogen (kg/ha), water (mm), soil type -> yield (t/ha), with interaction."""
    rng = np.random.default_rng(seed)
    nit = rng.uniform(0, 200, n)
    wat = rng.uniform(100, 600, n)
    soil = rng.choice(SOILS, n)
    offs = {"loam": 0.8, "clay": 0.3, "sandy": -0.7, "silt": 0.5}
    n_s, w_s = nit / 200, wat / 600
    y = (2.0 + 4.5 * (1 - np.exp(-3 * n_s)) * (1 - np.exp(-3 * w_s))
         - 3.0 * (w_s - 0.65).clip(0) ** 2 * 10          # waterlogging penalty
         + np.array([offs[s] for s in soil]) + rng.normal(0, 0.3, n))
    return pd.DataFrame({"nitrogen": nit, "water_mm": wat,
                         "soil_type": soil, "yield_t_ha": y})
