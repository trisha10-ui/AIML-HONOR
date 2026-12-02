"""Unit IV additions: multi-season field-zone rasters + probe logs stored as
structured arrays in HDF5, an @njit daily water-balance simulation, and
yield-response-surface + moisture-map plots (Matplotlib/Seaborn)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*a, **k):                       # no-op fallback so the file still runs
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

try:
    import h5py
except ImportError:
    h5py = None

from part_c_idw_et import idw_grid
import synth_data as sd

H = W = 32
SEASONS = [2022, 2023, 2024]
RASTER_DT = np.dtype([("season", "i2"), ("zone", "S4"),
                      ("ndvi", "f4", (H, W)), ("moisture", "f4", (H, W))])
PROBE_DT = np.dtype([("day", "i4"), ("zone", "S4"),
                     ("moisture", "f4"), ("temp_c", "f4")])
OUT = "outputs"


def build_season_data(zones, season, rng):
    """One structured raster record per zone (IDW from 6 local probes) + daily probe logs."""
    rain_factor = {2022: 1.0, 2023: 0.8, 2024: 1.15}[season]
    rasters = np.zeros(len(zones), dtype=RASTER_DT)
    logs = []
    for i, z in enumerate(zones["zone_id"]):
        px, py = rng.uniform(0, 100, 6), rng.uniform(0, 100, 6)
        pv = np.clip(rng.normal(0.25 * rain_factor, 0.05, 6), 0.05, 0.45)
        _, _, grid = idw_grid(px, py, pv, nx=W, ny=H)
        rasters[i] = (season, z.encode(), np.clip(0.2 + 2.0 * (grid - 0.1), 0, 0.95), grid)
        days = 120
        log = np.zeros(days, dtype=PROBE_DT)
        log["day"], log["zone"] = np.arange(days), z.encode()
        log["moisture"] = np.clip(pv.mean() + 0.05 * np.sin(np.arange(days) / 8)
                                  + rng.normal(0, 0.01, days), 0.05, 0.45)
        log["temp_c"] = 24 + 5 * np.sin(np.arange(days) / 20) + rng.normal(0, 1, days)
        logs.append(log)
    return rasters, np.concatenate(logs)


def save_hdf5(path, data):
    if h5py is None:
        np.savez_compressed(path.replace(".h5", ".npz"),
                            **{f"{k}_{n}": v for k, (r, l) in data.items()
                               for n, v in (("rasters", r), ("probe_logs", l))})
        print("h5py missing -> saved .npz instead (pip install h5py)")
        return
    with h5py.File(path, "w") as f:
        for season, (rasters, logs) in data.items():
            g = f.create_group(f"season_{season}")
            g.create_dataset("rasters", data=rasters, compression="gzip", compression_opts=4)
            g.create_dataset("probe_logs", data=logs, compression="gzip", compression_opts=4)
            g.attrs["season"] = season
    with h5py.File(path, "r") as f:           # read-back check
        r = f["season_2023/rasters"][:]
        print("HDF5 read-back:", r.dtype.names, r.shape, "| groups:", list(f.keys()))


@njit(cache=False)
def water_balance(rain, et0, irrig, kc, capacity_mm, start_mm):
    """Daily soil-water bucket. Returns (storage_series, stress_days)."""
    n = rain.shape[0]
    store = np.empty(n)
    s = start_mm
    stress = 0
    for d in range(n):
        s = s + rain[d] + irrig[d] - et0[d] * kc[d]
        if s > capacity_mm:
            s = capacity_mm                    # drainage / runoff
        if s < 0.35 * capacity_mm:             # below readily available water
            stress += 1
        if s < 0.0:
            s = 0.0
        store[d] = s
    return store, stress


def plot_moisture_maps(data, zones_to_show=3):
    fig, axes = plt.subplots(len(SEASONS), zones_to_show, figsize=(10, 9), constrained_layout=True)
    for r, season in enumerate(SEASONS):
        rasters = data[season][0]
        for c in range(zones_to_show):
            ax = axes[r, c]
            im = ax.imshow(rasters["moisture"][c], cmap="YlGnBu", vmin=0.05, vmax=0.45, origin="lower")
            ax.set_title(f"{season} - {rasters['zone'][c].decode()}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label="soil moisture (m3/m3)")
    fig.suptitle("Soil-moisture maps by season and zone")
    fig.savefig(f"{OUT}/moisture_maps.png", dpi=130); plt.close(fig)


def plot_yield_surface(trials):
    from sklearn.ensemble import HistGradientBoostingRegressor
    import pandas as pd
    X = pd.get_dummies(trials[["nitrogen", "water_mm", "soil_type"]], columns=["soil_type"])
    model = HistGradientBoostingRegressor(random_state=47).fit(X, trials["yield_t_ha"])
    nn, ww = np.meshgrid(np.linspace(0, 200, 40), np.linspace(100, 600, 40))
    grid = pd.DataFrame({"nitrogen": nn.ravel(), "water_mm": ww.ravel()})
    for col in X.columns[2:]:
        grid[col] = (col == "soil_type_loam")           # surface drawn for loam soil
    zz = model.predict(grid[X.columns]).reshape(nn.shape)

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(nn, ww, zz, cmap="viridis", edgecolor="none", alpha=0.9)
    ax.set_xlabel("Nitrogen (kg/ha)"); ax.set_ylabel("Water (mm)"); ax.set_zlabel("Yield (t/ha)")
    ax.set_title("Yield-response surface (loam)")
    ax2 = fig.add_subplot(1, 2, 2)
    sns.heatmap(np.flipud(zz), ax=ax2, cmap="viridis", cbar_kws={"label": "Yield (t/ha)"},
                xticklabels=False, yticklabels=False)
    ax2.set_title("Same surface as heatmap"); ax2.set_xlabel("Nitrogen ->"); ax2.set_ylabel("Water ->")
    fig.tight_layout(); fig.savefig(f"{OUT}/yield_response_surface.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(47)
    zones = sd.make_zones()
    data = {s: build_season_data(zones, s, rng) for s in SEASONS}
    for s, (r, l) in data.items():
        print(f"season {s}: raster records {r.shape} {r.nbytes/1e3:.0f} kB, probe-log rows {l.shape[0]}")
    save_hdf5(f"{OUT}/farm_rasters.h5", data)

    # @njit water balance for one zone / season
    wx = sd.make_weather(days=120)
    rain = wx["rain_mm"].to_numpy(float)
    et0 = (0.0135 * (wx["t_mean"] + 17.8) * np.sqrt(wx["rn"].clip(1))).to_numpy(float)
    irrig = np.zeros(120); irrig[::10] = 25.0
    kc = np.full(120, 1.0)
    store, stress = water_balance(rain, et0, irrig, kc, 120.0, 80.0)
    print(f"water balance (numba={HAS_NUMBA}): mean storage {store.mean():.1f} mm, stress days {stress}")

    plot_moisture_maps(data)
    plot_yield_surface(sd.make_field_trials())
    print("Saved outputs/moisture_maps.png and outputs/yield_response_surface.png")
