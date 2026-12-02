"""Part D (Unit IV): structured arrays, @njit kernel, np.memmap, HDF5, plots."""
import matplotlib
matplotlib.use("Agg")                      # save figures to files (no pop-up window)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from farm_model import BASE
from numba_compat import HAS_NUMBA, njit
from part_c_numpy import load_data

try:
    import h5py
except ImportError:
    h5py = None

OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# Structured dtype: one record per crop-season-state-year row
DTYPE = np.dtype([("year", "i4"), ("rain_mm", "f4"), ("fert_kg_ha", "f4"),
                  ("pest_kg_ha", "f4"), ("yield_t_ha", "f4")])

# Assumed (illustrative) monthly crop water use in mm, Jan..Dec
MONTHLY_ET_MM = np.array([60, 70, 100, 140, 170, 150, 100, 90, 100, 110, 80, 60], dtype=np.float64)


def to_structured(df):
    arr = np.zeros(len(df), dtype=DTYPE)
    for name in DTYPE.names:
        arr[name] = df[name].to_numpy()
    return arr


def save_memmap(arr, path):
    """Write the records to disk and read them back lazily (out-of-core)."""
    mm = np.memmap(path, dtype=DTYPE, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    return np.memmap(path, dtype=DTYPE, mode="r", shape=arr.shape)


def save_hdf5(arr, df, path):
    """Compressed HDF5: one dataset for all records + one group per region."""
    with h5py.File(path, "w") as h:
        h.create_dataset("records", data=arr, compression="gzip", chunks=True)
        h["records"].attrs["source"] = "crop_yield.csv"
        for region, g in df.groupby("region"):
            h.create_dataset(f"region/{region}/yield_t_ha",
                             data=g["yield_t_ha"].to_numpy(), compression="gzip")
    with h5py.File(path, "r") as h:
        return list(h["region"].keys()), h["records"][:3]


@njit
def irrigation_needed(rains, monthly_et, capacity_mm):
    """Soil-moisture bucket model (numba @njit): irrigation (mm/year) needed
    for each rainfall value so the soil never runs dry."""
    out = np.empty(len(rains))
    for i in range(len(rains)):
        soil = capacity_mm / 2.0
        irrigation = 0.0
        monthly_rain = rains[i] / 12.0
        for m in range(12):
            soil += monthly_rain - monthly_et[m]
            if soil < 0.0:
                irrigation += -soil
                soil = 0.0
            elif soil > capacity_mm:
                soil = capacity_mm
        out[i] = irrigation
    return out


def make_report(df, irrigation_by_state, path):
    """Two-panel diagnostic figure with Seaborn / Matplotlib."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="region", y="yield_t_ha", ax=axes[0])
    axes[0].set_yscale("log")
    axes[0].set_title("Crop yield by region (log scale)")
    axes[0].set_ylabel("Yield (t/ha)")

    top = irrigation_by_state.sort_values(ascending=False).head(10)
    sns.barplot(x=top.values, y=top.index, ax=axes[1])
    axes[1].set_title("Top 10 states by estimated irrigation need")
    axes[1].set_xlabel("Irrigation needed (mm/year, assumed model)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    print("Numba active:", HAS_NUMBA)
    df = load_data()
    arr = to_structured(df)
    print("Structured array:", arr.shape, arr.dtype.names)

    mm = save_memmap(arr, OUT / "records.dat")
    print("Memmap read back equal:", bool(np.array_equal(mm[:100], arr[:100])))

    if h5py is not None:
        regions, sample = save_hdf5(arr, df, OUT / "farm_data.h5")
        print("HDF5 regions:", regions)
    else:
        print("h5py not installed: skipping HDF5 (pip install h5py)")

    rain_by_state = df.groupby("state")["rain_mm"].mean()
    need = pd.Series(irrigation_needed(rain_by_state.to_numpy(), MONTHLY_ET_MM, 100.0),
                     index=rain_by_state.index)
    print("\nEstimated irrigation need (mm/year), top 3:")
    print(need.sort_values(ascending=False).head(3).round(0))

    make_report(df, need, OUT / "part_d_report.png")
    print("\nSaved plot:", OUT / "part_d_report.png")
