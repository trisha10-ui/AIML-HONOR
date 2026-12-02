"""Part C (Unit III): Advanced NumPy - broadcasting, ufunc methods, strides,
C vs Fortran order, and a Numba ufunc (@vectorize)."""
import time

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import as_strided

from farm_model import BASE, FarmModel
from numba_compat import HAS_NUMBA, vectorize

# Assumed (illustrative) seasonal water need of crops, in mm
WATER_NEED_MM = {"Rice": 1200, "Wheat": 450, "Maize": 500,
                 "Sugarcane": 1500, "Cotton(lint)": 700}


@vectorize(["float64(float64, float64)"])
def water_stress(rain_mm, need_mm):
    """Numba ufunc: 0 = no water stress, 1 = severe stress."""
    s = 1.0 - rain_mm / need_mm
    if s < 0.0:
        return 0.0
    if s > 1.0:
        return 1.0
    return s


def load_data():
    f = FarmModel(BASE / "crop_yield.csv")
    f.load()
    f.clean()
    f.add_region()
    return f.data


def broadcasting_grid(df):
    """Crops x states water-deficit and stress grids using broadcasting."""
    rain_by_state = df.groupby("state")["rain_mm"].mean().sort_index()
    crops = [c for c in WATER_NEED_MM if c in set(df["crop"])]
    need = np.array([WATER_NEED_MM[c] for c in crops], dtype=float)   # shape (5,)
    rain = rain_by_state.to_numpy()                                    # shape (30,)

    deficit = np.maximum(need[:, None] - rain[None, :], 0)             # (5,1)-(1,30) -> (5,30)
    stress = water_stress(rain[None, :], need[:, None])                # ufunc broadcasting
    gap = np.subtract.outer(need, rain)                                # ufunc.outer
    assert np.allclose(np.maximum(gap, 0), deficit)                    # same answer

    return (pd.DataFrame(deficit, index=crops, columns=rain_by_state.index),
            pd.DataFrame(stress, index=crops, columns=rain_by_state.index))


def ufunc_methods(df):
    """reduceat and accumulate on irregular groups (area per state)."""
    d = df.sort_values("state")
    states, starts = np.unique(d["state"].to_numpy(), return_index=True)
    area = np.add.reduceat(d["area_ha"].to_numpy(), starts)            # sum per state
    cumulative = np.add.accumulate(area)                               # running total
    return pd.Series(area, index=states), cumulative


def strides_demo(df):
    """Zero-copy rolling window with as_strided, plus C vs Fortran order."""
    yearly = np.ascontiguousarray(df.groupby("year")["yield_t_ha"].mean().to_numpy())
    step = yearly.strides[0]
    windows = as_strided(yearly, shape=(len(yearly) - 2, 3), strides=(step, step),
                         writeable=False)                              # no data copied
    rolling3 = windows.mean(axis=1)

    c = np.arange(12).reshape(3, 4)            # C order (row-major)
    f = np.asfortranarray(c)                   # Fortran order (column-major)
    return rolling3, c.strides, f.strides


def c_vs_fortran_timing(n=3000):
    a_c = np.random.rand(n, n)
    a_f = np.asfortranarray(a_c)
    t = time.perf_counter(); a_c.sum(axis=1); t_c = time.perf_counter() - t
    t = time.perf_counter(); a_f.sum(axis=1); t_f = time.perf_counter() - t
    return round(t_c, 4), round(t_f, 4)


def tile_repeat_take(df):
    """tile / repeat / take demo."""
    top_states = df.groupby("state")["yield_t_ha"].mean().sort_values(ascending=False)
    vals = top_states.to_numpy()
    best3 = np.take(top_states.index.to_numpy(), [0, 1, 2])            # take
    return best3, np.repeat([1, 2], 3), np.tile([1, 2], 3), vals[:3].round(2)


if __name__ == "__main__":
    print("Numba active:", HAS_NUMBA)
    df = load_data()

    deficit, stress = broadcasting_grid(df)
    print("\nWater deficit grid (mm), crops x states:", deficit.shape)
    print(deficit.iloc[:, :5].round(0))
    print("\nMost stressed states for Rice:")
    print(stress.loc["Rice"].sort_values(ascending=False).head(3).round(2))

    area, cum = ufunc_methods(df)
    print("\nTotal area per state (reduceat), first 3:\n", area.head(3).round(0))
    print("Running total (accumulate), last value:", round(float(cum[-1])))

    rolling3, c_strides, f_strides = strides_demo(df)
    print("\n3-year rolling mean yield, last 3:", rolling3[-3:].round(2))
    print("Strides C order:", c_strides, "| Fortran order:", f_strides)
    print("Row-sum time C vs F order (s):", c_vs_fortran_timing())

    print("\nTake / repeat / tile:", tile_repeat_take(df))
