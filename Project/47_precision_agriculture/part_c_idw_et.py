"""Unit III additions: inverse-distance interpolation via ufunc.outer and a
Penman-Monteith (FAO-56) reference-evapotranspiration ufunc built with Numba @vectorize."""
import math
import numpy as np

try:
    from numba import vectorize
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


def _pm_et0(t_mean, rh, u2, rn, p_kpa):
    """FAO-56 Penman-Monteith ET0 (mm/day). Ground heat flux G = 0 for daily steps."""
    es = 0.6108 * math.exp(17.27 * t_mean / (t_mean + 237.3))   # sat. vapour pressure (kPa)
    ea = es * rh / 100.0                                        # actual vapour pressure
    delta = 4098.0 * es / ((t_mean + 237.3) ** 2)               # slope of es curve
    gamma = 0.000665 * p_kpa                                    # psychrometric constant
    num = 0.408 * delta * rn + gamma * 900.0 / (t_mean + 273.0) * u2 * (es - ea)
    den = delta + gamma * (1.0 + 0.34 * u2)
    return num / den


if HAS_NUMBA:
    penman_monteith_et0 = vectorize(
        ["float64(float64, float64, float64, float64, float64)"],
        target="cpu")(_pm_et0)
else:  # same broadcasting behaviour, no compilation
    penman_monteith_et0 = np.vectorize(_pm_et0, otypes=[float])


def idw_grid(px, py, pv, nx=50, ny=50, extent=(0, 100, 0, 100), power=2.0, eps=1e-9):
    """Inverse-distance-weighted soil-moisture grid.

    np.subtract.outer builds the (n_grid x n_probe) pairwise differences, so the
    whole interpolation is broadcast with no Python loops.
    """
    gx = np.linspace(extent[0], extent[1], nx)
    gy = np.linspace(extent[2], extent[3], ny)
    GX, GY = np.meshgrid(gx, gy)
    dx = np.subtract.outer(GX.ravel(), np.asarray(px))
    dy = np.subtract.outer(GY.ravel(), np.asarray(py))
    dist = np.hypot(dx, dy)                          # ufunc on the pairwise matrix
    w = 1.0 / np.maximum(dist, eps) ** power
    z = (w * np.asarray(pv)).sum(axis=1) / w.sum(axis=1)
    return gx, gy, z.reshape(ny, nx)


if __name__ == "__main__":
    print("Numba available:", HAS_NUMBA)
    et0 = penman_monteith_et0(25.0, 60.0, 2.0, 15.0, 101.3)
    print(f"ET0 (25C, RH60, u2=2, Rn=15): {float(et0):.2f} mm/day  (expected ~5.5)")
    t = np.linspace(10, 40, 4)[:, None]              # broadcasting 4 temps x 3 humidities
    rh = np.array([40.0, 60.0, 80.0])[None, :]
    print(np.round(penman_monteith_et0(t, rh, 2.0, 15.0, 101.3), 2))
    rng = np.random.default_rng(0)
    px, py = rng.uniform(0, 100, 12), rng.uniform(0, 100, 12)
    pv = rng.uniform(0.1, 0.4, 12)
    gx, gy, grid = idw_grid(px, py, pv)
    print("IDW grid:", grid.shape, "min/max", grid.min().round(3), grid.max().round(3))
