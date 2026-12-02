# Precision Agriculture: Crop Yield & Irrigation Optimizer (India)

**Assignment 47 | Advanced Python for Machine Learning (25CS03HT0301)**
**Name:** Trisha Anil Thepale

## What this project does
Uses real Indian crop data to (1) predict crop yield from rainfall, fertiliser,
pesticide, crop, season and region, and (2) estimate which states and crops are
under the most water stress, so irrigation can be planned where it is needed most.
Better yield predictions and smarter water use help farmers and save water.

## Data
`crop_yield.csv` - Kaggle "Crop Yield in Indian States" dataset: 19,689 rows,
30 states, 1997-2020 (crop, season, state, area, production, annual rainfall,
fertiliser, pesticide, yield). After cleaning: 19,412 rows.

## What I used, by unit
| Part | Unit | File | What I built |
|---|---|---|---|
| A | I | `farm_model.py` | Classes with inheritance and overriding (`Sensor`, `SoilProbe`, `WeatherStation`), custom exception `FarmDataError`, file loading with exception handling, pandas method chain, join (state to region), groupby, pivot |
| B | II | `farm_model.py` | Patsy formula with an interaction, statsmodels OLS, leak-free scikit-learn Pipeline (ColumnTransformer + HistGradientBoosting) |
| C | III | `part_c_numpy.py` | Broadcasting water-deficit grid, `ufunc.outer`, `np.add.reduceat` / `accumulate`, `as_strided` rolling window, C vs Fortran order, `take`/`repeat`/`tile`, Numba `@vectorize` water-stress ufunc |
| D | IV | `part_d_storage.py` | Structured array, `np.memmap`, compressed HDF5 (grouped by region), Numba `@njit` soil-moisture irrigation model, Seaborn/Matplotlib report |
| E | V | `part_e_spark_dl.py`, `farm_audit/` | PySpark DataFrame + Window + RDD + Catalyst plan, audit module packaged as a `.whl`, neural network (PyTorch, scikit-learn MLP fallback) |

## How to run
```
pip install -r requirements.txt
python farm_model.py
python part_c_numpy.py
python part_d_storage.py
python part_e_spark_dl.py
python make_report.py
```
PySpark needs Java 17 or 21. Numba, h5py, PySpark and PyTorch are optional:
if one is missing, the code prints a message or uses a fallback.

Build the wheel:
```
pip install build
python -m build --wheel
```
This creates `dist/farm_audit-0.1.0-py3-none-any.whl`.

## Results (my run)
- Yield varies a lot by crop (sugarcane about 51.7 t/ha on average, banana 27.1).
- OLS (log yield): R-squared 0.752. Season, rainfall, fertiliser and pesticide per hectare are significant.
- Scikit-learn pipeline, held-out test set: R-squared 0.825 on log yield.
- Neural network (scikit-learn MLP fallback): test R-squared 0.842.
- Highest estimated irrigation need: Haryana (about 714 mm/year), Punjab (671), Delhi (547).
- Spark: best crop per state computed with a Window function; Catalyst plan shown with `explain()`.
- Figure: `outputs/part_d_report.png`.
- Open outputs/results.html in a browser to see all results

## Limitations
- Data is state-level, not per-farm, and has no soil data.
- Coconut is excluded because its yield is recorded in nuts, not tonnes.
- Crop water needs (`part_c_numpy.py`) and monthly water use (`part_d_storage.py`)
  are assumed, illustrative values, not measured data.
- Fertiliser and pesticide coefficients show association, not cause and effect.
  
## Files Format

```
Project/
README.md
project47_precision_agriculture/
  requirements.txt
  pyproject.toml
  crop_yield.csv
  farm_model.py
  numba_compat.py
  part_c_numpy.py
  part_d_storage.py
  part_e_spark_dl.py
  make_report.py
  farm_audit/
    __init__.py
  outputs/
    part_d_report.png
    result.pdf
    result.html

  dist/
    farm_audit-0.1.0-py3-none-any.whl
```
