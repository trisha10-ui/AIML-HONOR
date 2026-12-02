# Precision Agriculture: Crop Yield & Irrigation Optimizer (India)

**Assignment 47 | Advanced Python for Machine Learning (25CS03HT0301)**
**Name:** Trisha Anil Thepale

## What this project does

Uses real Indian crop data to (1) predict crop yield from rainfall, fertiliser, pesticide, crop, season and region, and (2) estimate which states and crops are under the most water stress, so irrigation can be planned where it is needed most. A second layer of modules covers the sensor-fusion, satellite (NDVI), soil-moisture and deep-learning parts of the assignment using **simulated** field data, because the Kaggle dataset has no sensors, NDVI, irrigation logs or soil type.

## Data

| Source | Used by | Notes |
| --- | --- | --- |
| `crop_yield.csv` (Kaggle "Crop Yield in Indian States") | `farm_model.py`, `part_c_numpy.py`, `part_d_storage.py`, `part_e_spark_dl.py` | 19,689 rows, 30 states, 1997-2020. 19,412 rows after cleaning. **Real data.** |
| `synth_data.py` (simulated) | `part_a_fieldzone.py`, `part_b_patsy.py`, `part_c_idw_et.py`, `part_d_rasters.py`, `part_e_parquet_fastai.py` | NDVI passes, irrigation logs, probe logs, weather, field trials, satellite tiles. **Simulated; fixed seed 47.** |

## Requirement coverage, by unit

| Unit | Assignment requirement | Where it is done |
| --- | --- | --- |
| I | OOP engine with `FieldZone`, `SoilProbe`, `WeatherStation` | `part_a_fieldzone.py` (`Sensor` base class, overriding in `SoilProbe.read` / `WeatherStation.read`, inverse-variance sensor fusion in `FieldZone`) |
| I | Custom `EvapotranspirationBoundError` | `part_a_fieldzone.py` (raised by `WeatherStation.read` when ET0 is outside 0-15 mm/day) |
| I | File I/O, exceptions, `FarmDataError`, pandas chain, join, groupby, pivot | `farm_model.py` |
| I | `merge_asof` chain linking NDVI with irrigation logs | `part_a_fieldzone.py` -> `link_ndvi_irrigation` (NDVI -> last irrigation -> last probe -> weather) |
| II | Patsy model `bs(nitrogen, df=4) * bs(water_mm, df=4) + C(soil_type)` in statsmodels | `part_b_patsy.py` (column is `yield_t_ha` because `yield` is a Python keyword) |
| II | Benchmark scikit-learn yield predictors | `part_b_patsy.py` (Ridge poly-3, RandomForest, HistGradientBoosting, leak-free Pipelines, CV + test R2/RMSE) and `farm_model.py` |
| III | Pairwise inverse-distance soil-moisture grids with `ufunc.outer` | `part_c_idw_et.py` -> `idw_grid` (`np.subtract.outer`) |
| III | Penman-Monteith ET0 ufunc with Numba `@vectorize` | `part_c_idw_et.py` -> `penman_monteith_et0` |
| III | Broadcasting, `reduceat`/`accumulate`, `as_strided`, C vs Fortran order | `part_c_numpy.py` |
| IV | Multi-season field-zone rasters and probe logs as HDF5 structured arrays | `part_d_rasters.py` (`RASTER_DT`, `PROBE_DT`, one gzip group per season) |
| IV | Daily water-balance simulation with `@njit` | `part_d_rasters.py` -> `water_balance`; also `part_d_storage.py` |
| IV | Yield-response surfaces and moisture maps (Matplotlib/Seaborn) | `part_d_rasters.py` -> `outputs/yield_response_surface.png`, `outputs/moisture_maps.png` |
| V | Regional Parquet data lake processed in PySpark | `part_e_parquet_fastai.py` (partitioned by region; groupBy, Window, `explain()`) and `part_e_spark_dl.py` |
| V | Package the agronomy-audit wheel | `farm_audit/`, `pyproject.toml`, `dist/farm_audit-0.1.0-py3-none-any.whl` |
| V | FastAI + PyTorch multimodal (satellite + tabular weather) yield model | `part_e_parquet_fastai.py` (CNN branch + MLP branch, trained with the FastAI `Learner`) |

## How to run

```
pip install -r requirements.txt
python farm_model.py
python part_c_numpy.py
python part_d_storage.py
python part_e_spark_dl.py
python make_report.py

# requirement-gap modules
python run_missing_parts.py        # or run each part_*.py file on its own
```

PySpark needs Java 17 or 21. Numba, h5py, PyArrow, PySpark, PyTorch, FastAI and statsmodels are optional: if one is missing, the script prints a message or uses a fallback (for example the scikit-learn MLP in place of the PyTorch/FastAI model).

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
- Neural network: test R-squared 0.842 (scikit-learn MLP fallback). Re-run `part_e_parquet_fastai.py` with PyTorch and FastAI installed to record the multimodal model's R-squared here.
- Highest estimated irrigation need: Haryana (about 714 mm/year), Punjab (671), Delhi (547).
- Spark: best crop per state computed with a Window function; Catalyst plan shown with `explain()`.
- Simulated field trials: Ridge poly-3 R-squared 0.947, HistGradientBoosting 0.924, RandomForest 0.906 (`outputs/part_b_benchmark.csv`).
- Figures: `outputs/part_d_report.png`, `outputs/yield_response_surface.png`, `outputs/moisture_maps.png`.
- Open `outputs/result.html` in a browser to see all results.

## Limitations

- The real dataset is state-level, not per-farm, and has no soil data.
- NDVI, irrigation logs, probe logs, soil type, weather and satellite tiles in the second layer of modules are simulated, so those results show that the methods work, not real agronomic findings.
- Coconut is excluded because its yield is recorded in nuts, not tonnes.
- Crop water needs (`part_c_numpy.py`) and monthly water use (`part_d_storage.py`) are assumed, illustrative values, not measured data.
- Fertiliser and pesticide coefficients show association, not cause and effect.

## Files Format

```
Project/
README.md

47_precision_agriculture/
  requirements.txt
  pyproject.toml
  crop_yield.csv
  synth_data.py              (new)
  farm_model.py
  numba_compat.py
  part_a_fieldzone.py        (new)  Unit I
  part_b_patsy.py            (new)  Unit II
  part_c_numpy.py
  part_c_idw_et.py           (new)  Unit III
  part_d_storage.py
  part_d_rasters.py          (new)  Unit IV
  part_e_spark_dl.py
  part_e_parquet_fastai.py   (new)  Unit V
  run_missing_parts.py       (new)
  make_report.py

  farm_audit/
    __init__.py

  outputs/
    part_d_report.png
    yield_response_surface.png   (new)
    moisture_maps.png            (new)
    part_b_benchmark.csv         (new)
    farm_rasters.h5              (new, created when part_d_rasters.py runs)
    parquet_lake/                (new, created when part_e_parquet_fastai.py runs)
    result.pdf
    result.html

  dist/
    farm_audit-0.1.0-py3-none-any.whl
```
