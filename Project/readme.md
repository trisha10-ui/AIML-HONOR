# Precision Agriculture: Crop Yield, Soil Moisture & Irrigation Optimizer

**Assignment 47 | Advanced Python for ML (25CS03HT0301)**
**Name:** Trisha Anil Thepale

## What this project does
Predicts crop yield from nitrogen, water and soil type, and
estimates how much water a field needs, so farmers can save
water and improve harvests.

## Data
Synthetic farm data (500 zones): nitrogen, water_mm, soil_type,
yield_t_ha. Generated in `farm_model.py`.

## What I used, by unit
| Unit | What I built |
|---|---|
| I | FarmModel class, file loading with exception handling, pandas cleaning |
| II | Patsy formula + statsmodels OLS, scikit-learn model |
| III | NumPy broadcasting grid, Numba evapotranspiration function |
| IV | HDF5 storage, @njit water-balance simulation, plots |
| V | PySpark aggregation, Keras/PyTorch model |

## How to run
pip install -r requirements.txt
python farm_model.py

## Results
(Add your R² score, one plot, and 1-2 sentences.)

## Limitations
Data is synthetic; a real project would use sensor and satellite data.
