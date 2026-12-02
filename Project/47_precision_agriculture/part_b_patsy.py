"""Unit II additions: Patsy B-spline response model in statsmodels
('yield ~ bs(nitrogen, df=4) * bs(water_mm, df=4) + C(soil_type)') and a
scikit-learn benchmark of several yield predictors.

Note: 'yield' is a Python keyword and cannot be used as a Patsy variable name,
so the column is called yield_t_ha."""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

import synth_data as sd

FORMULA = "yield_t_ha ~ bs(nitrogen, df=4) * bs(water_mm, df=4) + C(soil_type)"
NUM, CAT = ["nitrogen", "water_mm"], ["soil_type"]


def fit_patsy_ols(df):
    try:
        import statsmodels.formula.api as smf   # Patsy is used internally by the formula API
    except ImportError:
        print("statsmodels/patsy not installed -> pip install patsy statsmodels")
        return None
    model = smf.ols(FORMULA, data=df).fit()
    print(f"OLS (Patsy B-splines): n={int(model.nobs)}  R2={model.rsquared:.3f}  "
          f"adjR2={model.rsquared_adj:.3f}  AIC={model.aic:.1f}  terms={len(model.params)}")
    return model


def benchmark(df, seed=47):
    X, y = df[NUM + CAT], df["yield_t_ha"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)

    def prep(poly=False):                       # preprocessing lives INSIDE the pipeline (no leakage)
        num = Pipeline([("sc", StandardScaler())] +
                       ([("poly", PolynomialFeatures(3, include_bias=False))] if poly else []))
        return ColumnTransformer([("num", num, NUM),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

    models = {
        "Ridge (poly deg 3)": Pipeline([("p", prep(True)), ("m", Ridge(alpha=1.0))]),
        "RandomForest": Pipeline([("p", prep()), ("m", RandomForestRegressor(300, random_state=seed))]),
        "HistGradientBoosting": Pipeline([("p", prep()), ("m", HistGradientBoostingRegressor(random_state=seed))]),
    }
    rows = []
    for name, pipe in models.items():
        cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="r2")
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append({"model": name, "cv_r2_mean": cv.mean(), "cv_r2_std": cv.std(),
                     "test_r2": r2_score(yte, pred),
                     "test_rmse": mean_squared_error(yte, pred) ** 0.5})
    return pd.DataFrame(rows).sort_values("test_r2", ascending=False).round(3)


if __name__ == "__main__":
    df = sd.make_field_trials()
    fit_patsy_ols(df)
    res = benchmark(df)
    print(res.to_string(index=False))
    os.makedirs("outputs", exist_ok=True)
    res.to_csv("outputs/part_b_benchmark.csv", index=False)
