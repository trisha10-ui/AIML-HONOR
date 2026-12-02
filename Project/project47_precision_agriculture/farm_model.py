"""Assignment 47: Precision Agriculture - Crop Yield & Irrigation Optimizer (India).
Part A (Unit I): OOP, file I/O, exceptions, pandas wrangling.
Part B (Unit II): Patsy formulas, statsmodels OLS, scikit-learn pipeline.
Data: crop_yield.csv (Indian states, 1997-2020): crop, season, state, area,
production, rainfall, fertilizer, pesticide, yield."""
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent      # folder where this file lives


class FarmDataError(Exception):
    """Custom error for problems with the farm data."""


class Sensor:
    def __init__(self, sensor_id, zone):
        self.sensor_id = sensor_id
        self.zone = zone

    def describe(self):
        return f"Sensor {self.sensor_id} in {self.zone}"


class SoilProbe(Sensor):                      # inheritance
    def describe(self):                       # overriding
        return "Soil probe | " + super().describe()


class WeatherStation(Sensor):
    def describe(self):
        return "Weather station | " + super().describe()


# Lookup table for the join: state -> region
REGIONS = pd.DataFrame({
    "state": ["Delhi", "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Punjab",
              "Uttarakhand", "Uttar Pradesh", "Goa", "Gujarat", "Maharashtra",
              "Chhattisgarh", "Madhya Pradesh", "Andhra Pradesh", "Karnataka",
              "Kerala", "Puducherry", "Tamil Nadu", "Telangana", "Bihar",
              "Jharkhand", "Odisha", "West Bengal", "Arunachal Pradesh", "Assam",
              "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Sikkim", "Tripura"],
    "region": ["North"] * 7 + ["West"] * 3 + ["Central"] * 2 + ["South"] * 6
              + ["East"] * 4 + ["Northeast"] * 8,
})


class FarmModel:
    # Patsy formula: log yield explained by standardized rain, its interaction
    # with season, log fertilizer, log pesticide and crop (categorical).
    FORMULA = ("np.log(yield_t_ha) ~ standardize(rain_mm) * C(season)"
               " + np.log1p(fert_kg_ha) + np.log1p(pest_kg_ha) + C(crop)")
    NUM = ["rain_mm", "fert_kg_ha", "pest_kg_ha"]
    CAT = ["crop", "season", "region"]

    REQUIRED = ["Crop", "Crop_Year", "Season", "State", "Area", "Production",
                "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"]

    def __init__(self, path):
        self.path = path
        self.data = None

    def load(self):
        """File I/O with exception handling."""
        try:
            self.data = pd.read_csv(self.path)
        except FileNotFoundError:
            raise FarmDataError(f"File not found: {self.path}")
        missing = [c for c in self.REQUIRED if c not in self.data.columns]
        if missing:
            raise FarmDataError(f"Missing columns: {missing}")

    def clean(self):
        """Pandas method chain."""
        self.data = (
            self.data
            .rename(columns={"Crop": "crop", "Crop_Year": "year", "Season": "season",
                             "State": "state", "Area": "area_ha",
                             "Production": "production",
                             "Annual_Rainfall": "rain_mm",
                             "Fertilizer": "fertilizer_kg",
                             "Pesticide": "pesticide_kg", "Yield": "yield_t_ha"})
            .assign(crop=lambda d: d["crop"].str.strip(),        # remove stray spaces
                    season=lambda d: d["season"].str.strip(),
                    state=lambda d: d["state"].str.strip())
            .dropna()
            .drop_duplicates()
            .query("yield_t_ha > 0 and crop != 'Coconut'")       # coconut is counted in nuts
            .assign(fert_kg_ha=lambda d: d["fertilizer_kg"] / d["area_ha"],
                    pest_kg_ha=lambda d: d["pesticide_kg"] / d["area_ha"],
                    rain_m3_ha=lambda d: d["rain_mm"] * 10)      # 1 mm on 1 ha = 10 m3
        )

    def add_region(self):
        """Relational join with the lookup table."""
        self.data = self.data.merge(REGIONS, on="state", how="left")

    def summary(self):
        """GroupBy aggregation."""
        return (self.data.groupby("region")["yield_t_ha"]
                .agg(["mean", "median", "count"]).round(2))

    def top_crops(self, n=5):
        return (self.data.groupby("crop")["yield_t_ha"].mean()
                .sort_values(ascending=False).head(n).round(2))

    def yearly_pivot(self, crops=("Rice", "Wheat", "Maize")):
        """Reshape: years as rows, crops as columns."""
        sub = self.data[self.data["crop"].isin(crops)]
        return sub.pivot_table(index="year", columns="crop",
                               values="yield_t_ha", aggfunc="mean").round(2)

    # ---------------- Part B (Unit II) ----------------
    def design_matrix(self):
        """Patsy turns the formula into y and a numeric design matrix X."""
        y, X = patsy.dmatrices(self.FORMULA, self.data, return_type="dataframe")
        return y, X

    def fit_ols(self):
        """statsmodels OLS using the same Patsy formula."""
        self.ols = smf.ols(self.FORMULA, data=self.data).fit()
        return self.ols

    def ols_report(self):
        """Coefficients and p-values (crop dummies hidden to keep it short)."""
        keep = [k for k in self.ols.params.index if not k.startswith("C(crop)")]
        return pd.DataFrame({"coef": self.ols.params[keep],
                             "p_value": self.ols.pvalues[keep]}).round(4)

    def fit_sklearn(self):
        """Leak-free scikit-learn pipeline: scaling/encoding is learned on
        the training rows only, then applied to the test rows."""
        prep = ColumnTransformer([
            ("num", StandardScaler(), self.NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.CAT),
        ])
        self.pipe = Pipeline([("prep", prep),
                              ("model", HistGradientBoostingRegressor(random_state=42))])
        X = self.data[self.NUM + self.CAT]
        y = np.log(self.data["yield_t_ha"])
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        self.pipe.fit(X_tr, y_tr)
        pred = self.pipe.predict(X_te)
        return {"R2": round(r2_score(y_te, pred), 3),
                "MAE_log": round(mean_absolute_error(y_te, pred), 3)}

    def predict_yield(self, crop, season, region, rain_mm, fert_kg_ha, pest_kg_ha):
        """Predict yield (t/ha) for one field."""
        row = pd.DataFrame([{"crop": crop, "season": season, "region": region,
                             "rain_mm": rain_mm, "fert_kg_ha": fert_kg_ha,
                             "pest_kg_ha": pest_kg_ha}])
        return round(float(np.exp(self.pipe.predict(row)[0])), 2)


if __name__ == "__main__":
    f = FarmModel(BASE / "crop_yield.csv")
    f.load()
    f.clean()
    f.add_region()
    print(f.data.shape)
    print(f.data.head())
    print(f.summary())
    print(f.top_crops())
    print(f.yearly_pivot().tail())

    # Part B
    y, X = f.design_matrix()
    print("Design matrix:", X.shape)
    f.fit_ols()
    print("OLS R-squared:", round(f.ols.rsquared, 3))
    print(f.ols_report())
    print("Pipeline test scores:", f.fit_sklearn())
    print("Rice, Kharif, South ->", f.predict_yield("Rice", "Kharif", "South", 1200, 100, 0.3), "t/ha")

    print(SoilProbe(1, "Zone A").describe())
    print(WeatherStation(2, "Zone A").describe())

    try:
        FarmModel(BASE / "nofile.csv").load()
    except FarmDataError as e:
        print("Caught:", e)
