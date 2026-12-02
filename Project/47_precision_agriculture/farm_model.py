"""Assignment 47: Precision Agriculture - Crop Yield & Irrigation Optimizer (India).
Part A (Unit I): OOP, file I/O, exceptions, pandas wrangling.
Data: crop_yield.csv (Indian states, 1997-2020): crop, season, state, area,
production, rainfall, fertilizer, pesticide, yield."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent# folder where this file lives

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

    print(SoilProbe(1, "Zone A").describe())
    print(WeatherStation(2, "Zone A").describe())

    try:
        FarmModel(BASE / "nofile.csv").load()
    except FarmDataError as e:
        print("Caught:", e)
