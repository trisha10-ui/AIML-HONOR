"""Unit I additions: FieldZone / SoilProbe / WeatherStation sensor-fusion engine,
custom EvapotranspirationBoundError, and a pandas merge_asof chain linking
NDVI satellite indices with irrigation logs (plus probe and weather data)."""
import numpy as np
import pandas as pd

from part_c_idw_et import penman_monteith_et0
import synth_data as sd


class EvapotranspirationBoundError(ValueError):
    """Raised when a computed ET0 value falls outside physically plausible bounds."""

    def __init__(self, value, low=0.0, high=15.0, context=""):
        self.value, self.low, self.high, self.context = value, low, high, context
        super().__init__(f"ET0={value:.2f} mm/day outside [{low}, {high}] {context}".strip())


class Sensor:
    unit = ""

    def __init__(self, sensor_id, noise_sd=0.01):
        self.sensor_id, self.noise_sd = sensor_id, noise_sd

    def read(self, raw):
        return float(raw)

    @property
    def variance(self):
        return self.noise_sd ** 2

    def __repr__(self):
        return f"{type(self).__name__}({self.sensor_id!r})"


class SoilProbe(Sensor):
    unit = "m3/m3"

    def __init__(self, sensor_id, depth_cm=30, noise_sd=0.015):
        super().__init__(sensor_id, noise_sd)
        self.depth_cm = depth_cm

    def read(self, raw):                       # override: clamp to valid volumetric range
        return float(min(max(raw, 0.0), 1.0))


class WeatherStation(Sensor):
    unit = "mm/day"

    def read(self, raw):                       # override: raw is a dict of weather values
        et0 = float(penman_monteith_et0(raw["t_mean"], raw["rh"], raw["u2"],
                                        raw["rn"], raw.get("p_kpa", 101.3)))
        if not (0.0 <= et0 <= 15.0):
            raise EvapotranspirationBoundError(et0, context=f"at {self.sensor_id}")
        return et0


class FieldZone:
    def __init__(self, zone_id, x, y, area_ha, soil_type, station):
        self.zone_id, self.x, self.y = zone_id, x, y
        self.area_ha, self.soil_type, self.station = area_ha, soil_type, station
        self.probes = []

    def add_probe(self, probe):
        self.probes.append(probe)
        return self

    def fused_moisture(self, raw_readings):
        """Inverse-variance weighted average of all probe readings."""
        vals = np.array([p.read(raw_readings[p.sensor_id]) for p in self.probes])
        w = np.array([1.0 / p.variance for p in self.probes])
        return float((w * vals).sum() / w.sum())

    def irrigation_need_mm(self, weather_row, raw_moisture, field_capacity=0.35, root_mm=400):
        et0 = self.station.read(weather_row)
        moisture = self.fused_moisture(raw_moisture)
        deficit = max(field_capacity - moisture, 0.0) * root_mm
        return max(et0 + deficit - weather_row.get("rain_mm", 0.0), 0.0)

    def __repr__(self):
        return f"FieldZone({self.zone_id}, {self.soil_type}, {len(self.probes)} probes)"


def link_ndvi_irrigation(ndvi, irrig, probes, weather, tol_irrig="10D"):
    """merge_asof chain: NDVI -> last irrigation event -> last probe reading -> weather."""
    # merge_asof needs identical datetime resolution on every key
    prep = lambda d: d.assign(ts=d["ts"].astype("datetime64[ns]")).sort_values("ts")
    ndvi, irrig, probes, weather = map(prep, (ndvi, irrig, probes, weather))
    irrig = irrig.assign(irrig_ts=irrig["ts"])

    out = pd.merge_asof(ndvi, irrig, on="ts", by="zone_id",
                        direction="backward", tolerance=pd.Timedelta(tol_irrig))
    out = pd.merge_asof(out, probes, on="ts", by="zone_id",
                        direction="backward", tolerance=pd.Timedelta("2D"))
    out = pd.merge_asof(out, weather[["ts", "t_mean", "rh", "rain_mm"]], on="ts",
                        direction="nearest", tolerance=pd.Timedelta("1D"))
    out["days_since_irrigation"] = (out["ts"] - out["irrig_ts"]).dt.total_seconds() / 86400
    return out


if __name__ == "__main__":
    zones = sd.make_zones()
    ndvi, irrig = sd.make_ndvi(zones), sd.make_irrigation_logs(zones)
    probes, weather = sd.make_probe_logs(zones), sd.make_weather()

    linked = link_ndvi_irrigation(ndvi, irrig, probes, weather)
    print(linked.head(), "\n")
    print("Rows:", len(linked), "| with irrigation match:", linked["irrig_ts"].notna().sum())
    print(linked.groupby("zone_id")[["ndvi", "moisture", "days_since_irrigation"]].mean().round(3), "\n")

    # OOP + sensor fusion demo
    z0 = zones.iloc[0]
    zone = FieldZone(z0.zone_id, z0.x, z0.y, z0.area_ha, z0.soil_type, WeatherStation("WS1"))
    zone.add_probe(SoilProbe("P1", 15)).add_probe(SoilProbe("P2", 30, noise_sd=0.03))
    wx = weather.iloc[40].to_dict()
    need = zone.irrigation_need_mm(wx, {"P1": 0.21, "P2": 0.25})
    print(zone, f"-> irrigation need {need:.1f} mm")

    # Custom exception demo
    try:
        zone.irrigation_need_mm({"t_mean": 55.0, "rh": 5.0, "u2": 9.0, "rn": 30.0},
                                {"P1": 0.2, "P2": 0.2})
    except EvapotranspirationBoundError as e:
        print("Caught EvapotranspirationBoundError:", e)
