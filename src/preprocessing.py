from dataclasses import dataclass
from itertools import combinations, product

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf
from xgboost import XGBRegressor
import hashlib
import joblib
import numpy as np
import os
import platform
import scipy
import shutil
import sklearn
import statsmodels
import time
import xgboost
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle  # Standard library, used only to estimate model size
from IPython.display import Image, display
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from pathlib import Path
import json, pandas as pd
from .config import *

for folder in (OUT, FIG, RAW_OUT):
    folder.mkdir(parents=True, exist_ok=True)

def show_plot(name, width=750):
    display(Image(filename=str(FIG / (name + ".png")), width=width))

print("Résultats", OUT)
print("Workers", WORKERS, "| Threads per estimator", THREADS)
print("scikit-learn", sklearn.__version__, "| XGBoost", xgboost.__version__)



pm = pd.read_csv(DATA / "pm25.csv")
gee = pd.read_csv(DATA / "gee_features_daily.csv")
print("Mesures au sol", pm.shape)
print("Atmosphère", gee.shape)

assert pm.shape == (88041, 5) and gee.shape == (164208, 13)
print("Étape 1 réussie — les deux sources sont chargées.")

geo_key = ["date", "latitude", "longitude"]
station_key = ["date", "id"]
weather = gee.rename(columns={"lat": "latitude", "lon": "longitude"})

def audit_source(data, key):
    dates = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    assert dates.notna().all() and data[key].notna().all().all()
    assert data.latitude.between(-90, 90).all()
    assert data.longitude.between(-180, 180).all()
    if "datetime_utc" in data:
        utc = pd.to_datetime(data.datetime_utc, errors="coerce", utc=True)
        assert utc.dt.tz_localize(None).dt.normalize().eq(dates).all()
    if "id" in data:
        assert data.id.notna().all() and not data.duplicated(station_key).any()
        assert data.groupby("id")[["latitude", "longitude"]].nunique().le(1).all().all()
    assert not data.duplicated(key).any(), "Clé ambiguë, contrôler les doublons."
    return pd.DataFrame({"type": data.dtypes.astype(str), "missing": data.isna().sum(),
                         "missing_pct": 100 * data.isna().mean(), "distinct": data.nunique()})

audit_raw = pd.concat({name: audit_source(data, geo_key)
                       for name, data in [("pm25", pm), ("gee", weather)]})
audit_raw.to_csv(RAW_OUT / "source_audit.csv")
display(audit_raw.rename_axis(["source", "variable"]).reset_index().round(2))
print("Répétitions du couple date et nom", pm.duplicated(["date", "sensor_name"]).sum())

matched = weather.merge(pm, on=geo_key, how="inner", validate="one_to_one")
print("Mesures sans ligne météo", len(pm) - len(matched))
print("Lignes météo sans mesure", len(weather) - len(matched))
print("Observations communes", len(matched))
print("Doublons sur date, coordonnées et id", matched.duplicated(geo_key + ["id"]).sum())

def ordered(data):
    return data.sort_values(station_key).reset_index(drop=True)

raw = ordered(matched[[
    "date", "datetime_utc", "id", "latitude", "longitude",
    "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
    "NO2", "CO", "O3", "AOD", "pm25", "sensor_name"
]])
raw["date"] = pd.to_datetime(raw["date"])
assert not raw.duplicated(station_key).any()
raw.to_csv(RAW_OUT / "combined_gee_pm25.csv", index=False)
print("Jointure", raw.shape, "• Stations", raw.id.nunique())

reason = pd.Series("", index=raw.index)
reason[raw.pm25.isna()] = "missing"
reason[raw.pm25 <= 0] = "pm25 <= 0"
reason[raw.pm25 >= 500] = "pm25 >= 500"

rejected = raw.loc[reason != ""].copy()
rejected["reason"] = reason.loc[rejected.index]
clean = raw.loc[reason == ""].copy().reset_index(drop=True)
assert len(clean) + len(rejected) == len(raw)
assert clean.pm25.between(0, 500, inclusive="neither").all()

counts = reason.value_counts().reindex(["missing", "pm25 <= 0", "pm25 >= 500", ""], fill_value=0)
counts = counts.rename(index={"": "kept"}).rename("rows").to_frame()
counts["pct"] = counts.rows * 100 / len(raw)
display(counts.round(3))
print("Lignes écartées", len(rejected))
print("Après nettoyage", len(clean), "lignes et", clean.id.nunique(), "stations")
counts.to_csv(RAW_OUT / "cleaning_counts.csv")
rejected.to_csv(RAW_OUT / "rejected.csv", index=False)
clean.to_csv(RAW_OUT / "pm25_cleaned.csv", index=False)
print("Dossier de nettoyage", RAW_OUT)

assert (len(raw),len(rejected),len(clean))==(41718,735,40983)

missing = pd.DataFrame({"before": raw.isna().sum(), "after": clean.isna().sum(),
                        "after_pct": 100 * clean.isna().mean()})
display(missing.rename_axis("Variable").reset_index().round(2))
missing.to_csv(RAW_OUT / "missing_before_after.csv")
stations = clean.groupby("id").agg(name=("sensor_name", "first"), start=("date", "min"),
                                   end=("date", "max"), days=("date", "nunique"))
stations["missing_days"] = (stations.end - stations.start).dt.days + 1 - stations.days
stations["max_gap_days"] = clean.groupby("id").date.diff().dt.days.groupby(clean.id).max()
stations.to_csv(RAW_OUT / "local_station_calendar.csv")
display(stations.sort_values("days").head(8))
for group in ["id", "month"]:
    tmp = clean.assign(month=clean.date.dt.to_period("M"))
    missing_pct = tmp[["NO2", "CO", "O3"]].isna().groupby(tmp[group]).mean() * 100
    missing_pct.to_csv(RAW_OUT / f"local_missing_by_{group}.csv")

data = pd.read_csv(RAW_OUT / "pm25_cleaned.csv", parse_dates=["date"])
counts_by_station = data.groupby("id").id.transform("size")
shared = ordered(data.loc[counts_by_station >= 100]).drop(columns="datetime_utc")
shared["target"] = shared.pop("pm25")
shared.insert(0, "row_id", shared.index)
shared.insert(2, "fold", -1)
shared.insert(3, "set", "training")
shared.loc[shared.date >= "2025-01-01", "set"] = "test"

development = shared.loc[shared["set"] != "test"].copy()
print("Sélection", shared.shape, "• Stations", shared.id.nunique())
print("Développement", len(development), "• Test", len(shared) - len(development))
print("Mesures valides hors sélection", len(data) - len(shared))

