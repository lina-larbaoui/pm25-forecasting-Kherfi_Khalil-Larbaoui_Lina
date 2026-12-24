import sys
from .eda import *
CALENDAR = ["month_sin","month_cos","weekday_sin","weekday_cos"]
FEATURE_COLUMNS = ([f"{c}_lag_1d" for c in ATMOSPHERIC] + ["pm25_lag_1d"]
                   + [f"{c}_lag_3d" for c in ATMOSPHERIC]
                   + ["temperature_celsius_rolling_3d","AOD_rolling_3d",
                      "temperature_diff_1d","pressure_change_pct_1d"] + CALENDAR)
MISSING_INDICATOR_COLUMNS = [f"{c}_lag_{k}d" for c in GASES for k in (1,3)] + ["pm25_lag_1d"]

purpose = dict(zip(ATMOSPHERIC, ["Thermal conditions","Pressure regime","East-west transport",
    "North-south transport","Aerosol load","Combustion proxy","Combustion proxy","Oxidant conditions"]))
definitions = []
for k in (1,3):
    for c in ATMOSPHERIC:
        definitions.append([f"{c}_lag_{k}d",c,f"x(t-{k})",purpose[c],"Published by J", "Delayed release or gap"])
definitions += [
    ["pm25_lag_1d","target","PM(t-1)","Local persistence","Observed by J","Held-out label if history unavailable"],
    ["temperature_celsius_rolling_3d","temperature_celsius","mean(t-3 to t-1)","Recent thermal regime","Three complete days","Including day t"],
    ["AOD_rolling_3d","AOD","mean(t-3 to t-1)","Sustained aerosol load","Three complete days","Including day t"],
    ["temperature_diff_1d","temperature_celsius","T(t-1) - T(t-2)","Warming or cooling","Two complete days","Wrong time direction"],
    ["pressure_change_pct_1d","pressure_mb","100 * (P(t-1)-P(t-2))/P(t-2)","Relative pressure trend","Two days, nonzero base","Wrong time direction"]]
for c in CALENDAR:
    unit,op = c.split("_")
    angle = "2*pi*(month-1)/12" if unit=="month" else "2*pi*weekday/7"
    definitions.append([c,"date",f"{op}({angle})",unit+" cycle","Known before J","None for local calendar"])
catalog = pd.DataFrame(definitions,columns=["feature","source","formula","purpose","available","risk"])
catalog = catalog.set_index("feature").loc[FEATURE_COLUMNS]
catalog["indicator"] = catalog.index.isin(MISSING_INDICATOR_COLUMNS)
catalog.to_csv(OUT/"feature_catalog.csv")
display(catalog)
roles = {"row_id":"Join and audit","id":"Station history and grouping","date":"Calendar and ordering",
         "target":"Response and past PM only","sensor_name":"Label only","set":"Partition","fold":"Partition",
         "latitude":"Spatial audit only","longitude":"Spatial audit only"}
source_roles = pd.DataFrame({"field":dev.columns,"role":[roles.get(c,"Past atmospheric input") for c in dev]})
source_roles.to_csv(OUT/"source_roles.csv",index=False)
display(source_roles)
calendar_review = pd.DataFrame([
    ["month","date","month(t), 1 to 12","Annual pattern","month_sin and month_cos"],
    ["day_of_week","date","weekday(t), Monday = 0","Weekly pattern","weekday_sin and weekday_cos"],
    ["season","date","(month % 12) // 3 + 1","Seasonal contrast","Remove duplicate month grouping"]
], columns=["old_feature","source","formula","purpose","decision"])
calendar_review["available"] = "Known before J"
calendar_review["risk"] = "No future measurement"
calendar_review.to_csv(OUT/"calendar_review.csv",index=False)
display(calendar_review)

def build_features(df):
    # Join only the EXACT previous calendar days. Never shift across missing days.
    base = df.reset_index(drop=True).copy()
    if base.duplicated(["id", "date"]).any():
        raise ValueError("Station-date uniqueness required for exact-day lag joins.")
    if not np.array_equal(base["row_id"], np.arange(len(base))):
        raise ValueError("Cannot reorder generated rows prior to indexing.")
    prior = ["target"] + ATMOSPHERIC
    expanded = base[["row_id", "id", "date"]].copy()
    for day in (1, 2, 3):
        right = base[["id", "date"] + prior].copy()
        right["date"] = right["date"] + pd.Timedelta(days=day)
        right = right.rename(columns={c: f"past_{day}_{c}" for c in prior})
        expanded = expanded.merge(
            right, on=["id", "date"], how="left", validate="one_to_one", sort=False
        )
    expanded = expanded.sort_values("row_id").reset_index(drop=True)
    valid1 = expanded["past_1_target"].notna()
    valid2 = expanded["past_2_target"].notna()
    valid3 = expanded["past_3_target"].notna()
    three_consecutive = valid1 & valid2 & valid3
    X = pd.DataFrame(index=base.index)
    for col in ATMOSPHERIC:
        X[f"{col}_lag_1d"] = expanded[f"past_1_{col}"]
        X[f"{col}_lag_3d"] = expanded[f"past_3_{col}"].where(three_consecutive)
    X["pm25_lag_1d"] = expanded["past_1_target"]
    for col in ["temperature_celsius", "AOD"]:
        history = expanded[[f"past_{day}_{col}" for day in (1, 2, 3)]]
        X[f"{col}_rolling_3d"] = history.mean(axis=1).where(
            three_consecutive & history.notna().all(axis=1)
        )
    X["temperature_diff_1d"] = (
        expanded["past_1_temperature_celsius"] - expanded["past_2_temperature_celsius"]
    ).where(valid1 & valid2)
    X["pressure_change_pct_1d"] = (
        (expanded["past_1_pressure_mb"] - expanded["past_2_pressure_mb"])
        / expanded["past_2_pressure_mb"].replace(0, np.nan)
        * 100
    ).where(valid1 & valid2)
    month = 2*np.pi*(base.date.dt.month-1)/12
    weekday = 2*np.pi*base.date.dt.day_of_week/7
    X["month_sin"], X["month_cos"] = np.sin(month), np.cos(month)
    X["weekday_sin"], X["weekday_cos"] = np.sin(weekday), np.cos(weekday)
    X = X[FEATURE_COLUMNS]
    if X.shape != (len(df), len(FEATURE_COLUMNS)):
        raise AssertionError("Unexpected feature matrix dimensions.")
    if X.isin([np.inf, -np.inf]).any().any():
        raise AssertionError("Infinite values in engineered features.")
    if X["pm25_lag_1d"].notna().sum() != valid1.sum():
        raise AssertionError("Lag construction error.")
    return X


def split_features(X, dates, stations, train_idx, scheme):
    """In shuffled CV, yesterday's label must belong to this training fold.

    Recompute eligibility on each inner split, including during tuning.
    A safe outer lag can become unsafe in an inner split. Preserve row order.
    Temporal and station holdouts use rolling one-day forecasts.
    """
    if scheme != "standard":
        return X
    days = pd.DatetimeIndex(dates)
    keys = pd.MultiIndex.from_arrays([np.asarray(stations), days])
    if not keys.is_unique or len(keys) != len(X):
        raise ValueError("Expected one aligned row per station and day.")
    yesterday = pd.MultiIndex.from_arrays(
        [np.asarray(stations), days - pd.Timedelta(days=1)]
    )
    allowed = yesterday.isin(keys.take(train_idx))
    result = X.copy()
    result.loc[~allowed, "pm25_lag_1d"] = np.nan
    return result

assert dev.row_id.eq(dev.index).all() and dev.date.max() < pd.Timestamp("2025-01-01")
X = build_features(dev)
assert X.columns.is_unique and not set(X).intersection(dev.columns)
ordered_dev = dev.sort_values(["id","date"])
blocks = ordered_dev.groupby("id").date.diff().dt.days.ne(1).cumsum()
history = ordered_dev.groupby(blocks)[["target"] + ATMOSPHERIC]
p1, p2, p3 = [history.shift(k).sort_index() for k in (1,2,3)]
reference = pd.DataFrame(index=dev.index)
for c in ATMOSPHERIC:
    reference[c+"_lag_1d"] = p1[c]
    reference[c+"_lag_3d"] = p3[c]
reference["pm25_lag_1d"] = p1.target
for c in ["AOD","temperature_celsius"]:
    reference[c+"_rolling_3d"] = (p1[c]+p2[c]+p3[c])/3
reference["temperature_diff_1d"] = p1.temperature_celsius-p2.temperature_celsius
reference["pressure_change_pct_1d"] = 100*(p1.pressure_mb/p2.pressure_mb.replace(0,np.nan)-1)
for c in reference:
    np.testing.assert_allclose(X[c],reference[c],atol=1e-10,equal_nan=True)
for unit, period, index in [("month",12,dev.date.dt.month-1),("weekday",7,dev.date.dt.day_of_week)]:
    pair = X[unit+"_cos"] + 1j*X[unit+"_sin"]
    np.testing.assert_allclose(pair, np.exp(2j*np.pi*index/period),atol=1e-12)

delta = ordered_dev.groupby("id").date.diff().dt.days.reindex(dev.index)
missing = X.pm25_lag_1d.isna()
assert missing.equals(delta.ne(1))
prior_keys = pd.MultiIndex.from_arrays([dev.id,dev.date-pd.Timedelta(days=1)])
raw_keys = pd.MultiIndex.from_frame(raw.loc[raw.date < "2025-01-01",["id","date"]])
reason_lag = np.select([delta.isna(),delta==2,delta.between(3,7),delta>7],
                       ["First record","1 missing day","2-6 missing days","7+ missing days"],default="Available")
lag_audit = dev[["row_id","date","id"]].copy()
lag_audit["reason"] = reason_lag
lag_audit["previous_joined"] = prior_keys.isin(raw_keys)
prior_raw = raw.loc[raw.date < "2025-01-01"].set_index(["id","date"]).pm25.reindex(prior_keys)
np.testing.assert_array_equal(prior_raw.between(0,500,inclusive="neither"), ~missing)
lag_audit["previous_pm"] = X.pm25_lag_1d
lag_audit.to_csv(OUT/"lag_audit.csv",index=False)
display(pd.crosstab(lag_audit.reason,lag_audit.previous_joined))
print("Checked rows, stations, features",len(X),dev.id.nunique(),X.shape[1])
print("Unavailable PM lags",missing.sum(),"including rejected previous readings",(missing & lag_audit.previous_joined).sum())
display(lag_audit.groupby("id").head(3).head(12))

def audit(root, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df, folds = load_generated(root)
    d = df.loc[df["set"].ne("test")].copy()
    x = build_features(d)
    info = make_dataset_audit(df, folds)
    info.update(
        columns=len(df.columns),
        development_stations=d.id.nunique(),
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_station_days=int(df.duplicated(["id", "date"]).sum()),
        duplicate_date_location=int(
            df.duplicated(["date", "latitude", "longitude", "id"]).sum()
        ),
        distinct_names=df.sensor_name.nunique(),
        excluded_here=0,
        upstream_removals=int(pd.read_csv(Path(root) / "row_balance.csv").rows.iloc[0] - len(df)),
        latitude=[df.latitude.min(), df.latitude.max()],
        longitude=[df.longitude.min(), df.longitude.max()],
        above_25_dev_pct=100 * d.target.gt(25).mean(),
        above_50_dev_pct=100 * d.target.gt(50).mean(),
        features=list(x.columns),
        missing_lag_1=int(x.pm25_lag_1d.isna().sum()),
    )
    (out / "dataset_audit.json").write_text(
        json.dumps(info, indent=2), encoding="utf8"
    )
    df.isna().sum().to_frame("missing").assign(
        pct=100 * df.isna().mean(), dtype=df.dtypes.astype(str)
    ).to_csv(out / "source_fields.csv")
    rows = []
    for s, pairs in folds.items():
        for number, (t, v) in enumerate(pairs):
            safe = split_features(x, d.date, d.id, t, s)
            rows.append(
                dict(
                    Scheme=s,
                    Fold=number,
                    Training=len(t),
                    Validation=len(v),
                    Training_ends=d.iloc[t].date.max(),
                    Validation_starts=d.iloc[v].date.min(),
                    Shared_stations=len(set(d.iloc[t].id) & set(d.iloc[v].id)),
                    Initial_rows_in_validation=int(d.iloc[v].fold.eq(-1).sum()),
                    Test_rows=int(df.iloc[np.union1d(t, v)]["set"].eq("test").sum()),
                    Training_lags_masked=int(
                        x.iloc[t].pm25_lag_1d.count() - safe.iloc[t].pm25_lag_1d.count()
                    ),
                )
            )
    pd.DataFrame(rows).to_csv(out / "fold_audit.csv", index=False)
    gas_stats = []
    for fold, (train, _) in enumerate(folds["temporal"]):
        corr = d.iloc[train][GASES].corr()
        gas_stats.append(
            dict(
                Fold=fold,
                NO2_CO=corr.loc["NO2", "CO"],
                NO2_O3=corr.loc["NO2", "O3"],
                CO_O3=corr.loc["CO", "O3"],
            )
        )
    pd.DataFrame(gas_stats).to_csv(out / "gas_correlations_training.csv", index=False)
    return info


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def log_run(root, out, mode, trials, workers, quick=False):
    row = dict(
        UTC=pd.Timestamp.now(tz="UTC").isoformat(),
        Mode=mode,
        Protocol=FOLD_MODE,
        Outer_random_seed=protocol["outer_random_seed"],
        Inner_random_seed=SEED,
        Seed=SEED,
        Trials=trials,
        Quick=quick,
        Workers=workers,
        Threads_per_estimator=THREADS,
        Python=sys.version.split()[0],
        Platform=platform.platform(),
        Processor=platform.processor() or platform.machine(),
        CPU_model=cpu_name(),
        CPUs_available=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        NumPy=np.__version__,
        Pandas=pd.__version__,
        SciPy=scipy.__version__,
        Sklearn=sklearn.__version__,
        XGBoost=xgboost.__version__,
        Statsmodels=statsmodels.__version__,
        Source_files=json.dumps(hashes(root)),
        Code_SHA256=CODE_ID,
        Features=json.dumps(FEATURE_COLUMNS),
    )
    f = out / "experiments.csv"
    pd.DataFrame([row]).to_csv(f, mode="w", header=True, index=False)

info = audit(RAW_OUT, OUT)
log_run(RAW_OUT, OUT, "baseline and optimization", 3, 1, QUICK)
display(table("gas_correlations_training").round(4))

X.to_csv(OUT/"features.csv",index_label="row_id")
