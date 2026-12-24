from .preprocessing import *

def save_folds(scheme, pairs):
    rows = []
    for k, (train_ids, val_ids) in enumerate(pairs):
        train_ids = [int(i) for i in train_ids]
        val_ids = [int(i) for i in val_ids]
        rows.append(dict(fold=k, train_indices=train_ids, validation_indices=val_ids))
        print(f"Pli {k}   apprentissage {len(train_ids):5d}   validation {len(val_ids):4d}")
    assert len(rows) == 5
    text = json.dumps(rows, indent=2).replace("\n", "\r\n")
    (RAW_OUT / f"folds_{scheme}.json").write_bytes(text.encode("utf-8"))

dates = development.date.unique()
temporal = []
for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5, gap=1).split(dates)):
    train_ids = development.loc[development.date.isin(dates[tr]), "row_id"]
    val_ids = development.loc[development.date.isin(dates[va]), "row_id"]
    shared.loc[val_ids, "fold"] = k
    shared.loc[val_ids, "set"] = "validation"
    temporal.append((train_ids, val_ids))

if FOLD_MODE == "local":
    save_folds("temporal", temporal)
shared.to_csv(RAW_OUT / "shared_cleaned_dataset.csv", index=False,
              encoding="utf-8", lineterminator="\r\n")
display(shared.groupby(["set", "fold"]).size().rename("rows").reset_index())

if FOLD_MODE == "local":
    sizes = development.groupby("id").size().reset_index(name="n")
    sizes = sizes.sort_values(["n", "id"], ascending=False)
    totals = [0] * 5
    station_fold = {}
    for station, size in sizes.itertuples(index=False, name=None):
        k = totals.index(min(totals))
        station_fold[station] = k
        totals[k] += size

    spatial = []
    groups = development.id.map(station_fold)
    for k in range(5):
        tr = development.loc[groups != k]
        va = development.loc[groups == k]
        assert set(tr.id).isdisjoint(va.id)
        spatial.append((tr.row_id, va.row_id))
    save_folds("spatial", spatial)
    print("Stations de développement", development.id.nunique())

if FOLD_MODE == "local":
    random_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    ids = development.row_id.to_numpy()
    standard = [(ids[tr], ids[va]) for tr, va in random_cv.split(ids)]
    save_folds("standard", standard)

SOURCE_COLUMNS = [
    "row_id",
    "date",
    "fold",
    "set",
    "id",
    "latitude",
    "longitude",
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
    "sensor_name",
    "target",
]

VALID_SCHEMES = ("temporal", "spatial", "standard")


def hashes(root):
    source = Path(root)
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.glob("*"))
        if p.name in REFERENCE
    }


def load_generated(root):
    path = Path(root)
    if (path / "protocol.json").exists():
        saved = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
        if saved["mode"] != FOLD_MODE or saved["files"] != hashes(path):
            raise ValueError("Protocol or files changed. Restart and run all cells.")
    df = pd.read_csv(path / "shared_cleaned_dataset.csv", parse_dates=["date"])
    if not set(SOURCE_COLUMNS).issubset(df.columns):
        raise ValueError("Reconstructed CSV has unexpected columns.")
    if df["row_id"].tolist() != list(range(len(df))):
        raise ValueError("row_id must equal original positional indices 0..N-1.")
    if df["target"].isna().any():
        raise ValueError("Unexpected missing target.")
    if (df["target"] <= 0).any() or (df["target"] >= 500).any():
        raise ValueError("Invalid target per professor thresholds (0, 500).")
    if df.duplicated(["id", "date"]).any():
        raise ValueError("Duplicate date-station rows; daily lags would be ambiguous.")
    if not (df["set"].isin(["training", "validation", "test"])).all():
        raise ValueError("Unexpected set values in generated data.")
    if not df.loc[df["set"].eq("test"), "fold"].eq(-1).all():
        raise ValueError("Test data must have fold=-1.")
    if not df.loc[df["set"].eq("training"), "fold"].eq(-1).all():
        raise ValueError("Initial training rows must have fold=-1.")
    if not df.loc[df["set"].eq("validation"), "fold"].between(0, 4).all():
        raise ValueError("Validation rows must belong to fold 0..4.")

    if (
        df[["date", "id", "latitude", "longitude"]].isna().any().any()
        or not df.date.is_monotonic_increasing
    ):
        raise ValueError("Incomplete station/date metadata or unsorted source.")
    if (
        not df.latitude.between(-90, 90).all()
        or not df.longitude.between(-180, 180).all()
    ):
        raise ValueError("Coordinate outside the valid range.")
    if not df.groupby("id")[["latitude", "longitude"]].nunique().eq(1).all().all():
        raise ValueError("Station moved. Review spatial grouping before fitting.")
    if not df["set"].eq("test").equals(df.date.ge("2025-01-01")):
        raise ValueError("Test boundary must be 2025-01-01.")
    folds = {}
    dev_idx = set(df.index[df["set"].ne("test")].tolist())
    test_idx = set(df.index[df["set"].eq("test")].tolist())
    for scheme in VALID_SCHEMES:
        with open(path / f"folds_{scheme}.json", encoding="utf-8") as handle:
            entries = json.load(handle)
        if len(entries) != 5 or sorted(e["fold"] for e in entries) != list(range(5)):
            raise ValueError(f"{scheme}: expected exactly five numbered folds.")
        converted = []
        seen_validation = set()
        for item in sorted(entries, key=lambda x: x["fold"]):
            train = np.asarray(item["train_indices"], dtype=int)
            valid = np.asarray(item["validation_indices"], dtype=int)
            if len(np.unique(train)) != len(train) or len(np.unique(valid)) != len(
                valid
            ):
                raise ValueError(f"{scheme} fold {item['fold']}: repeated row indices.")
            tset, vset = set(train.tolist()), set(valid.tolist())
            if not tset or not vset or tset & vset or not (tset | vset) <= dev_idx:
                raise ValueError(
                    f"{scheme} fold {item['fold']}: invalid or overlapping indices."
                )
            if (tset | vset) & test_idx:
                raise ValueError("The independent test must not appear in CV.")
            if scheme != "temporal" and tset | vset != dev_idx:
                raise ValueError("Incomplete spatial or shuffled development split.")
            if scheme == "temporal":
                dtrain = df.iloc[train]["date"].max()
                dvalid = df.iloc[valid]["date"].min()
                if (dvalid - dtrain).days < 2:
                    raise ValueError("Temporal fold violates full 1-day embargo.")
                if not (df.iloc[valid]["fold"].eq(item["fold"])).all():
                    raise ValueError(
                        "Temporal validation indices do not match CSV fold column."
                    )
            if scheme == "spatial":
                if set(df.iloc[train]["id"]) & set(df.iloc[valid]["id"]):
                    raise ValueError("Spatial CV station overlap.")
            if seen_validation & vset:
                raise ValueError(f"{scheme}: same row appears in two validation folds.")
            seen_validation |= vset
            converted.append((train, valid))
        expected = (
            set(df.index[df["set"].eq("validation")])
            if scheme == "temporal"
            else dev_idx
        )
        if seen_validation != expected:
            raise ValueError(f"{scheme}: incomplete or unexpected validation coverage.")
        folds[scheme] = converted
    return df, folds


def make_dataset_audit(df, folds):
    result = {
        "rows": len(df),
        "stations": int(df["id"].nunique()),
        "training_rows_fold_minus_one": int((df["set"] == "training").sum()),
        "development_rows": int(df["set"].ne("test").sum()),
        "test_rows": int(df["set"].eq("test").sum()),
        "validation_rows": int(df["set"].eq("validation").sum()),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "test_start": str(df.loc[df["set"].eq("test"), "date"].min().date()),
        "missing_NO2": int(df["NO2"].isna().sum()),
        "missing_CO": int(df["CO"].isna().sum()),
        "missing_O3": int(df["O3"].isna().sum()),
        "fold_counts": {s: len(folds[s]) for s in VALID_SCHEMES},
    }
    return result

import io

def official_files(reconstructed):
    data = {name: read_official(name) for name in REFERENCE}
    reference = pd.read_csv(io.BytesIO(data.pop("shared_cleaned_dataset.csv")), parse_dates=["date"])
    exact = ["row_id","date","id","set","fold","sensor_name"]
    pd.testing.assert_frame_equal(reconstructed[exact],reference[exact],check_exact=True)
    pd.testing.assert_frame_equal(reconstructed.isna(),reference.isna())
    pd.testing.assert_frame_equal(reconstructed,reference,rtol=0,atol=1e-12,check_exact=False)
    return data

if FOLD_MODE == "official":
    rebuilt = pd.read_csv(RAW_OUT/"shared_cleaned_dataset.csv",parse_dates=["date"])
    verified = official_files(rebuilt)
    for name,content in verified.items():
        (RAW_OUT/name).write_bytes(content)
    print("Alignment passed. All three official files imported.")

df, folds = load_generated(RAW_OUT)
dev = df.loc[df["set"] != "test"].copy()
assert len(df)==40393 and len(dev)==31172 and df.id.nunique()==80
if FOLD_MODE=="local":
    for (t,v),(i,j) in zip(folds["standard"],KFold(5,shuffle=True,random_state=SEED).split(dev)):
        np.testing.assert_array_equal(t,dev.row_id.to_numpy()[i])
        np.testing.assert_array_equal(v,dev.row_id.to_numpy()[j])

run_hashes = hashes(RAW_OUT)
comparison = pd.DataFrame({"active":run_hashes,"reference":REFERENCE})
comparison["identical_bytes"] = comparison.active == comparison.reference
comparison.to_csv(RAW_OUT/"reference_check.csv",index_label="file")
display(comparison[["identical_bytes"]])
protocol = dict(mode=FOLD_MODE, files=run_hashes, code_sha256=CODE_ID,
                raw_files={f:hashlib.sha256((DATA/f).read_bytes()).hexdigest()
                           for f in ("pm25.csv","gee_features_daily.csv")},
                outer_random_seed=SEED if FOLD_MODE=="local" else "unknown",
                inner_random_seed=SEED, model_seed=SEED, bootstrap_seed=42,
                spatial_bootstrap=42, random_use="diagnostic only",
                alignment="passed" if FOLD_MODE=="official" else "no reference loaded")
(RAW_OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
print(FOLD_MODE,"- 15 verified splits. The active CSV is always reconstructed.")

def inner_splits(dates, stations, scheme, n_splits=5):
    """Split only the outer-training data; leave whole calendar days embargoed."""
    dates = pd.to_datetime(pd.Series(dates)).dt.normalize().reset_index(drop=True)
    stations = np.asarray(stations)
    if scheme == "temporal":
        timeline = pd.DatetimeIndex(dates.unique()).sort_values()
        if len(timeline) < (n_splits + 1) * 3:
            raise ValueError("Not enough calendar days for temporal inner folds.")
        splitter = TimeSeriesSplit(n_splits=n_splits, gap=1)
        for train_days, val_days in splitter.split(timeline):
            ti = np.flatnonzero(dates.isin(timeline[train_days]).to_numpy())
            vi = np.flatnonzero(dates.isin(timeline[val_days]).to_numpy())
            if len(ti) and len(vi):
                if (dates.iloc[vi].min() - dates.iloc[ti].max()).days < 2:
                    raise AssertionError("Inner calendar-day embargo not satisfied.")
                yield ti, vi
    elif scheme == "spatial":
        splitter = GroupKFold(n_splits=min(n_splits, len(np.unique(stations))))
        for ti, vi in splitter.split(np.zeros(len(dates)), groups=stations):
            yield ti, vi
    elif scheme == "standard":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        for ti, vi in splitter.split(np.zeros(len(dates))):
            yield ti, vi
    else:
        raise ValueError("Unexpected validation scheme.")

