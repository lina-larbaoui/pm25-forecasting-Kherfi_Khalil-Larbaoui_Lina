from .checks import *
@dataclass
class StackingResult:
    rf: object
    xgb: object
    ridge: Ridge
    meta_rows: int
    meta_folds: int
    base_seconds: dict
    log_target: bool
    oof: pd.DataFrame

    def predict_all(self, X):
        prf = self.rf.predict(X)
        pxgb = self.xgb.predict(X)
        meta = np.column_stack([prf, pxgb])
        values = {
            "Random Forest": prf,
            "XGBoost": pxgb,
            "Stacking": self.ridge.predict(meta),
        }
        if self.log_target:
            return {k: np.expm1(v.astype(float)) for k, v in values.items()}
        return values

    def predict(self, X):
        return self.predict_all(X)["Stacking"]

def fit_stacking(
    X,
    y,
    dates,
    stations,
    scheme,
    params=None,
    quick=False,
    *,
    removed=(),
    indicators=True,
    log_target=False,
    cap=False,
):
    """True two-level OOF stacking; no validation/test targets are fitted."""
    params = params or BASELINE_PARAMS
    y = np.asarray(y, dtype=float)
    if len(X) != len(y):
        raise ValueError("Feature/target row mismatch.")
    if log_target and cap:
        raise ValueError("Test one target treatment at a time.")

    def label(values):
        if log_target:
            return np.log1p(values)
        if cap:
            q1, q3 = np.quantile(values, [0.25, 0.75])
            return np.minimum(values, q3 + 1.5 * (q3 - q1))
        return values

    def pipeline(name):
        return make_pipeline(
            name, params[name], quick=quick, removed=removed, indicators=indicators
        )

    meta = np.full((len(y), 2), np.nan, dtype=float)
    count = 0
    owner = np.full(len(y), -1)
    for ti, vi in inner_splits(dates, stations, scheme, n_splits=5):
        assert not np.intersect1d(ti,vi).size and (owner[vi] == -1).all()
        if scheme == "temporal":
            assert (dates.iloc[vi].min()-dates.iloc[ti].max()).days >= 2
        if scheme == "spatial":
            assert not np.intersect1d(np.asarray(stations)[ti], np.asarray(stations)[vi]).size
        owner[vi] = count
        X_inner = split_features(X, dates, stations, ti, scheme)
        for j, name in enumerate(("Random Forest", "XGBoost")):
            model = pipeline(name)
            model.fit(X_inner.iloc[ti], label(y[ti]))
            meta[vi, j] = model.predict(X_inner.iloc[vi])
        count += 1
    good = np.isfinite(meta).all(axis=1)
    if count != 5 or good.sum() < 10:
        raise ValueError("Five valid internal OOF folds are required.")
    assert np.array_equal(good, owner>=0)
    if scheme != "temporal":
        assert good.all()
    oof = pd.DataFrame({"Inner":owner,"RF_OOF":meta[:,0],"XGB_OOF":meta[:,1]})
    ridge = Ridge(alpha=1.0)
    ridge.fit(meta[good], label(y[good]))
    full = {}
    seconds = {}
    for name in ("Random Forest", "XGBoost"):
        start = time.perf_counter()
        full[name] = pipeline(name).fit(X, label(y))
        seconds[name] = time.perf_counter() - start
    return StackingResult(
        full["Random Forest"],
        full["XGBoost"],
        ridge,
        int(good.sum()),
        count,
        seconds,
        log_target,
        oof,
    )

def fit_rows(df, X, t, scheme, params, quick=False, **options):
    if df.iloc[t]["set"].eq("test").any():
        raise ValueError("Test in fit rows")
    d = df.iloc[t]
    return fit_stacking(
        X.iloc[t].reset_index(drop=True),
        d.target.to_numpy(),
        d.date.reset_index(drop=True),
        d.id.to_numpy(),
        scheme,
        params=params,
        quick=quick,
        **options,
    )




def benchmark(model, x):
    predictions = {}
    elapsed = {}
    sizes = {}
    rf = model.rf[-1].estimators_
    xgb = model.xgb[-1].get_booster().trees_to_dataframe()
    leaves = [sum(t.get_n_leaves() for t in rf), int(xgb.Feature.eq("Leaf").sum())]
    counts = [len(rf), xgb.Tree.nunique()]
    for name, obj in zip(NAMES, [model.rf, model.xgb, model]):
        start = time.perf_counter()
        predictions[name] = obj.predict(x)
        elapsed[name] = time.perf_counter() - start
        # Exclude audit data from the serialized model size.
        payload = (model.rf,model.xgb,model.ridge) if name=="Stacking" else obj
        sizes[name] = len(pickle.dumps(payload, protocol=5))
    return predictions, elapsed, sizes, counts + [sum(counts)], leaves + [sum(leaves)]

def prefix(df, train, pct):
    # Include only complete dates, never arbitrary fragments of a day.
    counts = df.iloc[train].groupby("date").size().cumsum()
    cut = counts.loc[counts <= len(train) * pct / 100].index.max()
    return train[(df.iloc[train].date <= cut).to_numpy()]



