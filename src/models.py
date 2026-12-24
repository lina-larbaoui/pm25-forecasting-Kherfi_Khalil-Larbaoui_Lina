from .features import *
BASELINE_PARAMS = {
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 12,
        "min_samples_split": 2,
        "max_features": "sqrt", "min_samples_leaf": 2,
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.3,
        "max_depth": 6,
        "subsample": 0.8,
    },
}

NAMES = ("Random Forest", "XGBoost", "Stacking")

def make_pipeline(name, params, quick=False, *, indicators=True, removed=()):
    keep = [c for c in FEATURE_COLUMNS if c not in removed]
    flags = [c for c in MISSING_INDICATOR_COLUMNS if indicators and c in keep]
    pre = ColumnTransformer(
        [
            (
                "median",
                SimpleImputer(strategy="median", keep_empty_features=True),
                keep,
            ),
            ("missingness", MissingIndicator(features="all"), flags),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    settings = dict(params)
    if quick:
        settings["n_estimators"] = 8
    if name == "Random Forest":
        estimator = RandomForestRegressor(**settings, n_jobs=THREADS, random_state=SEED)
    elif name == "XGBoost":
        estimator = XGBRegressor(
            **settings,
            objective="reg:squarederror",
            n_jobs=THREADS,
            tree_method="hist",
            random_state=SEED,
        )
    else:
        raise ValueError(name)
    return Pipeline([("preprocessing", pre), ("estimator", estimator)])

RF, XGB, STACK = NAMES
BASE = {**BASELINE_PARAMS, STACK:BASELINE_PARAMS}
GRID = {i:{RF:dict(BASE[RF],min_samples_leaf=i+1),
           XGB:dict(BASE[XGB],learning_rate=.05,subsample=round(.7+.05*i,2))}
        for i in range(5)}
