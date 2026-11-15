"""Cleaning and reusable leakage-safe preprocessing from the submitted notebook.

Pipelines are constructed here, but fitting happens only on training folds.
No predictive estimator is trained by these functions.
"""
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ATMOSPHERIC_FEATURES = [
    "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
    "AOD", "NO2", "CO", "O3",
]

# Same 24 predictors and 7 missingness indicators as the full notebook.
FORECAST_FEATURES = (
    [f"{feature}_lag_1d" for feature in ATMOSPHERIC_FEATURES]
    + ["pm25_lag_1d"]
    + [f"{feature}_lag_3d" for feature in ATMOSPHERIC_FEATURES]
    + ["temperature_celsius_rolling_3d", "AOD_rolling_3d",
       "temperature_diff_1d", "pressure_change_pct_1d",
       "month", "day_of_week", "season"]
)
MISSING_INDICATOR_FEATURES = (
    [f"{pollutant}_lag_{lag}d" for pollutant in ("NO2", "CO", "O3")
     for lag in (1, 3)]
    + ["pm25_lag_1d"]
)


def clean_pm25(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only observed targets strictly between 0 and 500 µg/m³."""
    valid = df["pm25"].notna() & (df["pm25"] > 0) & (df["pm25"] < 500)
    return df.loc[valid].copy().reset_index(drop=True)


def make_forecasting_pipelines(feature_columns=None, selected_feature_count=6):
    """Build tree, scaled and SelectKBest configurations of notebook cells 47-49.

    The caller must fit each pipeline on the training partition *only*.
    """
    features = list(FORECAST_FEATURES if feature_columns is None else feature_columns)
    if len(features) != 24 or len(set(features)) != 24:
        raise ValueError("Expected exactly 24 unique forecasting feature names")
    if not set(MISSING_INDICATOR_FEATURES).issubset(features):
        raise ValueError("Missing one or more required pollutant/PM2.5 lag features")
    if selected_feature_count < 1 or selected_feature_count > 31:
        raise ValueError("SelectKBest k must be between 1 and 31")
    tree_transformer = ColumnTransformer([
        ("numeric_imputer", SimpleImputer(strategy="median", keep_empty_features=True), features),
        ("missing_indicators", MissingIndicator(features="all"), MISSING_INDICATOR_FEATURES),
    ])
    scaled_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    scaled_transformer = ColumnTransformer([
        ("scaled_numeric", scaled_numeric, features),
        ("missing_indicators", MissingIndicator(features="all"), MISSING_INDICATOR_FEATURES),
    ])
    tree = Pipeline([("preprocessor", tree_transformer)])
    scaled = Pipeline([("preprocessor", scaled_transformer)])
    selected = Pipeline([
        ("preprocessing", clone(scaled)),
        ("feature_selection", SelectKBest(score_func=f_regression, k=selected_feature_count)),
    ])
    return {
        "Tree Preprocessing": tree,
        "Scaled Preprocessing": scaled,
        "Feature Selection": selected,
    }


def preprocess_training_fold(X_train, X_valid, pipeline, y_train=None):
    """Fit only on the training fold, then transform unseen validation rows."""
    fitted = clone(pipeline)
    training_transformed = fitted.fit_transform(X_train, y_train)
    validation_transformed = fitted.transform(X_valid)
    return training_transformed, validation_transformed, fitted


def calculate_training_outlier_threshold(y_train):
    """Calculate the IQR outlier threshold from training targets only."""
    values = pd.Series(y_train).dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    return q3 + 1.5 * (q3 - q1)


def flag_high_outliers(y_values, upper_threshold):
    return pd.Series(y_values) > upper_threshold
