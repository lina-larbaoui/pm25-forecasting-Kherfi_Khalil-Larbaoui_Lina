"""Calendar-safe feature engineering based on notebook cells 43-45."""
import pandas as pd

ATMOSPHERIC_FEATURES = [
    "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
    "AOD", "NO2", "CO", "O3",
]

def build_temporal_features(daily_timeline: pd.DataFrame) -> pd.DataFrame:
    """Create 1/3-day lags, past rolling means, differences, and calendar features.

    The input must be a regular station-day calendar containing `is_observed`.
    Only previous *observed* calendar days contribute to lagged measurements.
    """
    df = daily_timeline.sort_values(["id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    groups = df.groupby("id")
    observed1 = groups["is_observed"].shift(1).eq(1)
    observed2 = groups["is_observed"].shift(2).eq(1)
    observed3 = groups["is_observed"].shift(3).eq(1)
    three_days = observed1 & observed2 & observed3
    for feature in ATMOSPHERIC_FEATURES:
        df[f"{feature}_lag_1d"] = groups[feature].shift(1).where(observed1)
        df[f"{feature}_lag_3d"] = groups[feature].shift(3).where(three_days)
    for feature in ("temperature_celsius", "AOD"):
        df[f"{feature}_rolling_3d"] = groups[feature].transform(
            lambda series: series.shift(1).rolling(3, min_periods=3).mean()
        ).where(three_days)
    df["temperature_diff_1d"] = (
        groups["temperature_celsius"].shift(1)
        - groups["temperature_celsius"].shift(2)
    ).where(observed1 & observed2)
    previous_pressure = groups["pressure_mb"].shift(1)
    two_days_pressure = groups["pressure_mb"].shift(2)
    df["pressure_change_pct_1d"] = (
        (previous_pressure - two_days_pressure)
        / two_days_pressure.replace(0, float("nan")) * 100
    ).where(observed1 & observed2)
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["season"] = df["month"] % 12 // 3 + 1
    return df


def build_forecasting_data(daily_timeline: pd.DataFrame) -> pd.DataFrame:
    """Add observed previous-day target and keep actual observation days."""
    df = build_temporal_features(daily_timeline)
    previous_observed = df.groupby("id")["is_observed"].shift(1).eq(1)
    df["pm25_lag_1d"] = df.groupby("id")["pm25"].shift(1).where(previous_observed)
    return df.loc[df["is_observed"].eq(1)].copy().reset_index(drop=True)
