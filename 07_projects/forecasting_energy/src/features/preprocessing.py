"""Preprocessing utilities for the energy forecasting feature layer.

This module extracts the notebook preprocessing steps that prepare historical
weather, consumption, and production data before scaling and sequence creation.
It intentionally stops at dataframe preparation, target extraction, temporal
feature exposure, and chronological train/validation/test splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from data.validator import (
    clean_time_series_dataframe,
    impute_missing_values_causally,
    validate_aligned_index,
    validate_datetime_index,
)

TEST_RATIO = 0.15
VAL_RATIO = 0.15
TRAIN_RATIO = 1 - TEST_RATIO - VAL_RATIO
PAST_WINDOW = 168
WEATHER_COLUMNS = ["temperature", "irradiance", "wind_speed"]
CONSUMPTION_COLUMN = "consumption"
PRODUCTION_COLUMN = "production"
TARGET_COLUMNS = [CONSUMPTION_COLUMN, PRODUCTION_COLUMN]


__all__ = [
    "PreparedTrainingDataset",
    "build_historical_dataframe",
    "prepare_dataframe",
    "build_time_features",
    "build_training_dataset",
    "split_train_validation_test",
]


@dataclass(frozen=True)
class PreparedTrainingDataset:
    """Container for the dataframe objects needed by later training modules.

    Attributes:
        historical: Complete historical dataframe with weather, consumption,
            and production columns.
        train: Chronological training fold.
        validation: Chronological validation fold, including the notebook's
            past-window buffer before the validation boundary.
        test: Chronological test fold, including the notebook's past-window
            buffer before the test boundary.
        time_features: Timestamp-derived feature dataframe for the historical
            index.
        consumption_features: Encoder dataframe for the consumption model,
            made of weather columns plus the historical consumption target.
        production_features: Encoder dataframe for the production model,
            made of weather columns plus the historical production target.
        consumption_target: Historical consumption target series.
        production_target: Historical production target series.
    """

    historical: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    time_features: pd.DataFrame
    consumption_features: pd.DataFrame
    production_features: pd.DataFrame
    consumption_target: pd.Series
    production_target: pd.Series


def _as_dataframe(series: pd.Series, column_name: str) -> pd.DataFrame:
    """Return ``series`` as a one-column dataframe with ``column_name``."""
    dataframe = series.to_frame(name=column_name)
    validate_datetime_index(dataframe, dataframe_name=f"{column_name} dataframe")
    return dataframe


def build_historical_dataframe(
    weather_df: pd.DataFrame,
    consumption: pd.Series,
    production: pd.Series,
    *,
    max_feature_gap: int,
) -> pd.DataFrame:
    """Build causally prepared historical data for the feature pipeline.

    Args:
        weather_df: Weather dataframe indexed by timestamp and containing
            ``temperature``, ``irradiance``, and ``wind_speed``.
        consumption: Historical consumption series indexed by timestamp.
        production: Historical production series indexed by timestamp.
        max_feature_gap: Maximum consecutive missing feature rows that may be
            forward-filled. This setting is required explicitly.

    Returns:
        A dataframe with causally forward-filled weather features and untouched
        consumption/production targets. Missing target values are preserved in
        both the target columns and the model-specific feature dataframes. An
        incomplete leading feature prefix is removed.

    Raises:
        TypeError: If any input is not indexed by a ``DatetimeIndex``.
        ValueError: If required columns are missing, selected features have an
            excessive missing run, or no complete feature row exists.
    """
    weather = clean_time_series_dataframe(
        weather_df,
        required_columns=WEATHER_COLUMNS,
        numeric_columns=WEATHER_COLUMNS,
        dataframe_name="weather dataframe",
        sort_index=True,
        impute=False,
    )
    consumption_df = clean_time_series_dataframe(
        _as_dataframe(consumption, CONSUMPTION_COLUMN),
        numeric_columns=[CONSUMPTION_COLUMN],
        dataframe_name="consumption dataframe",
        sort_index=True,
        impute=False,
    )
    production_df = clean_time_series_dataframe(
        _as_dataframe(production, PRODUCTION_COLUMN),
        numeric_columns=[PRODUCTION_COLUMN],
        dataframe_name="production dataframe",
        sort_index=True,
        impute=False,
    )

    validate_aligned_index(
        weather,
        consumption_df,
        left_name="weather dataframe",
        right_name="consumption dataframe",
    )
    validate_aligned_index(
        weather,
        production_df,
        left_name="weather dataframe",
        right_name="production dataframe",
    )

    historical = pd.concat([weather[WEATHER_COLUMNS], consumption_df, production_df], axis=1)
    historical = clean_time_series_dataframe(
        historical,
        required_columns=[*WEATHER_COLUMNS, *TARGET_COLUMNS],
        numeric_columns=[*WEATHER_COLUMNS, *TARGET_COLUMNS],
        dataframe_name="historical dataframe",
        sort_index=True,
        impute=False,
    )
    return impute_missing_values_causally(
        historical,
        WEATHER_COLUMNS,
        max_gap=max_feature_gap,
        dataframe_name="historical feature data",
    )


def prepare_dataframe(
    weather_df: pd.DataFrame,
    consumption: pd.Series,
    production: pd.Series,
    *,
    max_feature_gap: int,
) -> pd.DataFrame:
    """Validate and causally prepare the historical input dataframes.

    This compatibility wrapper keeps the public API clear while delegating the
    historical dataframe construction to ``build_historical_dataframe``.

    Args:
        weather_df: Weather dataframe indexed by timestamp and containing
            ``temperature``, ``irradiance``, and ``wind_speed``.
        consumption: Historical consumption series indexed by timestamp.
        production: Historical production series indexed by timestamp.
        max_feature_gap: Maximum number of consecutive missing feature rows
            that may be forward-filled. This setting is required explicitly.

    Returns:
        Weather features forward-filled causally and untouched target columns.
    """
    return build_historical_dataframe(
        weather_df,
        consumption,
        production,
        max_feature_gap=max_feature_gap,
    )


def build_time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Expose timestamp-derived fields without changing notebook formulas.

    Args:
        index: Timestamp index used by historical or future hourly datasets.

    Returns:
        A dataframe indexed by ``index`` with the temporal fields used by the
        notebook formulas: ``hour``, ``dayofyear``, and ``month``.

    Raises:
        ValueError: If ``index`` is not a pandas ``DatetimeIndex``.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("L'indice deve essere un DatetimeIndex.")

    return pd.DataFrame(
        {
            "hour": index.hour,
            "dayofyear": index.dayofyear,
            "month": index.month,
        },
        index=index,
    )


def split_train_validation_test(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    past_window: int = PAST_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-series dataframe chronologically with history buffers.

    Validation and test folds include a backward buffer of up to ``past_window``
    rows so later sequence-building code has enough encoder history.
    """
    validate_datetime_index(df, dataframe_name="split dataframe")
    n_rows = len(df)
    idx_train_end = int(n_rows * train_ratio)
    idx_val_end = int(n_rows * (train_ratio + val_ratio))
    train_buffer = min(past_window, idx_train_end)

    df_train = df.iloc[:idx_train_end]
    val_start_with_buffer = max(0, idx_train_end - train_buffer)
    df_val = df.iloc[val_start_with_buffer:idx_val_end]
    test_start_with_buffer = max(0, idx_val_end - train_buffer)
    df_test = df.iloc[test_start_with_buffer:]
    return df_train, df_val, df_test


def build_training_dataset(
    weather_df: pd.DataFrame,
    consumption: pd.Series,
    production: pd.Series,
    *,
    max_feature_gap: int,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    past_window: int = PAST_WINDOW,
) -> PreparedTrainingDataset:
    """Prepare historical dataframes and targets for later training modules.

    The function only orchestrates preprocessing for already available inputs:
    it builds the historical dataframe, constructs timestamp-derived features,
    performs the chronological split, and returns original-scale feature and
    target dataframes for subsequent modules.

    Args:
        weather_df: Weather dataframe indexed by timestamp.
        consumption: Historical consumption series indexed by timestamp.
        production: Historical production series indexed by timestamp.
        train_ratio: Chronological training ratio.
        val_ratio: Chronological validation ratio.
        past_window: Historical buffer size used by validation and test folds.
        max_feature_gap: Maximum consecutive missing weather-feature rows to
            forward-fill. This setting is required explicitly.

    Returns:
        A ``PreparedTrainingDataset`` containing historical folds, feature
        dataframes, and original-scale target series. Missing values in the
        target series and corresponding historical feature columns are retained.
    """
    historical = prepare_dataframe(
        weather_df,
        consumption,
        production,
        max_feature_gap=max_feature_gap,
    )
    time_features = build_time_features(historical.index)
    train, validation, test = split_train_validation_test(
        historical,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        past_window=past_window,
    )
    consumption_features = pd.concat(
        [historical[WEATHER_COLUMNS], historical[[CONSUMPTION_COLUMN]]],
        axis=1,
    )
    production_features = pd.concat(
        [historical[WEATHER_COLUMNS], historical[[PRODUCTION_COLUMN]]],
        axis=1,
    )

    return PreparedTrainingDataset(
        historical=historical,
        train=train,
        validation=validation,
        test=test,
        time_features=time_features,
        consumption_features=consumption_features,
        production_features=production_features,
        consumption_target=historical[CONSUMPTION_COLUMN],
        production_target=historical[PRODUCTION_COLUMN],
    )
