"""Utilities for building Seq2Seq time-series windows.

This module contains only the sequence construction logic extracted from the
original energy forecasting notebook. It does not load data, create features,
scale values, validate input dataframes, or train models.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import pandas as pd

Array3D: TypeAlias = np.ndarray
SeriesOrFrame: TypeAlias = pd.Series | pd.DataFrame

__all__ = [
    "build_sequences",
    "build_training_sequences",
    "build_prediction_sequence",
]


def _to_numpy(values: SeriesOrFrame) -> np.ndarray:
    """Return the underlying NumPy values preserving pandas row order."""
    return values.to_numpy(dtype=float, na_value=np.nan)


def _validate_finite_features(
    values: pd.DataFrame,
    name: str,
    *,
    allow_missing_columns: set[str] | None = None,
) -> None:
    """Reject non-finite feature values except NaN in declared target columns."""
    allowed = allow_missing_columns or set()
    try:
        array = values.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values.") from exc
    if np.isinf(array).any():
        raise ValueError(f"{name} contains missing or non-finite (infinite) values.")

    missing_columns = [column for column in values.columns if values[column].isna().any()]
    unauthorized_missing = [column for column in missing_columns if column not in allowed]
    if unauthorized_missing:
        raise ValueError(
            f"{name} contains missing or non-finite values in non-target feature column(s): "
            f"{', '.join(str(column) for column in unauthorized_missing)}."
        )


def _validate_no_infinite_targets(values: SeriesOrFrame, name: str) -> None:
    """Reject infinite targets while allowing NaN labels to be window-filtered."""
    try:
        has_infinity = np.isinf(_to_numpy(values)).any()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if has_infinity:
        raise ValueError(f"{name} contains infinite values.")


def _validate_window_size(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return int(value)


def _validate_time_index(values: SeriesOrFrame, name: str) -> pd.DatetimeIndex:
    if not isinstance(values, (pd.DataFrame, pd.Series)):
        raise TypeError(f"{name} must be a pandas DataFrame or Series.")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex.")
    if values.index.hasnans or not values.index.is_unique:
        raise ValueError(f"{name} index must not contain NaT or duplicate timestamps.")
    if not values.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be ordered increasingly.")
    if len(values.index) > 2:
        step_ns = np.diff(values.index.asi8)
        if np.any(step_ns != step_ns[0]):
            raise ValueError(f"{name} index must have a regular time interval.")
    return values.index


def _validate_aligned_inputs(
    df_features_past: pd.DataFrame,
    df_targets_past: SeriesOrFrame,
    df_features_future: pd.DataFrame,
    df_targets_future: SeriesOrFrame,
) -> None:
    inputs = (
        (df_features_past, "df_features_past"),
        (df_targets_past, "df_targets_past"),
        (df_features_future, "df_features_future"),
        (df_targets_future, "df_targets_future"),
    )
    indexes = [_validate_time_index(values, name) for values, name in inputs]
    if any(not indexes[0].equals(index) for index in indexes[1:]):
        raise ValueError("All sequence inputs must have identical, aligned timestamps.")


def _target_feature_columns(targets: SeriesOrFrame, features: pd.DataFrame) -> set[str]:
    """Identify historical target feature columns by the target names in the API."""
    if isinstance(targets, pd.Series):
        target_names = {targets.name} if targets.name is not None else set()
    else:
        target_names = set(targets.columns)
    return target_names.intersection(features.columns)


def build_sequences(
    df_features_past: pd.DataFrame,
    df_targets_past: SeriesOrFrame,
    df_features_future: pd.DataFrame,
    df_targets_future: SeriesOrFrame,
    lookback: int,
    future_window: int,
) -> tuple[Array3D, Array3D, Array3D]:
    """Build sliding windows for a Seq2Seq forecasting model.

    The implementation mirrors the notebook function ``crea_sequence_dataset``:
    for every chronological position, it creates an encoder window from past
    features, a decoder window from future-known features, and a target window
    from future targets.

    Parameters
    ----------
    df_features_past:
        Chronologically ordered feature dataframe used by the encoder.
    df_targets_past:
        Past targets aligned with the encoder history. A window is excluded if
        any value in this history is missing or non-finite. When a named target
        is also a feature column, its missing values are allowed through initial
        validation and cause only windows using them to be excluded.
    df_features_future:
        Chronologically ordered dataframe of future-known features used by the
        decoder.
    df_targets_future:
        Chronologically ordered target series or dataframe to forecast.
    lookback:
        Number of past time steps included in each encoder window. This is the
        notebook's ``past_window`` parameter.
    future_window:
        Number of future time steps included in each decoder and target window.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(X_enc, X_dec, y)`` where ``X_enc`` contains encoder windows,
        ``X_dec`` contains decoder windows, and ``y`` contains target windows.
        The chronological order of generated windows is preserved. If no window
        is valid, correctly shaped arrays with a zero-length batch dimension are
        returned.
    """
    lookback = _validate_window_size(lookback, "lookback")
    future_window = _validate_window_size(future_window, "future_window")
    _validate_aligned_inputs(
        df_features_past,
        df_targets_past,
        df_features_future,
        df_targets_future,
    )
    _validate_finite_features(
        df_features_past,
        "df_features_past",
        allow_missing_columns=_target_feature_columns(df_targets_past, df_features_past),
    )
    _validate_finite_features(df_features_future, "df_features_future")
    _validate_no_infinite_targets(df_targets_past, "df_targets_past")
    _validate_no_infinite_targets(df_targets_future, "df_targets_future")

    x_enc_list: list[np.ndarray] = []
    x_dec_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    total_len = len(df_features_past)
    for i in range(total_len - lookback - future_window + 1):
        enc_slice = _to_numpy(df_features_past.iloc[i : i + lookback])
        target_history = _to_numpy(df_targets_past.iloc[i : i + lookback])
        dec_features = _to_numpy(
            df_features_future.iloc[i + lookback : i + lookback + future_window]
        )
        y_slice = _to_numpy(
            df_targets_future.iloc[i + lookback : i + lookback + future_window]
        )

        # Missing target history or labels make this sample unusable. This also
        # excludes missing target values embedded in encoder features.
        if not all(
            np.isfinite(values).all()
            for values in (enc_slice, target_history, dec_features, y_slice)
        ):
            continue

        x_enc_list.append(enc_slice)
        x_dec_list.append(dec_features)
        y_list.append(y_slice)

    x_enc = (
        np.stack(x_enc_list)
        if x_enc_list
        else np.empty((0, lookback, df_features_past.shape[1]))
    )
    x_dec = (
        np.stack(x_dec_list)
        if x_dec_list
        else np.empty((0, future_window, df_features_future.shape[1]))
    )
    target_shape = (
        (0, future_window)
        if isinstance(df_targets_future, pd.Series)
        else (0, future_window, df_targets_future.shape[1])
    )
    y = np.stack(y_list) if y_list else np.empty(target_shape)

    return x_enc, x_dec, y


def build_training_sequences(
    features_past: pd.DataFrame,
    targets_past: SeriesOrFrame,
    features_future: pd.DataFrame,
    targets_future: SeriesOrFrame,
    lookback: int,
    future_window: int,
) -> tuple[Array3D, Array3D, Array3D]:
    """Prepare training, validation, or test sequences.

    This is a semantic wrapper around :func:`build_sequences` for fold-specific
    datasets already prepared by the caller. Scaling, feature engineering, and
    chronological train/validation/test splitting remain external to this
    module.

    Parameters
    ----------
    features_past:
        Fold-specific encoder features in chronological order.
    targets_past:
        Fold-specific historical targets. Missing values exclude only windows
        whose encoder history uses them.
    features_future:
        Fold-specific decoder features in chronological order.
    targets_future:
        Fold-specific future targets in chronological order.
    lookback:
        Number of past time steps in each encoder sequence.
    future_window:
        Number of future time steps in each decoder and target sequence.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Encoder inputs, decoder inputs, and target sequences.
    """
    return build_sequences(
        df_features_past=features_past,
        df_targets_past=targets_past,
        df_features_future=features_future,
        df_targets_future=targets_future,
        lookback=lookback,
        future_window=future_window,
    )


def build_prediction_sequence(
    features_past: pd.DataFrame,
    features_future: pd.DataFrame,
    lookback: int,
    future_window: int,
) -> tuple[Array3D, Array3D]:
    """Build the single encoder/decoder sequence used for prediction.

    The logic mirrors the notebook forecast step: take the last ``lookback``
    rows from the already prepared past features for the encoder, take the
    first ``future_window`` rows from the already prepared future-known decoder
    features, and reshape both arrays to include a batch dimension of one.

    Parameters
    ----------
    features_past:
        Chronologically ordered, already prepared encoder features.
    features_future:
        Chronologically ordered, already prepared decoder features for the
        forecast horizon.
    lookback:
        Number of past time steps used by the encoder.
    future_window:
        Number of future time steps used by the decoder.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(X_enc_future, X_dec_future)`` with shapes
        ``(1, lookback, n_encoder_features)`` and
        ``(1, future_window, n_decoder_features)``.
    """
    lookback = _validate_window_size(lookback, "lookback")
    future_window = _validate_window_size(future_window, "future_window")
    past_index = _validate_time_index(features_past, "features_past")
    future_index = _validate_time_index(features_future, "features_future")
    if len(features_past) < max(lookback, 2):
        raise ValueError("features_past must contain at least lookback rows and two timestamps.")
    if len(features_future) < future_window:
        raise ValueError("features_future must contain at least future_window rows.")
    _validate_finite_features(features_past, "features_past")
    _validate_finite_features(features_future, "features_future")
    expected_step_ns = past_index.asi8[-1] - past_index.asi8[-2]
    if future_index.asi8[0] - past_index.asi8[-1] != expected_step_ns:
        raise ValueError("features_future must begin one time interval after features_past.")
    if len(future_index) > 1 and np.any(np.diff(future_index.asi8) != expected_step_ns):
        raise ValueError("features_future must use the same regular time interval as features_past.")

    n_features_enc = features_past.shape[1]
    n_features_dec = features_future.shape[1]

    x_enc_future = features_past.iloc[-lookback:].values.reshape(
        1,
        lookback,
        n_features_enc,
    )
    x_dec_future = features_future.iloc[:future_window].values.reshape(
        1,
        future_window,
        n_features_dec,
    )

    return x_enc_future, x_dec_future
