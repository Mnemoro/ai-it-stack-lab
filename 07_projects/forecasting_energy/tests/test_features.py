from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from features.preprocessing import build_historical_dataframe, build_training_dataset, build_time_features, split_train_validation_test
from features.scaling import fit_feature_scaler, fit_target_scaler, inverse_transform_target, transform_features, transform_target
from features.sequence_builder import build_prediction_sequence, build_training_sequences


def _inputs(n=12):
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    weather = pd.DataFrame({"temperature": np.arange(n, dtype=float), "irradiance": np.linspace(0, 1, n), "wind_speed": np.ones(n)}, index=idx)
    return idx, weather, pd.Series(np.arange(n, dtype=float) + 10, index=idx, name="consumption"), pd.Series(np.arange(n, dtype=float) + 2, index=idx, name="production")


def test_preparation_features_split_and_missing_value_handling():
    idx, weather, consumption, production = _inputs()
    weather.loc[idx[3], "temperature"] = np.nan
    before = weather.copy(deep=True)
    data = build_training_dataset(weather, consumption, production, max_feature_gap=2, train_ratio=0.5, val_ratio=0.25, past_window=2)
    assert data.historical.shape == (12, 5) and data.historical.isna().sum().sum() == 0
    assert data.train.index[-1] < data.test.index[-1]
    assert data.time_features.loc[idx[0]].to_dict() == {"hour": 0, "dayofyear": 1, "month": 1}
    assert data.consumption_target.name == "consumption"
    assert weather.equals(before)
    assert data.train.index.equals(idx[:6])
    assert data.validation.index.equals(idx[4:9])
    assert data.test.index.equals(idx[7:])
    # The fold buffers overlap historical encoder rows, while forecast targets
    # begin at the chronological validation/test boundaries.
    assert data.validation.index[2] == idx[6]
    assert data.test.index[2] == idx[9]
    with pytest.raises(ValueError):
        build_time_features(pd.Index([1, 2]))


@pytest.mark.parametrize("infinity", [np.inf, -np.inf])
def test_feature_preprocessing_rejects_infinite_values(infinity):
    idx, weather, consumption, production = _inputs()
    weather.loc[idx[4], "temperature"] = infinity
    with pytest.raises(ValueError, match="infinite"):
        build_training_dataset(
            weather, consumption, production, max_feature_gap=2
        )


@pytest.mark.parametrize(
    "source", ["consumption", "production", "production_timezone"]
)
def test_historical_dataframe_rejects_unaligned_input_indexes(source):
    idx, weather, consumption, production = _inputs()
    if source == "consumption":
        consumption = consumption.iloc[:-1]
    elif source == "production":
        production.index = production.index + pd.Timedelta(hours=1)
    else:
        production.index = production.index.tz_localize("UTC")

    with pytest.raises(ValueError, match="aligned DatetimeIndex"):
        build_historical_dataframe(
            weather, consumption, production, max_feature_gap=2
        )


def _forecast_inputs_with_gaps():
    idx = pd.date_range("2026-01-01", periods=12, freq="h", tz="Europe/Rome")
    weather = pd.DataFrame(
        {
            "temperature": np.arange(12, dtype=float),
            "irradiance": np.arange(12, dtype=float) / 12,
            "wind_speed": np.arange(12, dtype=float) + 2,
        },
        index=idx,
    )
    consumption = pd.Series(np.arange(12, dtype=float) + 20, index=idx, name="consumption")
    production = pd.Series(np.arange(12, dtype=float) + 5, index=idx, name="production")
    return idx, weather, consumption, production


def test_future_validation_values_cannot_change_imputed_training_features():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[5], "temperature"] = np.nan

    first = build_training_dataset(
        weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    changed_weather = weather.copy()
    changed_weather.loc[idx[6], "temperature"] = 6000.
    second = build_training_dataset(
        changed_weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )

    assert first.train.loc[idx[5], "temperature"] == 4.
    pd.testing.assert_frame_equal(first.train, second.train)


def test_test_values_cannot_change_imputed_validation_buffer_or_fold():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[8], "temperature"] = np.nan

    first = build_training_dataset(
        weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    changed_weather = weather.copy()
    changed_weather.loc[idx[9], "temperature"] = 9000.
    second = build_training_dataset(
        changed_weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )

    assert first.validation.loc[idx[8], "temperature"] == 7.
    pd.testing.assert_frame_equal(first.validation, second.validation)


def test_training_gap_uses_previous_observation_not_later_training_value():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[2], "irradiance"] = np.nan
    first = build_training_dataset(
        weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    changed_weather = weather.copy()
    changed_weather.loc[idx[3], "irradiance"] = 1000.
    second = build_training_dataset(
        changed_weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )

    assert first.historical.loc[idx[2], "irradiance"] == weather.loc[idx[1], "irradiance"]
    assert first.historical.loc[idx[2], "irradiance"] == second.historical.loc[idx[2], "irradiance"]


def test_historical_targets_remain_missing_and_long_feature_gaps_fail():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    consumption.loc[idx[5]] = np.nan
    production.loc[idx[7]] = np.nan
    prepared = build_training_dataset(
        weather, consumption, production, max_feature_gap=1,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    assert pd.isna(prepared.historical.loc[idx[5], "consumption"])
    assert pd.isna(prepared.consumption_features.loc[idx[5], "consumption"])
    assert pd.isna(prepared.production_features.loc[idx[7], "production"])
    assert prepared.historical.index.equals(idx)
    assert prepared.historical.loc[idx[6], "consumption"] == consumption.loc[idx[6]]
    assert prepared.historical.loc[idx[8], "production"] == production.loc[idx[8]]

    weather.loc[idx[3:6], "temperature"] = np.nan
    with pytest.raises(ValueError, match="longer than max_gap=1"):
        build_training_dataset(
            weather, consumption, production, max_feature_gap=1,
            train_ratio=0.5, val_ratio=0.25, past_window=2,
        )


def test_initial_feature_prefix_is_dropped_without_backward_fill():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[:2], "wind_speed"] = np.nan
    prepared = build_training_dataset(
        weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )

    assert prepared.historical.index[0] == idx[2]
    assert prepared.historical.loc[idx[2], "wind_speed"] == weather.loc[idx[2], "wind_speed"]
    assert prepared.historical.index.tz == idx.tz
    assert prepared.historical.index.freq == idx.freq


def test_zero_max_feature_gap_rejects_internal_weather_missing_value():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[4], "temperature"] = np.nan

    with pytest.raises(ValueError, match="longer than max_gap=0"):
        build_training_dataset(
            weather,
            consumption,
            production,
            max_feature_gap=0,
            train_ratio=0.5,
            val_ratio=0.25,
            past_window=2,
        )


def test_zero_max_feature_gap_accepts_complete_weather_and_preserves_missing_targets():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    consumption.loc[idx[4]] = np.nan
    production.loc[idx[8]] = np.nan

    prepared = build_training_dataset(
        weather,
        consumption,
        production,
        max_feature_gap=0,
        train_ratio=0.5,
        val_ratio=0.25,
        past_window=2,
    )

    assert prepared.historical.index.equals(idx)
    assert pd.isna(prepared.historical.loc[idx[4], "consumption"])
    assert pd.isna(prepared.historical.loc[idx[8], "production"])
    assert prepared.historical[["temperature", "irradiance", "wind_speed"]].notna().all().all()


def test_split_short_input_keeps_chronology_and_required_buffer():
    idx, weather, consumption, production = _inputs(3)
    frame = pd.DataFrame({"x": range(3)}, index=idx)
    train, val, test = split_train_validation_test(frame, train_ratio=0.5, val_ratio=0.25, past_window=10)
    assert len(train) == 1 and len(val) == 2 and len(test) == 2
    assert train.index.max() < val.index.max() < test.index.max()


def test_scaling_preserves_pandas_metadata_roundtrips_and_rejects_missing_values():
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    frame = pd.DataFrame({"a": [0., 1., 2., 3.], "b": [4., 3., 2., 1.]}, index=idx)
    original = frame.copy(deep=True)
    train = frame.iloc[:2]
    validation = frame.iloc[2:]
    scaler = fit_feature_scaler(train)
    scaled = transform_features(frame, scaler)
    assert scaled.index.equals(idx) and list(scaled.columns) == ["a", "b"]
    np.testing.assert_allclose(transform_features(train, scaler).mean().to_numpy(), 0, atol=1e-12)
    # Validation uses training statistics: these values intentionally do not
    # have a zero mean after transformation.
    np.testing.assert_allclose(transform_features(validation, scaler)["a"].to_numpy(), [3.0, 5.0])
    np.testing.assert_allclose(transform_features(validation, scaler)["b"].to_numpy(), [-3.0, -5.0])
    assert frame.equals(original)
    target = pd.Series([10., 20., 30., 40.], index=idx, name="load")
    # Fit on the training fold only; validation values must use these fixed
    # training statistics and therefore need not have mean zero.
    train_target = target.iloc[:2]
    validation_target = target.iloc[2:]
    target_scaler = fit_target_scaler(train_target)
    scaled_target = transform_target(target, target_scaler)
    assert isinstance(scaled_target, pd.Series) and scaled_target.name == "load" and scaled_target.index.equals(idx)
    np.testing.assert_allclose(
        transform_target(validation_target, target_scaler).to_numpy(), [3.0, 5.0]
    )
    pd.testing.assert_series_equal(inverse_transform_target(scaled_target, target_scaler), target)
    with pytest.raises(ValueError):
        fit_feature_scaler(frame.assign(a=[0., np.nan, 2., 3.]))
    with pytest.raises(ValueError):
        transform_target(pd.DataFrame({"a": [1], "b": [2]}), target_scaler)


@pytest.mark.parametrize("infinity", [np.inf, -np.inf])
def test_scaling_rejects_infinite_feature_and_target_values(infinity):
    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    features = pd.DataFrame({"x": [1., 2., 3.]}, index=idx)
    scaler = fit_feature_scaler(features)
    invalid_features = features.copy()
    invalid_features.loc[idx[1], "x"] = infinity
    with pytest.raises(ValueError, match="non-finite"):
        fit_feature_scaler(invalid_features)
    with pytest.raises(ValueError, match="non-finite"):
        transform_features(invalid_features, scaler)

    target = pd.Series([1., 2., 3.], index=idx, name="load")
    target_scaler = fit_target_scaler(target)
    invalid_target = target.copy()
    invalid_target.loc[idx[1]] = infinity
    with pytest.raises(ValueError, match="non-finite"):
        fit_target_scaler(invalid_target)
    with pytest.raises(ValueError, match="non-finite"):
        transform_target(invalid_target, target_scaler)
    with pytest.raises(ValueError, match="non-finite"):
        inverse_transform_target(invalid_target, target_scaler)


def test_scalers_fit_on_training_rows_and_reuse_statistics_for_validation_and_test():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    prepared = build_training_dataset(
        weather, consumption, production, max_feature_gap=1,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    features = prepared.consumption_features
    train_features = features.loc[prepared.train.index]
    scaler = fit_feature_scaler(train_features)

    assert scaler.n_samples_seen_ == len(prepared.train)
    transformed_validation = transform_features(
        features.loc[prepared.validation.index], scaler
    )
    transformed_test = transform_features(features.loc[prepared.test.index], scaler)
    expected_test = (
        features.loc[prepared.test.index].to_numpy() - scaler.mean_
    ) / scaler.scale_
    np.testing.assert_allclose(transformed_test.to_numpy(), expected_test)
    assert not np.isclose(transformed_validation.iloc[2:].to_numpy().mean(), 0.)


def test_scalers_fit_on_available_training_targets_and_keep_identical_statistics():
    idx = pd.date_range("2026-01-01", periods=8, freq="h")
    target_values = pd.Series(
        [10.0, np.nan, 30.0, 50.0, 1000.0, 2000.0, 3000.0, 4000.0],
        index=idx,
        name="consumption",
    )
    features = pd.DataFrame(
        {
            "temperature": [1.0, 2.0, 3.0, 4.0, 1e5, 2e5, 3e5, 4e5],
            "consumption": target_values,
        },
        index=idx,
    )
    train_features = features.iloc[:4]
    train_target = target_values.iloc[:4]
    feature_scaler = fit_feature_scaler(
        train_features,
        target_columns=["consumption"],
    )
    target_scaler = fit_target_scaler(train_target)

    np.testing.assert_allclose(feature_scaler.mean_, [2.5, 30.0])
    np.testing.assert_allclose(feature_scaler.scale_[1], target_scaler.scale_[0])
    assert feature_scaler.mean_[1] == target_scaler.mean_[0]
    assert feature_scaler.n_samples_seen_[1] == 3
    assert target_scaler.n_samples_seen_ == 3
    assert pd.isna(train_features.loc[idx[1], "consumption"])

    no_observations = pd.Series([np.nan, np.nan], name="consumption")
    with pytest.raises(ValueError, match="no available observations"):
        fit_target_scaler(no_observations)
    with pytest.raises(ValueError, match="no available training values"):
        fit_feature_scaler(
            pd.DataFrame({"consumption": [np.nan, np.nan]}),
            target_columns=["consumption"],
        )


def test_scaling_preserves_target_nan_but_rejects_missing_weather_and_infinity():
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    train = pd.DataFrame(
        {
            "temperature": [10.0, 20.0, 30.0, 40.0],
            "consumption": [100.0, np.nan, 120.0, 130.0],
        },
        index=idx,
    )
    scaler = fit_feature_scaler(train, target_columns=["consumption"])
    transformed = transform_features(
        train,
        scaler,
        target_columns=["consumption"],
    )

    assert transformed["consumption"].isna().equals(train["consumption"].isna())
    assert transformed.loc[idx[0], "consumption"] == pytest.approx(
        (100.0 - scaler.mean_[1]) / scaler.scale_[1]
    )
    assert transformed["temperature"].notna().all()

    invalid_weather = train.copy()
    invalid_weather.loc[idx[1], "temperature"] = np.nan
    with pytest.raises(ValueError, match="non-target feature"):
        transform_features(invalid_weather, scaler, target_columns=["consumption"])

    invalid_target_feature = train.copy()
    invalid_target_feature.loc[idx[1], "consumption"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        transform_features(invalid_target_feature, scaler, target_columns=["consumption"])


def test_target_columns_argument_is_explicit_and_validated():
    features = pd.DataFrame(
        {
            "temperature": [10.0, 20.0, 30.0],
            "consumption": [100.0, np.nan, 120.0],
        }
    )

    with pytest.raises(ValueError, match="non-target feature"):
        fit_feature_scaler(features)
    with pytest.raises(ValueError, match="non-target feature"):
        transform_features(features, fit_feature_scaler(features.fillna(0.0)))
    with pytest.raises(TypeError, match="sequence of column names"):
        fit_feature_scaler(features, target_columns="consumption")
    with pytest.raises(TypeError, match="only string column names"):
        fit_feature_scaler(features, target_columns=[1])
    with pytest.raises(ValueError, match="must not contain duplicates"):
        fit_feature_scaler(features, target_columns=["consumption", "consumption"])
    with pytest.raises(ValueError, match="missing target feature column"):
        fit_feature_scaler(features, target_columns=["production"])
    with pytest.raises(ValueError, match="missing target feature column"):
        transform_features(features, fit_feature_scaler(features.fillna(0.0)), target_columns=["production"])


def test_transform_target_preserves_missing_values_and_rejects_infinity():
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    training_target = pd.Series([10.0, np.nan, 30.0, 50.0], index=idx, name="load")
    scaler = fit_target_scaler(training_target)
    values = pd.Series([20.0, np.nan, 40.0, 60.0], index=idx, name="load")

    transformed = transform_target(values, scaler)
    assert transformed.isna().equals(values.isna())
    assert transformed.dropna().tolist() == pytest.approx(
        scaler.transform(values.dropna().to_numpy().reshape(-1, 1)).reshape(-1).tolist()
    )

    invalid = values.copy()
    invalid.iloc[0] = -np.inf
    with pytest.raises(ValueError, match="non-finite"):
        transform_target(invalid, scaler)


@pytest.mark.parametrize("target_name", ["consumption", "production"])
def test_target_feature_and_label_use_identical_scaling_statistics(target_name):
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    target = pd.Series([5.0, np.nan, 15.0, 25.0, 1000.0, 2000.0], index=idx, name=target_name)
    features = pd.DataFrame({"weather": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], target_name: target}, index=idx)
    feature_scaler = fit_feature_scaler(features.iloc[:4], target_columns=[target_name])
    target_scaler = fit_target_scaler(target.iloc[:4])
    scaled_features = transform_features(features, feature_scaler, target_columns=[target_name])
    scaled_target = transform_target(target, target_scaler)

    assert feature_scaler.mean_[1] == target_scaler.mean_[0]
    assert feature_scaler.scale_[1] == target_scaler.scale_[0]
    pd.testing.assert_series_equal(scaled_features[target_name], scaled_target)


def test_feature_pipeline_integration_preserves_causal_folds_scaling_and_targets():
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    weather.loc[idx[5], "temperature"] = np.nan
    prepared = build_training_dataset(
        weather, consumption, production, max_feature_gap=2,
        train_ratio=0.5, val_ratio=0.25, past_window=2,
    )
    raw_features = prepared.consumption_features
    feature_scaler = fit_feature_scaler(raw_features.loc[prepared.train.index])
    target_scaler = fit_target_scaler(prepared.consumption_target.loc[prepared.train.index])
    scaled_features = transform_features(raw_features, feature_scaler)
    scaled_target = transform_target(prepared.consumption_target, target_scaler)

    assert prepared.historical.loc[idx[5], "temperature"] == weather.loc[idx[4], "temperature"]
    assert feature_scaler.n_samples_seen_ == len(prepared.train)
    expected_first_targets = {"train": idx[2], "validation": idx[6], "test": idx[9]}
    for fold_name, fold in (
        ("train", prepared.train),
        ("validation", prepared.validation),
        ("test", prepared.test),
    ):
        fold_features = scaled_features.loc[fold.index]
        fold_targets = scaled_target.loc[fold.index]
        enc, dec, labels = build_training_sequences(
            fold_features,
            fold_targets,
            fold_features,
            fold_targets,
            lookback=2,
            future_window=2,
        )
        assert len(enc) > 0 and len(dec) == len(labels) == len(enc)
        restored_labels = inverse_transform_target(labels, target_scaler)
        assert restored_labels[0, 0] == consumption.loc[expected_first_targets[fold_name]]


def test_integrated_pipeline_filters_missing_targets_without_imputation():
    idx = pd.date_range("2026-01-01", periods=20, freq="h", tz="Europe/Rome")
    weather = pd.DataFrame(
        {
            "temperature": np.arange(20, dtype=float) + 10,
            "irradiance": np.arange(20, dtype=float) / 20,
            "wind_speed": np.arange(20, dtype=float) + 2,
        },
        index=idx,
    )
    weather.loc[idx[4], "temperature"] = np.nan
    consumption = pd.Series(np.arange(20, dtype=float) + 20, index=idx, name="consumption")
    production = pd.Series(np.arange(20, dtype=float) + 5, index=idx, name="production")
    consumption.loc[[idx[2], idx[10], idx[18]]] = np.nan
    production.loc[[idx[2], idx[10], idx[18]]] = np.nan
    consumption.loc[idx[19]] = 1_000_000.0
    production.loc[idx[19]] = 2_000_000.0

    prepared = build_training_dataset(
        weather,
        consumption,
        production,
        max_feature_gap=1,
        train_ratio=0.5,
        val_ratio=0.25,
        past_window=2,
    )
    assert prepared.historical.index.equals(idx)
    assert pd.isna(prepared.historical.loc[idx[2], "consumption"])
    assert pd.isna(prepared.historical.loc[idx[2], "production"])
    assert prepared.historical.loc[idx[3], "consumption"] == consumption.loc[idx[3]]
    assert prepared.historical.loc[idx[4], "temperature"] == weather.loc[idx[3], "temperature"]

    decoder_features = prepared.historical[["temperature", "irradiance", "wind_speed"]]
    valid_window_counts = {}
    for target_name, feature_frame, target in (
        ("consumption", prepared.consumption_features, prepared.consumption_target),
        ("production", prepared.production_features, prepared.production_target),
    ):
        train_features = feature_frame.loc[prepared.train.index]
        target_columns = [target_name]
        feature_scaler = fit_feature_scaler(
            train_features,
            target_columns=target_columns,
        )
        target_scaler = fit_target_scaler(target.loc[prepared.train.index])
        weather_scaler = fit_feature_scaler(
            decoder_features.loc[prepared.train.index]
        )

        assert feature_scaler.mean_[-1] == target_scaler.mean_[0]
        assert feature_scaler.scale_[-1] == target_scaler.scale_[0]
        assert feature_scaler.n_samples_seen_[-1] == len(prepared.train) - 1
        assert target_scaler.n_samples_seen_ == len(prepared.train) - 1

        scaled_features = transform_features(
            feature_frame,
            feature_scaler,
            target_columns=target_columns,
        )
        scaled_decoder = transform_features(decoder_features, weather_scaler)
        scaled_target = transform_target(target, target_scaler)
        assert scaled_features[target_name].isna().equals(target.isna())
        assert scaled_target.isna().equals(target.isna())
        assert pd.isna(scaled_target.loc[idx[2]])
        assert pd.isna(scaled_target.loc[idx[10]])
        assert pd.isna(scaled_target.loc[idx[18]])
        assert scaled_target.loc[idx[19]] > 0

        fold_counts = {}
        for fold_name, fold in (
            ("train", prepared.train),
            ("validation", prepared.validation),
            ("test", prepared.test),
        ):
            encoder, decoder, labels = build_training_sequences(
                scaled_features.loc[fold.index],
                scaled_target.loc[fold.index],
                scaled_decoder.loc[fold.index],
                scaled_target.loc[fold.index],
                lookback=2,
                future_window=2,
            )
            assert encoder.shape[1:] == (2, 4)
            assert decoder.shape[1:] == (2, 3)
            assert labels.shape[1:] == (2,)
            assert np.isfinite(encoder).all()
            assert np.isfinite(decoder).all()
            assert np.isfinite(labels).all()
            fold_counts[fold_name] = len(encoder)
        valid_window_counts[target_name] = fold_counts

    assert valid_window_counts == {
        "consumption": {"train": 4, "validation": 1, "test": 2},
        "production": {"train": 4, "validation": 1, "test": 2},
    }


@pytest.mark.parametrize("target_name", ["consumption", "production"])
def test_target_columns_propagate_through_train_validation_and_test_transforms(target_name):
    idx, weather, consumption, production = _forecast_inputs_with_gaps()
    target = consumption if target_name == "consumption" else production
    target.loc[[idx[2], idx[7], idx[10]]] = np.nan
    prepared = build_training_dataset(
        weather,
        consumption if target_name == "consumption" else target,
        production if target_name == "production" else production,
        max_feature_gap=0,
        train_ratio=0.5,
        val_ratio=0.25,
        past_window=2,
    )
    feature_frame = (
        prepared.consumption_features
        if target_name == "consumption"
        else prepared.production_features
    )
    fold_frames = [prepared.train, prepared.validation, prepared.test]
    training_features = feature_frame.loc[prepared.train.index]
    scaler = fit_feature_scaler(training_features, target_columns=[target_name])

    assert scaler.n_samples_seen_[-1] == len(prepared.train) - 1
    for fold in fold_frames:
        fold_features = feature_frame.loc[fold.index]
        transformed = transform_features(
            fold_features,
            scaler,
            target_columns=[target_name],
        )
        pd.testing.assert_series_equal(
            transformed[target_name].isna(),
            fold_features[target_name].isna(),
        )
        assert transformed.drop(columns=target_name).notna().all().all()


def test_sequence_builder_uses_target_series_name_to_authorize_only_matching_history_column():
    idx = pd.date_range("2026-01-01", periods=7, freq="h")
    targets = pd.Series(np.arange(7, dtype=float), index=idx, name="consumption")
    features = pd.DataFrame(
        {"consumption": targets, "production": np.arange(7, dtype=float)},
        index=idx,
    )
    features.loc[idx[2], "consumption"] = np.nan

    with pytest.raises(ValueError, match="non-target feature"):
        build_training_sequences(
            features,
            targets.rename("production"),
            features.fillna(0.0),
            targets,
            lookback=2,
            future_window=2,
        )


def test_sequence_windows_have_expected_values_shapes_and_edge_case():
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    features = pd.DataFrame({"x": np.arange(6)}, index=idx)
    targets = pd.Series(np.arange(6) * 10, index=idx)
    original = features.copy(deep=True)
    enc, dec, y = build_training_sequences(features, targets, features, targets, lookback=2, future_window=2)
    assert enc.shape == (3, 2, 1) and dec.shape == (3, 2, 1) and y.shape == (3, 2)
    np.testing.assert_array_equal(enc[0, :, 0], [0, 1])
    np.testing.assert_array_equal(dec[0, :, 0], [2, 3])
    np.testing.assert_array_equal(y[0], [20, 30])
    assert features.equals(original)
    future_index = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=2, freq="h")
    future_features = pd.DataFrame({"x": [6, 7]}, index=future_index)
    enc_p, dec_p = build_prediction_sequence(features, future_features, lookback=2, future_window=2)
    assert enc_p.shape == (1, 2, 1) and dec_p.shape == (1, 2, 1)
    np.testing.assert_array_equal(enc_p[0, :, 0], [4, 5])
    np.testing.assert_array_equal(dec_p[0, :, 0], [6, 7])
    empty = build_training_sequences(features.iloc[:3], targets.iloc[:3], features.iloc[:3], targets.iloc[:3], 2, 2)
    assert all(x.shape[0] == 0 for x in empty)


def test_sequence_builder_rejects_misaligned_timestamps_and_invalid_windows():
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    features = pd.DataFrame({"x": np.arange(6)}, index=idx)
    targets = pd.Series(np.arange(6) * 10, index=idx)
    shifted_targets = targets.copy()
    shifted_targets.index = shifted_targets.index + pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="aligned timestamps"):
        build_training_sequences(features, targets, features, shifted_targets, 2, 2)
    with pytest.raises(ValueError, match="positive"):
        build_training_sequences(features, targets, features, targets, 0, 2)
    with pytest.raises(TypeError, match="integer"):
        build_training_sequences(features, targets, features, targets, 2.5, 2)

    irregular = features.copy()
    irregular.index = pd.DatetimeIndex(
        [idx[0], idx[1], idx[2], idx[3] + pd.Timedelta(hours=2), idx[4] + pd.Timedelta(hours=2), idx[5] + pd.Timedelta(hours=2)]
    )
    with pytest.raises(ValueError, match="regular time interval"):
        build_training_sequences(irregular, irregular["x"], irregular, irregular["x"], 2, 2)

    skipped_future = pd.DataFrame(
        {"x": [6, 7]},
        index=pd.date_range(idx[-1] + pd.Timedelta(hours=2), periods=2, freq="h"),
    )
    with pytest.raises(ValueError, match="one time interval"):
        build_prediction_sequence(features, skipped_future, 2, 2)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_prediction_sequence_rejects_missing_and_nonfinite_features(invalid):
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    future_idx = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=2, freq="h")
    features_past = pd.DataFrame({"x": [1., 2., invalid, 4.]}, index=idx)
    features_future = pd.DataFrame({"x": [5., 6.]}, index=future_idx)

    with pytest.raises(ValueError, match="missing or non-finite"):
        build_prediction_sequence(features_past, features_future, 2, 2)


@pytest.mark.parametrize("infinity", [np.inf, -np.inf])
def test_training_sequence_builder_rejects_infinite_features_and_targets(infinity):
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    features = pd.DataFrame({"x": np.arange(6, dtype=float)}, index=idx)
    targets = pd.Series(np.arange(6, dtype=float), index=idx)

    invalid_features = features.copy()
    invalid_features.iloc[2, 0] = infinity
    with pytest.raises(ValueError, match="non-finite"):
        build_training_sequences(
            invalid_features, targets, features, targets, 2, 2
        )

    invalid_targets = targets.copy()
    invalid_targets.iloc[2] = infinity
    with pytest.raises(ValueError, match="infinite"):
        build_training_sequences(
            features, invalid_targets, features, targets, 2, 2
        )


def test_sequence_builder_excludes_windows_with_missing_targets():
    idx = pd.date_range("2026-01-01", periods=8, freq="h")
    features = pd.DataFrame({"x": np.arange(8, dtype=float)}, index=idx)
    targets = pd.Series(np.arange(8, dtype=float) * 10, index=idx)
    targets.loc[idx[2]] = np.nan

    enc, dec, target_windows = build_training_sequences(
        features, targets, features, targets, lookback=2, future_window=2
    )

    # Windows whose encoder history or forecast labels contain the missing
    # target are discarded; the remaining windows retain chronological values.
    assert enc.shape == (2, 2, 1)
    assert dec.shape == (2, 2, 1)
    assert target_windows.shape == (2, 2)
    np.testing.assert_array_equal(enc[:, 0, 0], [3., 4.])
    np.testing.assert_array_equal(target_windows, [[50., 60.], [60., 70.]])


@pytest.mark.parametrize("target_name", ["consumption", "production"])
def test_sequence_builder_excludes_only_windows_using_missing_historical_target(target_name):
    idx = pd.date_range("2026-01-01", periods=10, freq="h")
    target = pd.Series(np.arange(10, dtype=float) + 10, index=idx, name=target_name)
    target.iloc[3] = np.nan
    features = pd.DataFrame(
        {"weather": np.arange(10, dtype=float), target_name: target},
        index=idx,
    )
    future_features = pd.DataFrame({"weather": np.arange(10, dtype=float)}, index=idx)

    encoder, decoder, labels = build_training_sequences(
        features,
        target,
        future_features,
        target,
        lookback=2,
        future_window=2,
    )

    assert encoder.shape == (3, 2, 2)
    assert decoder.shape == (3, 2, 1)
    assert labels.shape == (3, 2)
    assert np.isfinite(encoder).all()
    assert np.isfinite(decoder).all()
    assert np.isfinite(labels).all()
    np.testing.assert_array_equal(encoder[:, 0, 0], [4.0, 5.0, 6.0])


def test_sequence_builder_excludes_windows_with_missing_future_labels_only():
    idx = pd.date_range("2026-01-01", periods=8, freq="h")
    features = pd.DataFrame({"weather": np.arange(8, dtype=float)}, index=idx)
    targets_past = pd.Series(np.arange(8, dtype=float) + 10, index=idx, name="consumption")
    targets_future = targets_past.copy()
    targets_future.iloc[5] = np.nan

    encoder, decoder, labels = build_training_sequences(
        features,
        targets_past,
        features,
        targets_future,
        lookback=2,
        future_window=2,
    )

    assert encoder.shape == (3, 2, 1)
    assert decoder.shape == (3, 2, 1)
    assert labels.shape == (3, 2)
    assert np.isfinite(labels).all()
    np.testing.assert_array_equal(labels, [[12.0, 13.0], [13.0, 14.0], [16.0, 17.0]])


def test_sequence_builder_returns_shaped_empty_arrays_when_all_windows_have_missing_targets():
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    targets = pd.Series(np.nan, index=idx, name="consumption")
    encoder_features = pd.DataFrame(
        {"weather": np.arange(6, dtype=float), "consumption": np.nan},
        index=idx,
    )
    decoder_features = pd.DataFrame({"weather": np.arange(6, dtype=float)}, index=idx)

    encoder, decoder, labels = build_training_sequences(
        encoder_features,
        targets,
        decoder_features,
        targets,
        lookback=2,
        future_window=2,
    )

    assert encoder.shape == (0, 2, 2)
    assert decoder.shape == (0, 2, 1)
    assert labels.shape == (0, 2)


def test_validation_sequence_targets_begin_after_fold_history_buffer():
    idx = pd.date_range("2026-01-01", periods=12, freq="h")
    frame = pd.DataFrame({"x": np.arange(12)}, index=idx)
    targets = pd.Series(np.arange(12) * 10, index=idx)
    _, validation, _ = split_train_validation_test(
        frame, train_ratio=0.5, val_ratio=0.25, past_window=2
    )
    validation_targets = targets.loc[validation.index]

    enc, dec, y = build_training_sequences(
        validation,
        validation_targets,
        validation,
        validation_targets,
        lookback=2,
        future_window=2,
    )

    # The first two rows are the encoder buffer; targets start at the first
    # validation timestamp after the training boundary (idx[6]).
    np.testing.assert_array_equal(enc[0, :, 0], [4, 5])
    np.testing.assert_array_equal(dec[0, :, 0], [6, 7])
    np.testing.assert_array_equal(y[0], [60, 70])

    _, _, test = split_train_validation_test(
        frame, train_ratio=0.5, val_ratio=0.25, past_window=2
    )
    test_targets = targets.loc[test.index]
    test_enc, test_dec, test_y = build_training_sequences(
        test, test_targets, test, test_targets, lookback=2, future_window=2
    )
    # Test fold starts after the validation boundary (idx[9]); buffer rows 7-8
    # provide encoder context without shifting the first test target.
    np.testing.assert_array_equal(test_enc[0, :, 0], [7, 8])
    np.testing.assert_array_equal(test_dec[0, :, 0], [9, 10])
    np.testing.assert_array_equal(test_y[0], [90, 100])
