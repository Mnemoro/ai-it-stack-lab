from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import loader, synthetic_data, validator


def test_validation_and_cleaning_interpolates_without_mutating_input():
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    original = pd.DataFrame({"load": [1.0, np.nan, 3.0, 4.0]}, index=idx)
    before = original.copy(deep=True)
    cleaned = validator.clean_time_series_dataframe(original, required_columns=["load"])
    assert cleaned["load"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert original.equals(before)
    assert cleaned is not original


@pytest.mark.parametrize("bad", [pd.DataFrame(), pd.DataFrame({"x": [1]}, index=[0])])
def test_data_validation_rejects_empty_and_non_datetime_inputs(bad):
    with pytest.raises((TypeError, ValueError)):
        validator.validate_datetime_index(bad)


def test_datetime_validation_rejects_nat_index_values():
    idx = pd.DatetimeIndex([pd.Timestamp("2026-01-01"), pd.NaT])
    frame = pd.DataFrame({"x": [1, 2]}, index=idx)

    with pytest.raises(ValueError, match="dataframe DatetimeIndex contains NaT values"):
        validator.validate_datetime_index(frame)


def test_data_validation_rejects_duplicate_index_missing_columns_and_non_numeric():
    idx = pd.DatetimeIndex(["2026-01-01", "2026-01-01"])
    with pytest.raises(ValueError, match="duplicated"):
        validator.validate_datetime_index(pd.DataFrame({"x": [1, 2]}, index=idx))
    valid = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-01", periods=2, freq="h"))
    with pytest.raises(ValueError, match="missing"):
        validator.validate_required_columns(valid, ["absent"])
    with pytest.raises(ValueError, match="non-numeric"):
        validator.validate_numeric_columns(valid.assign(x=["a", "b"]))


@pytest.mark.parametrize("infinity", [np.inf, -np.inf])
def test_numeric_validation_rejects_positive_and_negative_infinity(infinity):
    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    frame = pd.DataFrame({"load": [1., infinity, np.nan]}, index=idx)

    with pytest.raises(ValueError, match="infinite"):
        validator.validate_numeric_columns(frame, ["load"])


def test_time_series_cleaning_sorts_rows():
    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    unordered = pd.DataFrame({"load": [3.0, 1.0, 2.0]}, index=idx[[2, 0, 1]])
    cleaned = validator.clean_time_series_dataframe(unordered, sort_index=True, impute=False)
    assert cleaned.index.equals(idx)
    assert cleaned["load"].tolist() == [1.0, 2.0, 3.0]


def test_causal_imputation_forward_fills_trims_leading_prefix_and_preserves_index():
    idx = pd.date_range("2026-10-25 00:00", periods=7, freq="h", tz="Europe/Rome")
    frame = pd.DataFrame({"temperature": [np.nan, 10., np.nan, 13., np.nan, 15., 16.]}, index=idx)
    before = frame.copy(deep=True)

    result = validator.impute_missing_values_causally(
        frame, ["temperature"], max_gap=1
    )

    assert result.index.equals(idx[1:])
    assert result.index.tz == idx.tz
    assert result.index.freq == idx.freq
    assert result["temperature"].tolist() == [10., 10., 13., 13., 15., 16.]
    pd.testing.assert_frame_equal(frame, before)


def test_causal_imputation_rejects_gaps_over_explicit_limit_without_future_fill():
    idx = pd.date_range("2026-01-01", periods=6, freq="h")
    frame = pd.DataFrame({"x": [1., np.nan, np.nan, 50., 60., 70.]}, index=idx)

    with pytest.raises(ValueError, match="longer than max_gap=1"):
        validator.impute_missing_values_causally(frame, ["x"], max_gap=1)

    one_gap = frame.assign(x=[1., np.nan, 30., 50., 60., 70.])
    result = validator.impute_missing_values_causally(one_gap, ["x"], max_gap=1)
    assert result.loc[idx[1], "x"] == 1.
    assert result.loc[idx[2], "x"] == 30.


def test_causal_imputation_requires_explicit_nonnegative_integer_limit():
    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    frame = pd.DataFrame({"x": [1., 2.]}, index=idx)
    with pytest.raises(TypeError, match="non-negative integer"):
        validator.impute_missing_values_causally(frame, ["x"], max_gap=1.5)
    with pytest.raises(ValueError, match="non-negative integer"):
        validator.impute_missing_values_causally(frame, ["x"], max_gap=-1)


def test_causal_imputation_rejects_irregular_timestamp_steps():
    idx = pd.DatetimeIndex(
        ["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 03:00"]
    )
    frame = pd.DataFrame({"x": [1., np.nan, 3.]}, index=idx)
    with pytest.raises(ValueError, match="regular time interval"):
        validator.impute_missing_values_causally(frame, ["x"], max_gap=1)


def test_synthetic_generators_are_seed_reproducible_and_keep_contract():
    idx = pd.date_range("2026-01-01", periods=24, freq="h", tz="Europe/Rome")
    random_state = np.random.get_state()
    try:
        np.random.seed(17)
        weather1 = synthetic_data.generate_weather_data(idx)
        consumption1 = synthetic_data.generate_consumption_data(idx, weather1)
        production1 = synthetic_data.generate_production_data(idx, weather1)
        np.random.seed(17)
        weather2 = synthetic_data.generate_weather_data(idx)
        consumption2 = synthetic_data.generate_consumption_data(idx, weather2)
        production2 = synthetic_data.generate_production_data(idx, weather2)
    finally:
        np.random.set_state(random_state)
    assert weather1.equals(weather2)
    assert consumption1.equals(consumption2) and production1.equals(production2)
    assert list(weather1.columns) == ["temperature", "irradiance", "wind_speed"]
    assert consumption1.name == "consumption" and production1.name == "production"
    assert weather1.index.equals(idx) and (production1 >= 0).all() and (consumption1 >= 0).all()


def test_loader_reads_synthetic_csv_and_reports_invalid_files(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("timestamp,load\n2026-01-01T00:00:00,1.5\n2026-01-01T01:00:00,2.5\n", encoding="utf-8")
    result = loader.load_dataframe(path, index_column="timestamp", parse_dates=True)
    assert isinstance(result.index, pd.DatetimeIndex)
    assert result["load"].tolist() == [1.5, 2.5]
    with pytest.raises(FileNotFoundError):
        loader.load_dataframe(tmp_path / "missing.csv", index_column=0, parse_dates=True)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_dataframe(empty, index_column=0, parse_dates=True)


def test_loader_rejects_empty_timestamp_values(tmp_path):
    path = tmp_path / "history_with_empty_timestamp.csv"
    path.write_text(
        "timestamp,load\n,1.5\n2026-01-01T01:00:00,2.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="NaT values in DatetimeIndex"):
        loader.load_dataframe(path, index_column="timestamp", parse_dates=True)


def test_loader_rejects_unparseable_timestamp_strings(tmp_path):
    path = tmp_path / "history_with_invalid_timestamp.csv"
    path.write_text("timestamp,load\nnot-a-timestamp,1.5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must parse column"):
        loader.load_dataframe(path, index_column="timestamp", parse_dates=True)


@pytest.mark.parametrize(
    ("parse_dates", "expected_index_name"),
    [
        pytest.param(["timestamp"], "timestamp", id="column-list"),
        pytest.param({"parsed_timestamp": ["timestamp"]}, "parsed_timestamp", id="column-mapping"),
    ],
)
def test_loader_preserves_supported_parse_dates_configurations(
    tmp_path, monkeypatch, parse_dates, expected_index_name
):
    path = tmp_path / "parse_dates_history.csv"
    path.write_text(
        "timestamp,load\n2026-01-01T00:00:00,1.5\n2026-01-01T01:00:00,2.5\n",
        encoding="utf-8",
    )
    original_read_csv = loader.pd.read_csv
    calls = []

    def track_read_csv(*args, **kwargs):
        calls.append(kwargs.get("parse_dates"))
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_csv", track_read_csv)
    result = loader.load_dataframe(path, index_column=0, parse_dates=parse_dates)

    assert isinstance(result.index, pd.DatetimeIndex)
    assert result.index.name == expected_index_name
    assert result.index.equals(
        pd.DatetimeIndex(
            ["2026-01-01T00:00:00", "2026-01-01T01:00:00"],
            name=expected_index_name,
        )
    )
    assert calls == [False, parse_dates]


def test_history_loader_localizes_naive_timestamps_to_requested_timezone(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "DATA_DIRECTORY", tmp_path)
    (tmp_path / loader.CONSUMPTION_HISTORY_FILENAME).write_text(
        "timestamp,consumption\n2026-01-15T12:00:00,42.0\n",
        encoding="utf-8",
    )

    result = loader.load_consumption_history(timezone="Europe/Rome")

    assert result.index.equals(
        pd.DatetimeIndex(["2026-01-15T12:00:00"], tz="Europe/Rome")
    )


def test_history_loader_converts_aware_timestamps_to_requested_timezone(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "DATA_DIRECTORY", tmp_path)
    (tmp_path / loader.CONSUMPTION_HISTORY_FILENAME).write_text(
        "timestamp,consumption\n2026-03-29T01:30:00+00:00,42.0\n",
        encoding="utf-8",
    )

    result = loader.load_consumption_history(timezone="Europe/Rome")

    assert result.index.equals(
        pd.DatetimeIndex(["2026-03-29T03:30:00"], tz="Europe/Rome")
    )


@pytest.mark.parametrize(
    ("timestamp", "error_name", "message_fragment"),
    [
        pytest.param(
            "2026-03-29T02:30:00",
            "NonExistentTimeError",
            "2026-03-29 02:30:00",
            id="spring-forward-nonexistent",
        ),
        pytest.param(
            "2026-10-25T02:30:00",
            "AmbiguousTimeError",
            "2026-10-25 02:30:00",
            id="fall-back-ambiguous",
        ),
    ],
)
def test_history_loader_reports_dst_localization_errors_deterministically(
    tmp_path, monkeypatch, timestamp, error_name, message_fragment
):
    monkeypatch.setattr(loader, "DATA_DIRECTORY", tmp_path)
    (tmp_path / loader.CONSUMPTION_HISTORY_FILENAME).write_text(
        f"timestamp,consumption\n{timestamp},42.0\n",
        encoding="utf-8",
    )

    with pytest.raises(Exception) as error:
        loader.load_consumption_history(timezone="Europe/Rome")

    assert type(error.value).__name__ == error_name
    assert message_fragment in str(error.value)


@pytest.mark.parametrize(
    "timestamp_values",
    [
        pytest.param(("1", "2"), id="integer"),
        pytest.param(("1.5", "2.5"), id="floating"),
    ],
)
def test_loader_rejects_numeric_timestamp_indexes(tmp_path, timestamp_values, monkeypatch):
    path = tmp_path / "numeric_history.csv"
    path.write_text(
        "timestamp,load\n"
        + "\n".join(
            f"{timestamp},{value}"
            for timestamp, value in zip(timestamp_values, [1.0, 2.0])
        )
        + "\n",
        encoding="utf-8",
    )

    original_read_csv = loader.pd.read_csv
    parse_date_options = []

    def track_parse_dates(*args, **kwargs):
        parse_date_options.append(kwargs.get("parse_dates"))
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_csv", track_parse_dates)

    with pytest.raises(ValueError, match="numeric values"):
        loader.load_dataframe(path, index_column="timestamp", parse_dates=True)

    assert parse_date_options == [False]


def test_loader_normalizes_mixed_timezone_offsets_to_utc(tmp_path):
    path = tmp_path / "mixed_timezone_history.csv"
    path.write_text(
        "timestamp,load\n"
        "2026-03-29T01:30:00+01:00,1.0\n"
        "2026-03-29T03:30:00+02:00,2.0\n",
        encoding="utf-8",
    )

    loaded = loader.load_dataframe(path, index_column="timestamp", parse_dates=True)

    assert isinstance(loaded.index, pd.DatetimeIndex)
    assert str(loaded.index.tz) == "UTC"
    assert loaded.index.equals(
        pd.DatetimeIndex(["2026-03-29T00:30:00Z", "2026-03-29T01:30:00Z"])
    )


def test_save_dataframe_round_trips_time_series_csv(tmp_path):
    idx = pd.date_range("2026-10-25 00:00", periods=6, freq="h", tz="Europe/Rome")
    original = pd.DataFrame({"load": np.arange(6, dtype=float) + 1.5}, index=idx)
    destination = loader.save_dataframe(original, tmp_path / "history.csv")

    assert destination == (tmp_path / "history.csv").resolve()
    loaded = loader.load_dataframe(destination, index_column=0, parse_dates=True)
    assert isinstance(loaded.index, pd.DatetimeIndex)
    assert loaded.index.tz is not None
    assert loaded.index.tz_convert("Europe/Rome").equals(idx)
    assert loaded.columns.tolist() == ["load"]
    assert loaded["load"].tolist() == original["load"].tolist()
    with pytest.raises(TypeError, match="DataFrame"):
        loader.save_dataframe([1, 2], tmp_path / "invalid.csv")


def test_specific_history_loaders_read_their_configured_single_series(tmp_path, monkeypatch):
    idx = pd.date_range("2026-02-01", periods=3, freq="h")
    monkeypatch.setattr(loader, "DATA_DIRECTORY", tmp_path)
    (tmp_path / loader.CONSUMPTION_HISTORY_FILENAME).write_text(
        "timestamp,consumption\n" + "\n".join(f"{stamp.isoformat()},{value}" for stamp, value in zip(idx, [1.0, 2.0, 3.0])),
        encoding="utf-8",
    )
    (tmp_path / loader.PRODUCTION_HISTORY_FILENAME).write_text(
        "timestamp,production\n" + "\n".join(f"{stamp.isoformat()},{value}" for stamp, value in zip(idx, [0.0, 0.5, 1.0])),
        encoding="utf-8",
    )
    consumption = loader.load_consumption_history()
    production = loader.load_production_history()
    assert consumption.name == "consumption" and consumption.index.equals(idx)
    assert consumption.tolist() == [1.0, 2.0, 3.0]
    assert production.name == "production" and production.index.equals(idx)
    assert production.tolist() == [0.0, 0.5, 1.0]

    (tmp_path / loader.CONSUMPTION_HISTORY_FILENAME).write_text(
        "timestamp,consumption,extra\n" + "\n".join(f"{stamp.isoformat()},1,2" for stamp in idx),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one"):
        loader.load_consumption_history()
