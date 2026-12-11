"""CSV loading helpers for historical energy forecasting datasets.

This module contains the data-loading responsibilities that were previously
embedded in the exploratory notebook.  It intentionally handles only CSV-based
historical datasets and stays independent from model-training and visualization
libraries.
"""

from __future__ import annotations

from datetime import tzinfo
from pathlib import Path
from typing import Any

import pandas as pd

ParseDates = bool | list[str] | list[int] | list[list[str]] | list[list[int]] | dict[str, Any]

DATA_DIRECTORY = Path.cwd() / "data"
CONSUMPTION_HISTORY_FILENAME = "consumo_storico.csv"
PRODUCTION_HISTORY_FILENAME = "produzione_storico.csv"

__all__ = [
    "ensure_data_directory",
    "load_dataframe",
    "save_dataframe",
    "load_consumption_history",
    "load_production_history",
]


def ensure_data_directory() -> Path:
    """Create and return the notebook-compatible data directory.

    The original notebook stores generated and externally supplied historical
    CSV files in a ``data`` directory rooted at the current working directory.
    This helper preserves that convention while making directory creation
    explicit and reusable by loading code.

    Returns:
        The absolute path to the ``data`` directory.

    Raises:
        OSError: If the directory cannot be created or accessed.
    """
    try:
        DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Unable to create data directory at {DATA_DIRECTORY}.") from exc

    if not DATA_DIRECTORY.is_dir():
        raise OSError(f"Data path exists but is not a directory: {DATA_DIRECTORY}.")

    return DATA_DIRECTORY


def load_dataframe(
    csv_path: str | Path,
    index_column: str | int,
    parse_dates: ParseDates,
) -> pd.DataFrame:
    """Load a CSV time-series dataset into a dataframe with a datetime index.

    Args:
        csv_path: Path to the CSV file to load.
        index_column: Column name or position to use as the dataframe index.
        parse_dates: Date parsing configuration forwarded to ``pandas.read_csv``.
            Use ``True`` to parse the index column, matching the notebook's CSV
            loading behavior.

    Returns:
        A pandas ``DataFrame`` indexed by a ``DatetimeIndex``.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If the CSV file is empty or the parsed index is not a
            ``DatetimeIndex``.
        OSError: If ``csv_path`` exists but is not a regular file.
        pandas.errors.ParserError: If pandas cannot parse the CSV content.
    """
    path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}.")

    if not path.is_file():
        raise OSError(f"CSV path exists but is not a file: {path}.")

    try:
        dataframe = pd.read_csv(path, index_col=index_column, parse_dates=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}.") from exc

    if pd.api.types.is_numeric_dtype(dataframe.index.dtype):
        raise ValueError(
            f"CSV file index column {index_column!r} contains numeric values; "
            f"expected timestamps: {path}."
        )

    # Validate the raw index before allowing pandas to parse dates. Re-read with
    # the caller's original configuration to preserve parse_dates behavior for
    # valid timestamp columns and other supported pandas parsing modes.
    if parse_dates is not False:
        try:
            dataframe = pd.read_csv(path, index_col=index_column, parse_dates=parse_dates)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file is empty: {path}.") from exc

    # pandas can leave mixed-offset timestamps (for example Europe/Rome data
    # spanning the DST transition) as an object index. Normalize that case to
    # UTC so each timestamp remains unambiguous and usable as a DatetimeIndex.
    if parse_dates is True and not isinstance(dataframe.index, pd.DatetimeIndex):
        try:
            parsed_index = pd.to_datetime(dataframe.index, utc=True)
        except (TypeError, ValueError, OverflowError):
            parsed_index = dataframe.index
        if isinstance(parsed_index, pd.DatetimeIndex):
            dataframe.index = parsed_index

    if dataframe.empty:
        raise ValueError(f"CSV file contains no data rows: {path}.")

    if not isinstance(dataframe.index, pd.DatetimeIndex):
        raise ValueError(
            f"CSV file must parse column {index_column!r} as a pandas DatetimeIndex: {path}."
        )

    if dataframe.index.hasnans:
        raise ValueError(f"CSV file contains NaT values in DatetimeIndex: {path}.")

    return dataframe


def save_dataframe(
    dataframe: pd.DataFrame,
    csv_path: str | Path,
    *,
    index: bool = True,
) -> Path:
    """Save a dataframe as CSV and return the destination path.

    Args:
        dataframe: Dataset to persist.
        csv_path: Destination CSV path.
        index: Whether to include the dataframe index in the file. Defaults to
            ``True`` to preserve the notebook's time-series CSV format.

    Returns:
        The destination path, resolved to an absolute path.

    Raises:
        TypeError: If ``dataframe`` is not a pandas ``DataFrame``.
        OSError: If the destination cannot be written.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    path = Path(csv_path)
    try:
        dataframe.to_csv(path, index=index)
    except OSError as exc:
        raise OSError(f"Unable to save CSV file at {path}.") from exc
    return path.resolve()


def _load_single_series(
    csv_path: Path,
    *,
    dataset_name: str,
    timezone: str | tzinfo | None = None,
) -> pd.Series:
    """Load a one-column historical CSV dataset as a time-indexed series.

    Args:
        csv_path: Path to the historical CSV file.
        dataset_name: Human-readable dataset name used in exception messages.

    Returns:
        A pandas ``Series`` indexed by a ``DatetimeIndex``.

    Raises:
        ValueError: If the CSV does not contain exactly one data column.
        FileNotFoundError: If the CSV file does not exist.
        OSError: If the CSV path is invalid.
    """
    dataframe = load_dataframe(csv_path, index_column=0, parse_dates=True)

    if len(dataframe.columns) != 1:
        raise ValueError(
            f"{dataset_name} CSV must contain exactly one data column; "
            f"found {len(dataframe.columns)} in {csv_path}."
        )

    series = dataframe.iloc[:, 0]
    series.index = dataframe.index
    if timezone is not None:
        if series.index.tz is None:
            series.index = series.index.tz_localize(timezone)
        else:
            series.index = series.index.tz_convert(timezone)
    return series


def load_consumption_history(timezone: str | tzinfo | None = None) -> pd.Series:
    """Load historical consumption from ``data/consumo_storico.csv``.

    When ``timezone`` is provided, naïve timestamps are localized to it and
    timezone-aware timestamps are converted to it.

    Returns:
        A pandas ``Series`` containing historical consumption values indexed by
        a ``DatetimeIndex``.

    Raises:
        FileNotFoundError: If ``data/consumo_storico.csv`` does not exist.
        ValueError: If the file is empty, has an invalid datetime index, or does
            not contain exactly one data column.
        OSError: If the data directory or CSV path cannot be accessed.
    """
    data_directory = ensure_data_directory()
    return _load_single_series(
        data_directory / CONSUMPTION_HISTORY_FILENAME,
        dataset_name="Consumption history",
        timezone=timezone,
    )


def load_production_history(timezone: str | tzinfo | None = None) -> pd.Series:
    """Load historical production from ``data/produzione_storico.csv``.

    When ``timezone`` is provided, naïve timestamps are localized to it and
    timezone-aware timestamps are converted to it.

    Returns:
        A pandas ``Series`` containing historical production values indexed by a
        ``DatetimeIndex``.

    Raises:
        FileNotFoundError: If ``data/produzione_storico.csv`` does not exist.
        ValueError: If the file is empty, has an invalid datetime index, or does
            not contain exactly one data column.
        OSError: If the data directory or CSV path cannot be accessed.
    """
    data_directory = ensure_data_directory()
    return _load_single_series(
        data_directory / PRODUCTION_HISTORY_FILENAME,
        dataset_name="Production history",
        timezone=timezone,
    )
