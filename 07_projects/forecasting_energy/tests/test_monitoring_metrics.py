import math
from pathlib import Path
import sys

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring.metrics import mean_absolute_error, root_mean_squared_error


@pytest.mark.parametrize(
    ("metric", "expected"),
    [(mean_absolute_error, 1.75), (root_mean_squared_error, 2.5)],
)
def test_metrics_compute_one_dimensional_errors_as_python_floats(metric, expected):
    result = metric([1, 2, 3, 4], [1, 5, -1, 4])

    assert type(result) is float
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [(mean_absolute_error, 1.5), (root_mean_squared_error, math.sqrt(3.5))],
)
def test_metrics_average_over_all_dimensions(metric, expected):
    actual = np.array([[1.0, 2.0], [3.0, 4.0]])
    predicted = np.array([[2.0, 0.0], [6.0, 4.0]])
    result = metric(actual, predicted)

    assert type(result) is float
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("metric", [mean_absolute_error, root_mean_squared_error])
@pytest.mark.parametrize("inputs", [([], []), ([1], []), (np.empty((0, 2)), np.empty((0, 2)))])
def test_metrics_reject_empty_inputs(metric, inputs):
    with pytest.raises(ValueError, match="empty"):
        metric(*inputs)


@pytest.mark.parametrize("metric", [mean_absolute_error, root_mean_squared_error])
@pytest.mark.parametrize("inputs", [(["invalid"], [1]), ([1], ["invalid"])])
def test_metrics_reject_non_numeric_inputs(metric, inputs):
    with pytest.raises(TypeError, match="numeric"):
        metric(*inputs)


@pytest.mark.parametrize("metric", [mean_absolute_error, root_mean_squared_error])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", ["true", "predicted"])
def test_metrics_reject_non_finite_values(metric, value, position):
    inputs = ([value], [1.0]) if position == "true" else ([1.0], [value])

    with pytest.raises(ValueError, match="finite"):
        metric(*inputs)


@pytest.mark.parametrize("metric", [mean_absolute_error, root_mean_squared_error])
@pytest.mark.parametrize(
    "inputs", [([1, 2], [1]), ([[1, 2]], [[1], [2]]), ([1, 2], [[1, 2]])]
)
def test_metrics_reject_different_shapes(metric, inputs):
    with pytest.raises(ValueError, match="same shape"):
        metric(*inputs)
