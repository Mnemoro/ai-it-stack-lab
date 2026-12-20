from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import evaluation
from monitoring.evaluation import EvaluationResult, evaluate_forecast


def test_evaluate_forecast_returns_labeled_result_and_serializable_views():
    result = evaluate_forecast(
        [1, 2, 3, 4], [1, 5, -1, 4], target_name="consumption", dataset_name="TEST"
    )

    assert isinstance(result, EvaluationResult)
    assert result.mae == pytest.approx(1.75)
    assert result.rmse == pytest.approx(2.5)
    assert result.target_name == "consumption"
    assert result.dataset_name == "TEST"
    assert result.metrics == {"mae": 1.75, "rmse": 2.5}
    assert result.as_dict() == {
        "target_name": "consumption",
        "dataset_name": "TEST",
        "mae": 1.75,
        "rmse": 2.5,
    }


def test_evaluate_forecast_defaults_optional_labels_to_none():
    result = evaluate_forecast([2.0], [2.0])

    assert result.target_name is None
    assert result.dataset_name is None
    assert result.as_dict() == {
        "target_name": None,
        "dataset_name": None,
        "mae": 0.0,
        "rmse": 0.0,
    }


def test_evaluation_result_is_immutable_and_returns_independent_mappings():
    result = EvaluationResult(mae=1.0, rmse=2.0, target_name="production")

    with pytest.raises(FrozenInstanceError):
        result.mae = 9.0
    metrics = result.metrics
    metrics["mae"] = 9.0
    serialized = result.as_dict()
    serialized["target_name"] = "changed"
    assert result.metrics == {"mae": 1.0, "rmse": 2.0}
    assert result.target_name == "production"


@pytest.mark.parametrize(
    ("metric_name", "error"),
    [("mean_absolute_error", TypeError("invalid input")),
     ("root_mean_squared_error", ValueError("invalid values"))],
)
def test_evaluate_forecast_propagates_metric_errors(monkeypatch, metric_name, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(evaluation, metric_name, fail)
    with pytest.raises(type(error), match=str(error)) as raised:
        evaluate_forecast([1], [2])
    assert raised.value is error
