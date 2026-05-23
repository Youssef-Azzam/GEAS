from __future__ import annotations

import pytest

from implementation_root.surrogate.pf_opf_v2.metrics import classification_metrics, pf_mvp_gate_report
from implementation_root.surrogate.pf_opf_v2.search_loop import plateau_report, write_search_iteration_report
from implementation_root.surrogate.pf_opf_v2.training import _split_graphs


class _Graph:
    def __init__(self, split: str) -> None:
        self.split = split


def test_split_graphs_keeps_calibration_out_of_test_when_test_exists() -> None:
    graphs = [_Graph("train") for _ in range(4)]
    graphs += [_Graph("validation") for _ in range(2)]
    graphs += [_Graph("calibration") for _ in range(3)]
    graphs += [_Graph("test") for _ in range(2)]

    train, validation, test = _split_graphs(graphs)

    assert len(train) == 4
    assert len(validation) == 2
    assert [graph.split for graph in test] == ["test", "test"]


def test_split_graphs_uses_calibration_only_as_no_test_fallback() -> None:
    graphs = [_Graph("train") for _ in range(4)]
    graphs += [_Graph("validation") for _ in range(2)]
    graphs += [_Graph("calibration") for _ in range(2)]

    _train, _validation, test = _split_graphs(graphs)

    assert [graph.split for graph in test] == ["calibration", "calibration"]


@pytest.mark.parametrize(
    ("metrics", "accepted"),
    [
        ({"macro_f1": 0.91, "false_safe_rate": 0.0, "violation_recall": 1.0, "near_f1": 0.92}, True),
        ({"macro_f1": 0.89, "false_safe_rate": 0.0, "violation_recall": 1.0, "near_f1": 0.92}, False),
        ({"macro_f1": 0.91, "false_safe_rate": 0.02, "violation_recall": 1.0, "near_f1": 0.92}, False),
    ],
)
def test_pf_mvp_gate_report(metrics: dict[str, float], accepted: bool) -> None:
    report = pf_mvp_gate_report(metrics)

    assert report["accepted"] is accepted
    assert report["thresholds"]["macro_f1"] == 0.90


def test_classification_metrics_exports_per_class_metrics() -> None:
    metrics = classification_metrics(
        ["SAFE", "NEAR", "NEAR", "VIOLATION"],
        ["SAFE", "NEAR", "VIOLATION", "VIOLATION"],
    )

    assert metrics["safe_f1"] == 1.0
    assert metrics["near_support"] == 2
    assert metrics["violation_recall"] == 1.0
    assert metrics["class_coverage_count"] == 3
    assert metrics["macro_f1_present_classes"] > metrics["macro_f1"]
    assert "infeasible_f1" in metrics


def test_write_search_iteration_report_and_plateau(tmp_path) -> None:
    import pandas as pd

    metrics = pd.DataFrame(
        [
            {
                "model_name": "GINE_MultiTask",
                "uses_message_passing": True,
                "macro_f1": 0.70,
                "near_f1": 0.75,
                "violation_recall": 0.98,
                "false_safe_rate": 0.02,
                "safety_weighted_score": 1.0,
            }
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "primary_class": "VIOLATION",
                "predicted_primary_class": "SAFE",
                "scenario_family": "boundary",
                "source_version": "v3",
            }
        ]
    )

    decision = write_search_iteration_report(
        tmp_path,
        iteration_id="iter_000",
        controlled_axis="architecture",
        run_config={"architecture": "GINE_MultiTask"},
        metrics=metrics,
        predictions=predictions,
        previous_best_macro_f1=0.69,
    )

    assert decision["accepted_change"] is True
    assert (tmp_path / "search_iterations" / "iter_000" / "decision_report.json").exists()
    assert (tmp_path / "search_iterations" / "iter_000" / "error_slices.csv").exists()
    history = pd.DataFrame({"macro_f1": [0.70, 0.701, 0.702, 0.703]})
    assert plateau_report(history, patience=2, min_delta=0.01)["plateau"] is True
