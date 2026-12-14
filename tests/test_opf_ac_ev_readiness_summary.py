from __future__ import annotations

import json

import pandas as pd

from scripts.summarize_opf_ac_ev_readiness import summarize_readiness


def test_readiness_summary_passes_staged_gate(tmp_path):
    (tmp_path / "opf_ac_report.json").write_text(
        json.dumps(
            {
                "row_count": 20,
                "valid_for_regression_count": 12,
                "failure_count_this_run": 0,
                "validation_pass": True,
                "status_distribution": {"solved": 12, "post_pf_infeasible": 8},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"runtime_seconds": [10.0, 20.0, 80.0]}).to_parquet(tmp_path / "opf_ac_solver_status.parquet", index=False)

    decision = summarize_readiness(tmp_path)

    assert decision["kaggle_ready"] is True
    assert decision["recommended_scenarios_per_worker"] == 40


def test_readiness_summary_blocks_no_controllable_ev_rows(tmp_path):
    (tmp_path / "opf_ac_report.json").write_text(
        json.dumps(
            {
                "row_count": 20,
                "valid_for_regression_count": 12,
                "failure_count_this_run": 0,
                "validation_pass": True,
                "status_distribution": {"solved": 12, "no_controllable_ev": 8},
            }
        ),
        encoding="utf-8",
    )

    decision = summarize_readiness(tmp_path)

    assert decision["kaggle_ready"] is False
    assert "no_controllable_ev" in decision["decision_reason"]
