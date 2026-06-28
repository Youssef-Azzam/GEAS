from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest() -> dict:
    path = IMPLEMENTATION_ROOT / "validation" / "phase5" / "latest_snapshot.json"
    assert path.exists(), "Phase 5 latest snapshot pointer is missing."
    return json.loads(path.read_text(encoding="utf-8"))


def test_phase5_latest_snapshot_and_readiness_gates() -> None:
    meta = _latest()
    validation_root = Path(meta["validation_root"])
    assert validation_root.exists()
    assert meta["overall_status"] == "phase1_finalized_representative_hybrid_twin"
    assert meta["readiness_tier"] in {"engineering_ready", "research_ready"}

    gates = pd.read_parquet(validation_root / "readiness_gates.parquet")
    assert set(gates["readiness_gate"]) == {
        "minimum_production_ready",
        "engineering_ready",
        "research_ready",
    }
    assert set(gates["status"]) == {"pass"}


def test_phase5_validation_uncertainty_and_limitations_are_complete() -> None:
    validation_root = Path(_latest()["validation_root"])
    report = pd.read_parquet(validation_root / "phase5_validation_report.parquet")
    uncertainty = pd.read_parquet(validation_root / "uncertainty_registry.parquet")
    limitations = pd.read_parquet(validation_root / "model_limitations.parquet")
    final_status = pd.read_parquet(validation_root / "final_phase1_status.parquet")

    assert set(report["status"]) == {"pass"}
    assert set(report["validation_layer"]).issuperset({"raw", "canonical", "graph", "bridge", "topology", "scenario", "solver"})
    assert {"bridge_confidence", "public_ev_behavioural_prior", "synthetic_underground_cable_routes"}.issubset(
        set(uncertainty["uncertainty_id"])
    )
    assert len(limitations) >= 5
    assert int(final_status["scenario_count"].iloc[0]) >= 500
    assert "representative_hybrid_twin" in final_status["overall_status"].iloc[0]
