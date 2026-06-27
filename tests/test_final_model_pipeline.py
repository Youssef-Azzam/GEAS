from __future__ import annotations

import json
from pathlib import Path

from scripts.build_final_model_training_views import area_split, build, write_outputs
from scripts.evaluate_final_advisory_surrogate import evaluate
from scripts.promote_advisory_model import package_model
from scripts.train_final_advisory_surrogate import ModelCandidateFactory


def _policy_record(
    scenario_id: str,
    area_id: str,
    *,
    family_type: str = "production",
    primary_class: str = "SAFE",
    coverage_status: str = "support_backed",
    dashboard_primary: bool = True,
) -> dict:
    return {
        "scenario_id": scenario_id,
        "secondary_area_id": area_id,
        "region_key": area_id.replace(":", "_"),
        "scenario_family": f"{family_type}_case",
        "family_type": family_type,
        "primary_class": primary_class,
        "coverage_status": coverage_status,
        "scenario_truth_status": "solved_pf",
        "dashboard_primary": dashboard_primary,
        "live_advisory_ready": primary_class != "SAFE",
        "opf_bridge_candidate": False,
        "v_min_pu": 0.94 if primary_class == "VIOLATION" else 0.99,
        "max_loading_percent": 110.0 if primary_class == "VIOLATION" else 70.0,
        "stress_max": 20.0 if primary_class != "SAFE" else 0.0,
        "ev_station_count": 2,
    }


def test_training_views_are_area_held_out_and_emit_explicit_artifacts(tmp_path: Path) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "records": [
                    _policy_record("production-safe", "area-a"),
                    _policy_record("boundary-near", "area-b", family_type="boundary", primary_class="NEAR"),
                    _policy_record("boundary-violation", "area-c", family_type="boundary", primary_class="VIOLATION"),
                    _policy_record(
                        "summary-only",
                        "area-d",
                        coverage_status="summary_only",
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    output = build(policy)
    write_outputs(output, tmp_path / "report.json", tmp_path / "combined.csv", tmp_path / "views")

    assert output["leakage_detected"] is False
    assert output["summary"]["scenario_count"] == 3
    assert output["validation"]["excluded_counts"]["training_payload_unavailable"] == 1
    assert output["summary"]["view_counts"]["production_proxy_clean"] == 1
    assert output["summary"]["view_counts"]["boundary_near_boost"] == 2
    assert set(output["view_artifacts"]) == {
        "production_proxy_clean",
        "stress_training_clean",
        "boundary_near_boost",
        "deployment_screening_combined",
    }
    assert area_split("area-a") == area_split("area-a")


def test_candidate_factory_distinguishes_all_required_model_families() -> None:
    assert set(ModelCandidateFactory.names()) == {"margin_first", "circuit_gnn", "edge_mpnn", "temporal"}
    assert ModelCandidateFactory.create("temporal").runtime_compatible is True
    assert ModelCandidateFactory.create("circuit_gnn").model_tier == "proof"


def test_tier_evaluation_distinguishes_proof_best_start_and_ultimate() -> None:
    metrics = {
        "accuracy": 0.92,
        "macro_f1": 0.75,
        "near_f1": 0.60,
        "violation_recall": 0.95,
        "false_safe_rate": 0.04,
        "binary_safe_non_safe_accuracy": 0.96,
    }
    base_manifest = {
        "model_id": "candidate",
        "calibration": {"uq_method": "split_conformal", "ood_method": "embedding_distance"},
        "split_integrity": {"strategy": "area_held_out", "passed": True, "leakage_detected": False},
    }

    proof = evaluate(metrics, {**base_manifest, "model_tier": "proof"})
    best_start = evaluate(metrics, {**base_manifest, "model_tier": "best_start"})
    ultimate_missing_report = evaluate(
        metrics,
        {
            **base_manifest,
            "model_tier": "ultimate",
            "opf_fallback_validation": {"passed": True},
        },
    )
    ultimate_ready = evaluate(
        metrics,
        {
            **base_manifest,
            "model_tier": "ultimate",
            "opf_fallback_validation": {"passed": True},
            "promotion_report_uri": "report.md",
            "promotion_report_hash": "sha256:" + "0" * 64,
        },
    )

    assert proof["safe_to_submit_for_promotion"] is False
    assert best_start["status"] == "best_start_ready"
    assert ultimate_missing_report["safe_to_submit_for_promotion"] is False
    assert "ultimate_promotion_report_required" in ultimate_missing_report["reasons"]
    assert ultimate_ready["status"] == "ultimate_ready"


def test_evidence_only_proof_model_can_be_packaged_but_not_activated(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    manifest = source / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "circuit_gnn_h96_l4_proof",
                "adapter_kind": "evidence_only",
                "acceptance_status": "unaccepted",
                "model_role": "primary_pf",
                "promotion_status": "candidate",
                "model_tier": "proof",
                "metrics": {"false_safe_rate": 0.0},
                "limitations": ["proof only"],
            }
        ),
        encoding="utf-8",
    )

    result = package_model(manifest, tmp_path / "registry")

    assert result["promotion_status"] == "candidate"
    assert result["activated"] is False
    assert Path(result["packaged_manifest"]).exists()
