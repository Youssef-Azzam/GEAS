"""Evaluate Plan 4 model artifacts against tier-specific safety gates."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_METRICS = {
    "accuracy",
    "macro_f1",
    "near_f1",
    "violation_recall",
    "false_safe_rate",
    "binary_safe_non_safe_accuracy",
}
BEST_START_THRESHOLDS = {"false_safe_rate_max": 0.35}
ULTIMATE_THRESHOLDS = {
    "false_safe_rate_max": 0.05,
    "macro_f1_min": 0.70,
    "near_f1_min": 0.50,
    "violation_recall_min": 0.90,
    "binary_safe_non_safe_accuracy_min": 0.90,
}


def _finite_metric(metrics: dict[str, Any], name: str) -> float | None:
    try:
        value = float(metrics[name])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def evaluate(
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    *,
    model_tier: str | None = None,
) -> dict[str, Any]:
    tier = model_tier or str(manifest.get("model_tier") or "unclassified")
    missing = sorted(name for name in REQUIRED_METRICS if _finite_metric(metrics, name) is None)
    reasons = [f"{name}_required" for name in missing]
    split = dict(manifest.get("split_integrity") or {})
    if split.get("strategy") != "area_held_out":
        reasons.append("area_held_out_split_required")
    if split.get("passed") is not True or split.get("leakage_detected") is True:
        reasons.append("split_integrity_failed")
    calibration = dict(manifest.get("calibration") or {})
    if not calibration.get("uq_method"):
        reasons.append("uq_calibration_required")
    if not (calibration.get("ood_method") or manifest.get("ood_method")):
        reasons.append("ood_calibration_required")

    thresholds: dict[str, float] = {}
    if tier == "proof":
        reasons.append("proof_model_not_promotable")
        status = "proof_evidence_complete" if not missing else "incomplete"
        promotable = False
    elif tier == "best_start":
        thresholds = dict(BEST_START_THRESHOLDS)
        false_safe = _finite_metric(metrics, "false_safe_rate")
        if false_safe is not None and false_safe > thresholds["false_safe_rate_max"]:
            reasons.append("false_safe_rate_exceeds_best_start_threshold")
        promotable = not reasons
        status = "best_start_ready" if promotable else "candidate"
    elif tier == "ultimate":
        thresholds = dict(ULTIMATE_THRESHOLDS)
        comparisons = {
            "false_safe_rate": ("max", thresholds["false_safe_rate_max"]),
            "macro_f1": ("min", thresholds["macro_f1_min"]),
            "near_f1": ("min", thresholds["near_f1_min"]),
            "violation_recall": ("min", thresholds["violation_recall_min"]),
            "binary_safe_non_safe_accuracy": ("min", thresholds["binary_safe_non_safe_accuracy_min"]),
        }
        for metric_name, (direction, threshold) in comparisons.items():
            value = _finite_metric(metrics, metric_name)
            if value is None:
                continue
            if direction == "min" and value < threshold:
                reasons.append(f"{metric_name}_below_ultimate_threshold")
            if direction == "max" and value > threshold:
                reasons.append(f"{metric_name}_exceeds_ultimate_threshold")
        if dict(manifest.get("opf_fallback_validation") or {}).get("passed") is not True:
            reasons.append("opf_fallback_validation_required")
        if not manifest.get("promotion_report_uri") or not manifest.get("promotion_report_hash"):
            reasons.append("ultimate_promotion_report_required")
        promotable = not reasons
        status = "ultimate_ready" if promotable else "candidate"
    else:
        reasons.append("recognized_model_tier_required")
        promotable = False
        status = "incomplete"

    return {
        "schema_version": "final_twin.final_model_evaluation.v1",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": manifest.get("model_id"),
        "model_tier": tier,
        "status": status,
        "safe_to_submit_for_promotion": promotable,
        "missing_metrics": missing,
        "reasons": list(dict.fromkeys(reasons)),
        "thresholds": thresholds,
        "metrics": metrics,
        "split_integrity": split,
    }


def render_report(result: dict[str, Any]) -> str:
    metrics = result.get("metrics") or {}
    lines = [
        f"# Model Promotion Evaluation: {result.get('model_id') or 'unknown'}",
        "",
        f"- Evaluated: `{result.get('evaluated_at')}`",
        f"- Tier: `{result.get('model_tier')}`",
        f"- Status: **{result.get('status')}**",
        f"- Safe to submit for promotion: `{result.get('safe_to_submit_for_promotion')}`",
        "",
        "## Safety Metrics",
        "",
    ]
    for name in sorted(REQUIRED_METRICS):
        lines.append(f"- `{name}`: `{metrics.get(name)}`")
    lines.extend(["", "## Gate Reasons", ""])
    reasons = result.get("reasons") or []
    lines.extend(f"- `{reason}`" for reason in reasons) if reasons else lines.append("- none")
    lines.extend(
        [
            "",
            "## Truth Boundary",
            "",
            "A proof or CPU-smoke result is evidence that the pipeline executes. It is not an ultimate promoted advisory model.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tier", choices=["proof", "best_start", "ultimate"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report-output", type=Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = evaluate(metrics, manifest, model_tier=args.tier)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["safe_to_submit_for_promotion"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
