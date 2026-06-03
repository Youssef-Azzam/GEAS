from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromotionPolicy:
    max_false_safe_rate: float = 0.35
    final_approval_false_safe_rate: float = 0.05
    ultimate_min_macro_f1: float = 0.70
    ultimate_min_near_f1: float = 0.50
    ultimate_min_violation_recall: float = 0.90
    ultimate_min_binary_accuracy: float = 0.90
    required_split_strategy: str = "area_held_out"
    require_uq: bool = True
    require_ood: bool = True
    required_model_role: str = "primary_pf"


@dataclass(frozen=True)
class PromotionDecision:
    approved: bool
    reasons: tuple[str, ...]
    promotion_status: str
    final_approved: bool = False


def validate_model_promotion(manifest: Any, policy: PromotionPolicy | None = None) -> PromotionDecision:
    policy = policy or PromotionPolicy()
    raw = manifest.model_dump(mode="python") if hasattr(manifest, "model_dump") else dict(manifest)
    metrics = dict(raw.get("metrics") or {})
    calibration = dict(raw.get("calibration") or {})
    split_integrity = dict(raw.get("split_integrity") or {})
    reasons: list[str] = []
    hard_failure = False
    model_tier = str(raw.get("model_tier") or "").strip().lower()

    if model_tier == "proof":
        return PromotionDecision(
            approved=False,
            reasons=("proof_model_not_promotable",),
            promotion_status="candidate",
            final_approved=False,
        )
    if model_tier not in {"best_start", "ultimate"}:
        reasons.append("promotable_model_tier_required")
        hard_failure = True

    model_role = str(raw.get("model_role") or "").strip().lower()
    if model_role != policy.required_model_role:
        reasons.append("primary_pf_model_role_required")

    false_safe = _float_or_none(metrics.get("false_safe_rate"))
    if false_safe is None:
        reasons.append("false_safe_rate_required")
        hard_failure = True
    elif false_safe > policy.max_false_safe_rate:
        reasons.append("false_safe_rate_exceeds_threshold")

    split_strategy = str(
        split_integrity.get("strategy")
        or metrics.get("split_strategy")
        or raw.get("split_strategy")
        or ""
    ).strip().lower()
    if split_strategy != policy.required_split_strategy:
        reasons.append("area_held_out_split_required")
        hard_failure = True
    if split_integrity.get("leakage_detected") is True:
        reasons.append("leaky_split_report")
        hard_failure = True
    if split_integrity.get("passed") is False:
        reasons.append("split_integrity_not_passed")
        hard_failure = True

    uq_method = calibration.get("uq_method") or calibration.get("method")
    ood_method = calibration.get("ood_method") or raw.get("ood_method")
    if policy.require_uq and not uq_method:
        reasons.append("uq_calibration_required")
        hard_failure = True
    if policy.require_ood and not ood_method:
        reasons.append("ood_calibration_required")
        hard_failure = True

    if str(raw.get("adapter_kind") or "") == "mock":
        reasons.append("mock_adapter_cannot_be_promoted")
        hard_failure = True

    if model_tier == "ultimate":
        required_metrics = {
            "macro_f1": policy.ultimate_min_macro_f1,
            "near_f1": policy.ultimate_min_near_f1,
            "violation_recall": policy.ultimate_min_violation_recall,
            "binary_safe_non_safe_accuracy": policy.ultimate_min_binary_accuracy,
        }
        for metric_name, threshold in required_metrics.items():
            metric_value = _float_or_none(metrics.get(metric_name))
            if metric_value is None:
                reasons.append(f"{metric_name}_required")
                hard_failure = True
            elif metric_value < threshold:
                reasons.append(f"{metric_name}_below_ultimate_threshold")
        fallback_validation = dict(raw.get("opf_fallback_validation") or {})
        if fallback_validation.get("passed") is not True:
            reasons.append("opf_fallback_validation_required")
            hard_failure = True
        if not raw.get("promotion_report_uri") or not raw.get("promotion_report_hash"):
            reasons.append("ultimate_promotion_report_required")
            hard_failure = True

    unique_reasons = tuple(dict.fromkeys(reasons))
    approved = not unique_reasons
    final_approved = bool(
        approved
        and model_tier == "ultimate"
        and false_safe is not None
        and false_safe <= policy.final_approval_false_safe_rate
    )
    if approved:
        promotion_status = "approved" if final_approved else "provisional"
    elif hard_failure:
        promotion_status = "failed"
    else:
        promotion_status = "candidate"
    return PromotionDecision(
        approved=approved,
        reasons=unique_reasons,
        promotion_status=promotion_status,
        final_approved=final_approved,
    )


def _float_or_none(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed
