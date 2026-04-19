from __future__ import annotations

from collections import Counter

from .schemas import AuditRecord, MonitoringSummary


def monitoring_summary(records: list[AuditRecord]) -> MonitoringSummary:
    request_count = len(records)
    failure_count = sum(1 for record in records if record.error_taxonomy)
    success_count = request_count - failure_count
    verdicts = Counter(record.verdict or "FAILED" for record in records)
    ood_count = sum(1 for record in records if "severe_ood" in record.reason_codes)
    uncertainty_count = sum(1 for record in records if "high_uncertainty" in record.reason_codes)
    physics_count = sum(1 for record in records if "physics_gate_failed" in record.reason_codes)
    counter_count = sum(1 for record in records if record.counter_offer_status in {"rule_based", "opf_proxy", "opf_shift_label_backed"})
    denominator = max(request_count, 1)
    return MonitoringSummary(
        request_count=request_count,
        success_count=success_count,
        failure_count=failure_count,
        verdict_distribution=dict(verdicts),
        ood_rate=ood_count / denominator,
        high_uncertainty_rate=uncertainty_count / denominator,
        physics_failure_rate=physics_count / denominator,
        counter_offer_availability_rate=counter_count / denominator,
    )
