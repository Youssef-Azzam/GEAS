from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from .schemas import FallbackAdvisoryResult, ProposalRequest


class OpfEvidenceFallbackEngine:
    """Read-only adapter over validated OPF/AC-PF scenario evidence.

    The adapter never runs a solver and never turns scenario-summary evidence
    into a new 48-step station schedule. It is a safe discovery/fallback
    contract for exact scenario matches.
    """

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        *,
        result_lookup: Callable[[ProposalRequest], FallbackAdvisoryResult | None] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.result_lookup = result_lookup

    def evaluate(self, proposal: ProposalRequest) -> FallbackAdvisoryResult:
        if self.result_lookup is not None:
            exact = self.result_lookup(proposal)
            if exact is not None:
                return exact
        scenario_id = str(proposal.metadata.get("scenario_id") or "")
        if not scenario_id:
            return self._unavailable(proposal, "missing_scenario_id")
        manifest = self._load()
        matches = [
            row for row in manifest.get("records", [])
            if str(row.get("pf_scenario_id") or "") == scenario_id
            and row.get("safe_for_dashboard_overlay") is True
        ]
        if not matches:
            return self._unavailable(proposal, "opf_evidence_not_mapped")
        if len(matches) > 1:
            return self._unavailable(proposal, "opf_evidence_ambiguous")
        row = matches[0]
        summary = dict(row.get("summary") or {})
        post_class = str(summary.get("post_control_primary_class_canonical") or "UNKNOWN").upper()
        feasible = (
            summary.get("solver_status_detail") == "solved"
            and summary.get("valid_for_regression") is True
            and summary.get("all48_complete") is True
            and post_class not in {"VIOLATION", "INFEASIBLE"}
        )
        actions = []
        unserved = _number(summary.get("total_unserved_ev_kwh"))
        if unserved and unserved > 0:
            actions.append("curtail_or_shift_unserved_energy")
        if post_class == "NEAR":
            actions.append("retain_cautious_margin")
        return FallbackAdvisoryResult(
            status="available",
            source_kind="physics_fallback",
            evidence_kind="opf_ac_pf_scenario_summary",
            proposal_id=proposal.proposal_id,
            scenario_id=scenario_id,
            opf_scenario_id=row.get("opf_scenario_id"),
            exact_proposal_match=False,
            feasible=feasible,
            allowed_kw=None,
            repair_actions=actions,
            voltage_min_pu=_number(summary.get("post_control_v_min_pu")),
            max_line_loading_percent=_number(summary.get("post_control_max_line_loading_percent")),
            max_trafo_loading_percent=_number(summary.get("post_control_max_trafo_loading_percent")),
            runtime_seconds=_number(summary.get("runtime_seconds")),
            solver_status=str(summary.get("solver_status_detail") or "") or None,
            ac_pf_validation_status=(
                "passed"
                if summary.get("valid_for_regression") is True
                and summary.get("all48_complete") is True
                else "unavailable"
            ),
            all48_complete=bool(summary.get("all48_complete")),
            energy_conservation_passed=(
                abs(_number(summary.get("energy_conservation_error_kwh")) or 0.0) <= 1e-6
            ),
            manifest_hash=row.get("artifact_hash"),
            reason_codes=["exact_validated_opf_scenario_evidence"],
            message=(
                "Exact validated OPF/AC-PF scenario evidence is available. "
                "Per-station allowed kW remains unavailable without a schedule-level fallback run."
            ),
            raw_summary=summary,
        )

    def _load(self) -> dict:
        if not self.manifest_path or not self.manifest_path.exists():
            return {"records": []}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def _unavailable(proposal: ProposalRequest, reason: str) -> FallbackAdvisoryResult:
        return FallbackAdvisoryResult(
            status="unavailable",
            source_kind="physics_fallback",
            evidence_kind="opf_ac_pf_scenario_summary",
            proposal_id=proposal.proposal_id,
            scenario_id=str(proposal.metadata.get("scenario_id") or "") or None,
            exact_proposal_match=False,
            feasible=None,
            allowed_kw=None,
            reason_codes=[reason],
            message="Validated exact OPF/AC-PF fallback evidence is unavailable for this proposal.",
        )


def _number(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None
