from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels import (
    run_opf_ac_ev_labels,
)
from scripts.serve_pf_surrogate_dashboard import AreaCache, DEFAULT_ACTIVE_POLICY, _safe_key

from .audit_log import hash_payload
from .config import AdvisorySettings
from .schemas import CounterOfferPayload, FallbackAdvisoryResult, ProposalRequest


class OpfAdapterError(RuntimeError):
    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class PreparedOpfProposal:
    job_root: Path
    topology_root: Path
    scenario_root: Path
    pf_label_root: Path
    solver_output_root: Path
    scenario_id: str
    baseline_scenario_id: str
    node_id: str
    input_hash: str


class OpfProposalAdapter:
    """Maps an exact selected-station proposal into an isolated OPF scenario."""

    def __init__(self, settings: AdvisorySettings) -> None:
        self.settings = settings

    def run(
        self,
        job_id: str,
        proposal: ProposalRequest,
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> FallbackAdvisoryResult:
        started = time.perf_counter()
        if progress_callback is not None:
            progress_callback("preparing_isolated_scenario")
        prepared = self.prepare(job_id, proposal)
        try:
            if progress_callback is not None:
                progress_callback("solving_all48_opf")
            run_opf_ac_ev_labels(
                prepared.topology_root,
                prepared.scenario_root,
                prepared.pf_label_root,
                prepared.solver_output_root,
                engine="all48_radial_branch_flow_socp",
                max_scenarios=1,
                solver_timeout_seconds=self.settings.fallback_solver_timeout_seconds,
                max_runtime_per_scenario=self.settings.fallback_job_timeout_seconds,
                max_failures_before_abort=1,
                resume_if_output_exists=False,
                batch_size_scenarios=1,
                write_post_pf_details=True,
                radialization_mode="auto_spanning_tree",
                only_area_ids=[proposal.area_id],
                scenario_ids=[prepared.scenario_id],
            )
            if progress_callback is not None:
                progress_callback("validating_ac_pf_and_artifacts")
            result = self.result_from_outputs(
                proposal=proposal,
                job_id=job_id,
                prepared=prepared,
                runtime_seconds=time.perf_counter() - started,
            )
        except OpfAdapterError:
            raise
        except TimeoutError as exc:
            raise OpfAdapterError("fallback_solver_timeout", str(exc)) from exc
        except Exception as exc:
            reason = _classify_solver_error(exc)
            raise OpfAdapterError(reason, f"{type(exc).__name__}: {exc}") from exc
        return result

    def prepare(self, job_id: str, proposal: ProposalRequest) -> PreparedOpfProposal:
        policy_path = Path(self.settings.fallback_policy_path or DEFAULT_ACTIVE_POLICY)
        if not policy_path.exists():
            raise OpfAdapterError("fallback_policy_missing", f"Area source policy is missing: {policy_path}")
        cache = AreaCache(policy_path, max_areas=1)
        region_key = str(proposal.metadata.get("region_key") or _safe_key(proposal.area_id))
        try:
            bundle = cache.get_area_bundle(region_key)
        except Exception as exc:
            raise OpfAdapterError("fallback_area_unavailable", str(exc)) from exc
        if bundle.get("static_only"):
            raise OpfAdapterError(
                "fallback_requires_support_backed_scenario",
                "Static topology is insufficient for an on-demand OPF fallback.",
            )

        baseline_scenario_id = str(
            proposal.metadata.get("scenario_id")
            or proposal.metadata.get("requested_scenario_id")
            or ""
        )
        if not baseline_scenario_id:
            raise OpfAdapterError("missing_scenario_id", "Fallback proposal requires an exact scenario_id.")
        node_ids = {
            str(step.node_id)
            for step in proposal.submitted_schedule
            if step.node_id is not None and str(step.node_id).strip()
        }
        metadata_node = proposal.metadata.get("pcc_bus_id")
        if metadata_node:
            node_ids.add(str(metadata_node))
        if len(node_ids) != 1:
            raise OpfAdapterError(
                "fallback_station_terminal_mapping_ambiguous",
                "Exactly one proven station/PCC node_id is required.",
            )
        node_id = next(iter(node_ids))
        topology_nodes = bundle["topology"].get("electrical_nodes", pd.DataFrame())
        if not _node_exists(topology_nodes, node_id):
            raise OpfAdapterError(
                "fallback_station_terminal_not_in_topology",
                f"Selected station/PCC node is not present in the area topology: {node_id}",
            )

        manifest = bundle["scenarios"].get("scenario_manifest", pd.DataFrame()).copy()
        injections = bundle["scenarios"].get("injection_timeseries", pd.DataFrame()).copy()
        scenario_rows = manifest[manifest["scenario_id"].astype(str).eq(baseline_scenario_id)].copy()
        scenario_injections = injections[injections["scenario_id"].astype(str).eq(baseline_scenario_id)].copy()
        if scenario_rows.empty:
            raise OpfAdapterError(
                "fallback_baseline_scenario_missing",
                "Selected scenario is absent from the support-backed scenario manifest.",
            )
        if scenario_injections.empty:
            raise OpfAdapterError(
                "fallback_baseline_injections_missing",
                "Selected scenario has no support-backed injection timeline.",
            )

        proposal_hash = hash_payload(proposal.model_dump(mode="json"))
        fallback_scenario_id = f"opf_fallback::{proposal_hash[:24]}"
        scenario_rows.loc[:, "scenario_id"] = fallback_scenario_id
        if "graph_id" in scenario_rows:
            scenario_rows.loc[:, "graph_id"] = fallback_scenario_id
        if "scenario_family" in scenario_rows:
            scenario_rows.loc[:, "scenario_family"] = "runtime_opf_fallback_exact_proposal"

        isolated_injections = _build_isolated_injections(
            scenario_injections,
            proposal,
            node_id=node_id,
            fallback_scenario_id=fallback_scenario_id,
        )
        pf_labels, per_step = _clone_pf_selection_rows(
            bundle,
            baseline_scenario_id=baseline_scenario_id,
            fallback_scenario_id=fallback_scenario_id,
        )

        job_root = Path(self.settings.fallback_output_root) / job_id
        scenario_root = job_root / "scenario_input"
        pf_label_root = job_root / "pf_input"
        solver_output_root = job_root / "opf_output"
        scenario_root.mkdir(parents=True, exist_ok=True)
        pf_label_root.mkdir(parents=True, exist_ok=True)
        solver_output_root.mkdir(parents=True, exist_ok=True)
        scenario_rows.to_parquet(scenario_root / "scenario_manifest.parquet", index=False)
        isolated_injections.to_parquet(scenario_root / "injection_timeseries.parquet", index=False)
        pf_labels.to_parquet(pf_label_root / "labels.parquet", index=False)
        per_step.to_parquet(pf_label_root / "per_step_summary.parquet", index=False)
        input_manifest = {
            "schema_version": "final_twin.opf_fallback_input.v1",
            "job_id": job_id,
            "proposal_hash": proposal_hash,
            "proposal": proposal.model_dump(mode="json"),
            "baseline_scenario_id": baseline_scenario_id,
            "fallback_scenario_id": fallback_scenario_id,
            "secondary_area_id": proposal.area_id,
            "region_key": region_key,
            "node_id": node_id,
            "topology_source_hash": _path_fingerprint(Path(bundle["topology_root"])),
            "scenario_source_hash": _path_fingerprint(Path(bundle["scenario_root"])),
            "truth_boundary": "Raw V3 inputs are read-only; this isolated scenario root is job-local.",
        }
        input_hash = f"sha256:{hashlib.sha256(_canonical_bytes(input_manifest)).hexdigest()}"
        input_manifest["input_hash"] = input_hash
        (job_root / "input_manifest.json").write_text(
            json.dumps(input_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return PreparedOpfProposal(
            job_root=job_root,
            topology_root=Path(bundle["topology_root"]),
            scenario_root=scenario_root,
            pf_label_root=pf_label_root,
            solver_output_root=solver_output_root,
            scenario_id=fallback_scenario_id,
            baseline_scenario_id=baseline_scenario_id,
            node_id=node_id,
            input_hash=input_hash,
        )

    def result_from_outputs(
        self,
        *,
        proposal: ProposalRequest,
        job_id: str,
        prepared: PreparedOpfProposal,
        runtime_seconds: float,
    ) -> FallbackAdvisoryResult:
        schedule = _read_required(prepared.solver_output_root / "opf_ac_schedule_labels.parquet")
        terminal = _read_required(prepared.solver_output_root / "opf_ac_terminal_labels.parquet")
        constraints = _read_required(prepared.solver_output_root / "opf_ac_constraint_labels.parquet")
        schedule = schedule[schedule["scenario_id"].astype(str).eq(prepared.scenario_id)].drop_duplicates()
        terminal = terminal[terminal["scenario_id"].astype(str).eq(prepared.scenario_id)].drop_duplicates()
        constraints = constraints[constraints["scenario_id"].astype(str).eq(prepared.scenario_id)].drop_duplicates()
        if schedule.empty:
            raise OpfAdapterError("fallback_solver_result_missing", "OPF schedule result is missing.")
        if _conflicting_summary(schedule):
            raise OpfAdapterError("fallback_conflicting_solver_results", "Conflicting OPF schedule rows were produced.")
        summary = schedule.iloc[0].to_dict()
        selected_terminal = terminal[terminal["controllable_terminal_id"].astype(str).eq(prepared.node_id)].copy()
        if selected_terminal.empty:
            raise OpfAdapterError(
                "fallback_station_terminal_result_missing",
                "Solver output does not contain the exact selected station/PCC terminal.",
            )
        selected_terminal = _dedupe_time_rows(selected_terminal, "fallback_conflicting_terminal_results")
        constraints = _dedupe_time_rows(constraints, "fallback_conflicting_constraint_results")
        expected = set(range(48))
        terminal_steps = set(pd.to_numeric(selected_terminal["time_index"], errors="coerce").dropna().astype(int))
        constraint_steps = set(pd.to_numeric(constraints["time_index"], errors="coerce").dropna().astype(int))
        all48 = terminal_steps == expected and constraint_steps == expected and bool(summary.get("all48_complete"))
        converged = all(constraints["post_control_pf_converged"].fillna(False).astype(bool))
        voltage_ok = _boolean_column_passes(constraints, "voltage_constraints_satisfied")
        thermal_ok = all(
            _boolean_column_passes(constraints, name)
            for name in ("thermal_constraints_satisfied", "line_constraints_satisfied", "trafo_constraints_satisfied")
        )
        energy_error = _number(summary.get("energy_conservation_error_kwh"))
        reference_energy_kwh = abs(
            _number(summary.get("total_original_ev_kwh"))
            or float(proposal.requested_energy_kwh)
        )
        energy_tolerance_kwh = max(1e-3, reference_energy_kwh * 1e-6)
        energy_ok = energy_error is not None and abs(energy_error) <= energy_tolerance_kwh
        solved = str(summary.get("solver_status_detail") or "") == "solved"
        regression_valid = summary.get("valid_for_regression") is True
        validation_passed = all48 and converged and energy_ok and solved and regression_valid
        feasible = validation_passed and voltage_ok and thermal_ok

        selected_terminal = selected_terminal.sort_values("time_index")
        constraints = constraints.sort_values("time_index")
        optimized = [
            float(value)
            for value in pd.to_numeric(selected_terminal["optimized_ev_p_kw"], errors="coerce").fillna(0.0)
        ]
        voltage_series = _numeric_series(constraints, "post_control_v_min_pu")
        line_series = _numeric_series(constraints, "post_control_max_line_loading_percent")
        trafo_series = _numeric_series(constraints, "post_control_max_trafo_loading_percent")
        original_kwh = float(proposal.requested_energy_kwh)
        served_kwh = _number(summary.get("total_served_ev_kwh"))
        unserved_kwh = _number(summary.get("total_unserved_ev_kwh"))
        served_kwh = max(0.0, original_kwh - (unserved_kwh or 0.0)) if served_kwh is None else served_kwh
        unserved_kwh = max(0.0, original_kwh - served_kwh) if unserved_kwh is None else unserved_kwh
        counter_offer = CounterOfferPayload(
            recommended_max_ev_kw_by_time=optimized,
            original_kwh=original_kwh,
            served_kwh=max(0.0, served_kwh),
            deferred_kwh=0.0,
            curtailed_kwh=max(0.0, unserved_kwh),
            served_fraction=1.0 if original_kwh == 0 else max(0.0, min(1.0, served_kwh / original_kwh)),
            binding_constraints=[] if feasible else ["opf_ac_pf_constraints"],
            energy_conservation_passed=energy_ok,
            gate_agreement=feasible,
            requires_reevaluation=False,
            counter_offer_status="opf_proxy",
            reason_codes=["exact_validated_opf_proposal"] if validation_passed else ["opf_ac_pf_validation_failed"],
        )
        artifact_hash = _output_artifact_hash(prepared.solver_output_root)
        result_payload = {
            "job_id": job_id,
            "proposal_hash": hash_payload(proposal.model_dump(mode="json")),
            "input_hash": prepared.input_hash,
            "artifact_hash": artifact_hash,
            "scenario_id": prepared.scenario_id,
            "baseline_scenario_id": prepared.baseline_scenario_id,
            "node_id": prepared.node_id,
            "solver_status": "solved" if solved else str(summary.get("solver_status_detail") or "failed"),
            "ac_pf_validation_status": "passed" if validation_passed else "failed",
            "all48_complete": all48,
            "energy_conservation_passed": energy_ok,
            "feasible": feasible,
            "runtime_seconds": runtime_seconds,
        }
        manifest_hash = f"sha256:{hashlib.sha256(_canonical_bytes(result_payload)).hexdigest()}"
        result_payload["manifest_hash"] = manifest_hash
        (prepared.job_root / "fallback_result_manifest.json").write_text(
            json.dumps(result_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return FallbackAdvisoryResult(
            status="complete" if validation_passed else "failed",
            evidence_kind="opf_ac_pf_exact_proposal",
            proposal_id=proposal.proposal_id,
            job_id=job_id,
            scenario_id=prepared.baseline_scenario_id,
            opf_scenario_id=prepared.scenario_id,
            exact_proposal_match=True,
            feasible=feasible,
            allowed_kw=max(optimized, default=0.0),
            counter_offer=counter_offer,
            repair_actions=[] if feasible else ["apply_validated_opf_schedule_or_reduce_request"],
            voltage_min_pu=min((value for value in voltage_series if value is not None), default=None),
            max_line_loading_percent=max((value for value in line_series if value is not None), default=None),
            max_trafo_loading_percent=max((value for value in trafo_series if value is not None), default=None),
            voltage_series=voltage_series,
            line_loading_series=line_series,
            trafo_loading_series=trafo_series,
            solver_status="solved" if solved else str(summary.get("solver_status_detail") or "failed"),
            ac_pf_validation_status="passed" if validation_passed else "failed",
            all48_complete=all48,
            energy_conservation_passed=energy_ok,
            requested_energy_kwh=original_kwh,
            served_energy_kwh=served_kwh,
            deferred_energy_kwh=0.0,
            curtailed_energy_kwh=unserved_kwh,
            runtime_seconds=runtime_seconds,
            input_hash=prepared.input_hash,
            artifact_hash=artifact_hash,
            manifest_hash=manifest_hash,
            reason_codes=(
                ["exact_validated_opf_proposal"]
                if validation_passed
                else ["opf_ac_pf_validation_failed"]
            ),
            message=(
                "Exact proposal-hash OPF schedule passed nonlinear all-48 AC-PF validation."
                if validation_passed
                else "OPF solve completed but failed the exact all-48 AC-PF acceptance contract."
            ),
            raw_summary={key: _json_value(value) for key, value in summary.items()},
        )


def _build_isolated_injections(
    baseline: pd.DataFrame,
    proposal: ProposalRequest,
    *,
    node_id: str,
    fallback_scenario_id: str,
) -> pd.DataFrame:
    frame = baseline.copy()
    if "controllable" not in frame.columns:
        frame["controllable"] = False
    node_column = next(
        (
            name
            for name in ("electrical_node_id", "synthetic_bus_id", "simbench_node_id", "pcc_bus_id")
            if name in frame.columns
        ),
        None,
    )
    if node_column is None:
        raise OpfAdapterError("fallback_injection_node_column_missing", "Injection table has no electrical node key.")
    injection_type = frame.get("injection_type", pd.Series("", index=frame.index)).astype(str).str.lower()
    exact_node = frame[node_column].astype(str).eq(node_id)
    controllable = frame.get("controllable", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    replace_mask = exact_node & controllable & injection_type.str.contains("ev", regex=False)
    frame = frame.loc[~replace_mask].copy()
    frame.loc[:, "scenario_id"] = fallback_scenario_id
    if "graph_id" in frame:
        frame.loc[:, "graph_id"] = fallback_scenario_id

    template = baseline.loc[exact_node].iloc[0].to_dict() if bool(exact_node.any()) else baseline.iloc[0].to_dict()
    schedule_rows: list[dict[str, Any]] = []
    for step in sorted(proposal.submitted_schedule, key=lambda item: item.step):
        row = {column: template.get(column) for column in baseline.columns}
        row["scenario_id"] = fallback_scenario_id
        if "graph_id" in row:
            row["graph_id"] = fallback_scenario_id
        for column in ("step", "time_index"):
            if column in row:
                row[column] = step.step
        for column in ("p_kw", "active_power_kw"):
            if column in row:
                row[column] = float(step.ev_kw)
        for column in ("q_kvar", "reactive_power_kvar"):
            if column in row:
                row[column] = float(step.ev_kw) * 0.2
        for column in ("electrical_node_id", "synthetic_bus_id", "simbench_node_id", "pcc_bus_id"):
            if column in row:
                row[column] = node_id
        if "asset_id" in row:
            row["asset_id"] = step.station_id or proposal.metadata.get("station_id")
        if "injection_type" in row:
            row["injection_type"] = "runtime_opf_fallback_ev"
        row["controllable"] = True
        if "synthetic_ev_session" in row:
            row["synthetic_ev_session"] = True
        if "profile_source" in row:
            row["profile_source"] = "runtime_exact_proposal"
        schedule_rows.append(row)
    return pd.concat([frame, pd.DataFrame(schedule_rows, columns=frame.columns)], ignore_index=True)


def _clone_pf_selection_rows(
    bundle: dict[str, Any],
    *,
    baseline_scenario_id: str,
    fallback_scenario_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = bundle.get("labels", pd.DataFrame())
    per_step = bundle.get("per_step", pd.DataFrame())
    selected_labels = labels[labels["scenario_id"].astype(str).eq(baseline_scenario_id)].copy()
    selected_steps = per_step[per_step["scenario_id"].astype(str).eq(baseline_scenario_id)].copy()
    if selected_labels.empty or selected_steps.empty:
        raise OpfAdapterError(
            "fallback_baseline_pf_labels_missing",
            "Baseline scenario PF summary/per-step labels are required for exact fallback selection.",
        )
    selected_labels.loc[:, "scenario_id"] = fallback_scenario_id
    selected_steps.loc[:, "scenario_id"] = fallback_scenario_id
    for frame in (selected_labels, selected_steps):
        if "graph_id" in frame:
            frame.loc[:, "graph_id"] = fallback_scenario_id
    return selected_labels, selected_steps


def _node_exists(nodes: pd.DataFrame, node_id: str) -> bool:
    for column in ("electrical_node_id", "synthetic_bus_id", "node_id", "simbench_node_id"):
        if column in nodes and nodes[column].astype(str).eq(node_id).any():
            return True
    return False


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise OpfAdapterError("fallback_solver_result_missing", f"Required solver artifact is missing: {path.name}")
    return pd.read_parquet(path)


def _dedupe_time_rows(frame: pd.DataFrame, reason_code: str) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, group in frame.groupby("time_index", sort=True):
        comparable = group.drop(columns=[name for name in ("source_root_id", "source_zip_hf_path") if name in group])
        if len(comparable.drop_duplicates()) > 1:
            raise OpfAdapterError(reason_code, f"Conflicting solver rows at time_index={group.iloc[0]['time_index']}")
        rows.append(group.iloc[0])
    return pd.DataFrame(rows, columns=frame.columns)


def _conflicting_summary(frame: pd.DataFrame) -> bool:
    ignored = [name for name in ("source_root_id", "source_zip_hf_path") if name in frame]
    return len(frame.drop(columns=ignored).drop_duplicates()) > 1


def _boolean_column_passes(frame: pd.DataFrame, name: str) -> bool:
    if name not in frame:
        return True
    values = frame[name].dropna()
    return values.empty or bool(values.astype(bool).all())


def _numeric_series(frame: pd.DataFrame, name: str) -> list[float | None]:
    values = pd.to_numeric(frame.get(name), errors="coerce")
    return [None if pd.isna(value) else float(value) for value in values]


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _json_value(value: Any) -> Any:
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    return value


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_value).encode("utf-8")


def _path_fingerprint(path: Path) -> str:
    rows = []
    if path.is_file():
        rows.append((path.name, path.stat().st_size, path.stat().st_mtime_ns))
    elif path.exists():
        for item in sorted(path.glob("*")):
            if item.is_file():
                rows.append((item.name, item.stat().st_size, item.stat().st_mtime_ns))
    return f"sha256:{hashlib.sha256(_canonical_bytes(rows)).hexdigest()}"


def _output_artifact_hash(root: Path) -> str:
    hashes = []
    for name in (
        "opf_ac_schedule_labels.parquet",
        "opf_ac_terminal_labels.parquet",
        "opf_ac_constraint_labels.parquet",
        "opf_ac_solver_status.parquet",
        "opf_ac_validation_report.json",
    ):
        path = root / name
        if path.exists() and path.is_file():
            hashes.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
    if not hashes:
        raise OpfAdapterError("fallback_solver_artifacts_missing", "No OPF/AC-PF result artifacts were produced.")
    return f"sha256:{hashlib.sha256(_canonical_bytes(hashes)).hexdigest()}"


def _classify_solver_error(exc: Exception) -> str:
    text = str(exc).lower()
    if "timeout" in text:
        return "fallback_solver_timeout"
    if "topology" in text or "node" in text or "radial" in text:
        return "fallback_invalid_topology"
    if "converg" in text or "post_pf" in text:
        return "fallback_ac_pf_nonconvergence"
    if "cvxpy" in text or "clarabel" in text or "scs" in text:
        return "fallback_solver_unavailable"
    return "fallback_solver_failed"
