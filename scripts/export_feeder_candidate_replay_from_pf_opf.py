"""Build EV-side feeder candidate replay from DigitalTwin PF/OPF artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grid_advisory.contracts import GridAdvisoryResponse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeder-rl-data-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--artifact-index", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--target-candidate-rows", type=int, default=100_000)
    parser.add_argument("--fallback-area-reuse", default="true", choices=["true", "false"])
    parser.add_argument("--max-artifacts", type=int, default=0)
    parser.add_argument("--fail-if-all-adapter-proxy", action="store_true", default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.feeder_rl_data_dir.resolve()
    artifact_index_path = args.artifact_index or data_dir / "pf_opf_artifact_index.parquet"
    output_path = args.output_path or data_dir / "feeder_grid_advisory_replay.parquet"
    actions = _read_frame(data_dir / "feeder_ev_action_catalog")
    artifacts = _read_frame(artifact_index_path)
    artifacts = artifacts[(artifacts["has_labels"].fillna(False)) | (artifacts["has_per_step_summary"].fillna(False))]
    artifacts = artifacts.sort_values(
        by=["has_opf_proxy", "scenario_count", "area_count"],
        ascending=[False, False, False],
    )
    if args.max_artifacts and args.max_artifacts > 0:
        artifacts = artifacts.head(args.max_artifacts)
    if artifacts.empty:
        raise RuntimeError(f"No usable PF/OPF artifacts found in {artifact_index_path}.")

    rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    fallback_area = str(args.fallback_area_reuse).lower() == "true"
    artifact_records = artifacts.to_dict(orient="records")
    artifact_count = len(artifact_records)
    for artifact_index, artifact in enumerate(artifact_records):
        if len(rows) >= args.target_candidate_rows:
            break
        artifacts_remaining = max(artifact_count - artifact_index, 1)
        per_artifact_target = max(
            int((args.target_candidate_rows - len(rows) + artifacts_remaining - 1) // artifacts_remaining),
            min(len(actions) * 4, args.target_candidate_rows),
        )
        labels = _read_artifact_table(artifact, "labels")
        per_step = _read_artifact_table(artifact, "per_step_summary")
        pf_node = _read_artifact_table(artifact, "pf_node_labels")
        opf = _read_artifact_table(artifact, "opf_proxy")
        if labels.empty and per_step.empty:
            continue
        artifact_rows, artifact_queue = _rows_for_artifact(
            artifact=artifact,
            actions=actions,
            labels=labels,
            per_step=per_step,
            pf_node=pf_node,
            opf=opf,
            target_remaining=max(per_artifact_target, 0),
            fallback_area=fallback_area,
        )
        rows.extend(artifact_rows)
        queue_rows.extend(artifact_queue)

    replay = pd.DataFrame(rows)
    if replay.empty:
        raise RuntimeError("Candidate replay bridge produced no rows.")
    replay = replay.head(max(args.target_candidate_rows, 1)).reset_index(drop=True)
    _validate_replay(replay, fail_if_all_adapter_proxy=args.fail_if_all_adapter_proxy)
    _write_frame(replay, output_path)
    queue = pd.DataFrame(queue_rows).drop_duplicates() if queue_rows else pd.DataFrame()
    _write_frame(queue, data_dir / "pf_opf_candidate_generation_queue.parquet")
    _write_model_card(data_dir, replay=replay, artifact_count=len(artifacts))
    _write_quality_report(data_dir, replay=replay, queue=queue, artifact_count=len(artifacts))

    print("exported_feeder_candidate_replay_from_pf_opf")
    print(f"feeder_rl_data_dir: {data_dir}")
    print(f"artifact_index: {artifact_index_path}")
    print(f"output_path: {output_path}")
    print(f"candidate_replay_rows: {len(replay)}")
    print(f"label_source_kind_counts: {replay['label_source_kind'].value_counts().to_dict()}")
    print(f"physical_truth_level_counts: {replay['physical_truth_level'].value_counts().to_dict()}")
    print(f"queue_rows: {len(queue)}")
    return 0


def _rows_for_artifact(
    *,
    artifact: dict[str, Any],
    actions: pd.DataFrame,
    labels: pd.DataFrame,
    per_step: pd.DataFrame,
    pf_node: pd.DataFrame,
    opf: pd.DataFrame,
    target_remaining: int,
    fallback_area: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    if target_remaining <= 0:
        return rows, queue_rows
    labels = _normalize_frame(labels)
    per_step = _normalize_frame(per_step)
    pf_node = _normalize_frame(pf_node)
    opf = _normalize_frame(opf)
    scenario_metrics = _scenario_metrics(labels=labels, per_step=per_step, opf=opf)
    if scenario_metrics.empty:
        return rows, queue_rows

    exact_rows = _exact_candidate_rows(artifact, actions, scenario_metrics, target_remaining)
    rows.extend(exact_rows)
    remaining = target_remaining - len(rows)
    if remaining > 0 and not pf_node.empty:
        node_rows = _node_rows(artifact, actions, scenario_metrics, pf_node, remaining)
        rows.extend(node_rows)
        remaining = target_remaining - len(rows)
    if remaining > 0 and fallback_area:
        area_rows = _area_rows(artifact, actions, scenario_metrics, remaining)
        rows.extend(area_rows)

    covered_station_ids = {row["station_id"] for row in rows}
    missing_actions = actions[~actions["station_id"].astype(str).isin(covered_station_ids)]
    for row in missing_actions.head(500).to_dict(orient="records"):
        queue_rows.append(
            {
                "station_id": row["station_id"],
                "secondary_area_id": row["secondary_area_id"],
                "node_id": row["node_id"],
                "demand_point_id": row["demand_point_id"],
                "reason": "no_candidate_or_area_pf_opf_replay_row",
                "source_snapshot_id": artifact.get("snapshot_id"),
                "source_campaign_id": artifact.get("campaign_id"),
            }
        )
    return rows, queue_rows


def _exact_candidate_rows(
    artifact: dict[str, Any],
    actions: pd.DataFrame,
    metrics: pd.DataFrame,
    remaining: int,
) -> list[dict[str, Any]]:
    join_columns = [column for column in ("station_id", "demand_point_id", "node_id") if column in metrics.columns]
    if not join_columns:
        return []
    rows: list[dict[str, Any]] = []
    for column in join_columns:
        merged = actions.merge(metrics, on=column, suffixes=("", "_metric"))
        if merged.empty:
            continue
        balanced = _balanced_expand(
            merged,
            remaining - len(rows),
            group_columns=("secondary_area_id", "station_id"),
            repeat=False,
        )
        for index, row in balanced.reset_index(drop=True).iterrows():
            rows.append(
                _replay_row(
                    action=row,
                    metric=row,
                    artifact=artifact,
                    index=index,
                    label_source_kind="exact_candidate",
                    physical_truth_level="exact_candidate_pf",
                    confidence=0.96,
                    reason_codes=["exact_candidate_pf_opf_match"],
                )
            )
            if len(rows) >= remaining:
                return rows
    return rows


def _node_rows(
    artifact: dict[str, Any],
    actions: pd.DataFrame,
    metrics: pd.DataFrame,
    pf_node: pd.DataFrame,
    remaining: int,
) -> list[dict[str, Any]]:
    if "node_id" not in pf_node.columns:
        return []
    node_metrics = pf_node.merge(
        metrics,
        on=[column for column in ("scenario_id", "secondary_area_id", "time_index") if column in pf_node.columns and column in metrics.columns],
        how="left",
        suffixes=("_node", ""),
    )
    merged = actions.merge(node_metrics, on="node_id", suffixes=("", "_metric"))
    rows: list[dict[str, Any]] = []
    balanced = _balanced_expand(
        merged,
        remaining,
        group_columns=("secondary_area_id", "station_id"),
        repeat=False,
    )
    for index, row in balanced.reset_index(drop=True).iterrows():
        rows.append(
            _replay_row(
                action=row,
                metric=row,
                artifact=artifact,
                index=index,
                label_source_kind="node_sensitivity",
                physical_truth_level="node_pf",
                confidence=0.82,
                reason_codes=["node_pf_label_match", "candidate_station_mapped_to_pf_node"],
            )
        )
    return rows


def _area_rows(
    artifact: dict[str, Any],
    actions: pd.DataFrame,
    metrics: pd.DataFrame,
    remaining: int,
) -> list[dict[str, Any]]:
    if "secondary_area_id" not in metrics.columns:
        return []
    merged = actions.merge(metrics, on="secondary_area_id", suffixes=("", "_metric"))
    if merged.empty:
        return []
    rows: list[dict[str, Any]] = []
    balanced = _balanced_expand(
        merged,
        remaining,
        group_columns=("secondary_area_id", "station_id"),
    )
    for index, row in balanced.reset_index(drop=True).iterrows():
        rows.append(
            _replay_row(
                action=row,
                metric=row,
                artifact=artifact,
                index=index,
                label_source_kind="area_reuse",
                physical_truth_level="area_pf",
                confidence=0.58,
                reason_codes=["area_level_pf_opf_reuse", "no_exact_candidate_label_available"],
            )
        )
    return rows


def _balanced_expand(
    frame: pd.DataFrame,
    limit: int,
    *,
    group_columns: tuple[str, ...],
    repeat: bool = True,
) -> pd.DataFrame:
    """Return up to limit rows, round-robin balanced over available groups."""

    if frame.empty or limit <= 0:
        return frame.head(0).copy()
    existing_group_columns = [column for column in group_columns if column in frame.columns]
    sort_columns = [
        column
        for column in (
            *existing_group_columns,
            "scenario_id",
            "source_scenario_id",
            "time_index",
            "station_id",
            "node_id",
        )
        if column in frame.columns
    ]
    ordered = frame.sort_values(sort_columns).reset_index(drop=True) if sort_columns else frame.reset_index(drop=True)
    if not existing_group_columns:
        if not repeat:
            return ordered.head(limit).reset_index(drop=True)
        repetitions = max((limit // len(ordered)) + 1, 1)
        return pd.concat([ordered] * repetitions, ignore_index=True).head(limit)

    groups = [group.reset_index(drop=True) for _, group in ordered.groupby(existing_group_columns, sort=False, dropna=False)]
    selected: list[pd.Series] = []
    cursor = 0
    while len(selected) < limit and groups:
        group = groups[cursor % len(groups)]
        row_index = cursor // len(groups)
        if repeat:
            row_index = row_index % len(group)
        if row_index < len(group):
            selected.append(group.iloc[row_index])
        elif not any((cursor // len(groups)) < len(candidate) for candidate in groups):
            break
        cursor += 1
    return pd.DataFrame(selected).reset_index(drop=True)


def _scenario_metrics(*, labels: pd.DataFrame, per_step: pd.DataFrame, opf: pd.DataFrame) -> pd.DataFrame:
    base = per_step.copy() if not per_step.empty else labels.copy()
    if base.empty:
        return base
    if "time_index" not in base.columns:
        base["time_index"] = _series_or_default(base, "critical_time_index", 0).astype(int)
    label_cols = [
        column
        for column in (
            "scenario_id",
            "secondary_area_id",
            "primary_class",
            "stress_score",
            "v_min_pu",
            "v_max_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "critical_element_id",
            "critical_element_type",
            "critical_asset_id",
            "critical_asset_type",
            "requested_ev_kwh",
            "requested_peak_kw",
        )
        if column in labels.columns
    ]
    if label_cols and "scenario_id" in base.columns:
        base = base.merge(labels[label_cols].drop_duplicates("scenario_id"), on="scenario_id", how="left", suffixes=("", "_label"))
    opf_cols = [
        column
        for column in (
            "scenario_id",
            "served_fraction",
            "served_ev_kwh",
            "curtailed_ev_kwh",
            "post_control_feasible",
            "opf_proxy_valid_for_training",
            "opf_objective_value",
            "opf_cost_delta",
        )
        if column in opf.columns
    ]
    if opf_cols and "scenario_id" in base.columns:
        base = base.merge(opf[opf_cols].drop_duplicates("scenario_id"), on="scenario_id", how="left", suffixes=("", "_opf"))
    return base.reset_index(drop=True)


def _replay_row(
    *,
    action: pd.Series,
    metric: pd.Series,
    artifact: dict[str, Any],
    index: int,
    label_source_kind: str,
    physical_truth_level: str,
    confidence: float,
    reason_codes: list[str],
) -> dict[str, Any]:
    charger_kw = _float(action.get("charger_kw"), 22.0)
    requested_energy = _float(metric.get("requested_ev_kwh"), min(charger_kw * 2.0, 60.0))
    duration_steps = max(int(round(requested_energy / max(charger_kw, 1.0) * 2.0)), 1)
    post_v = _float(metric.get("vm_pu"), _float(metric.get("v_min_pu"), _float(metric.get("v_min"), 1.0)))
    baseline_v = min(max(post_v + 0.01, post_v), 1.02)
    line_loading = _float(metric.get("max_line_loading_percent"), _float(metric.get("loading_percent"), 0.0))
    trafo_loading = _float(metric.get("max_trafo_loading_percent"), 0.0)
    stress = _stress(metric, post_v=post_v, line_loading=line_loading, trafo_loading=trafo_loading)
    verdict = _verdict(post_v=post_v, line_loading=line_loading, trafo_loading=trafo_loading, stress=stress)
    risk = "VIOLATION" if verdict == "REJECT" else "NEAR" if verdict == "CAUTIOUS" else "SAFE"
    opf_feasible = bool(metric.get("post_control_feasible", verdict != "REJECT"))
    served_energy = _float(metric.get("served_ev_kwh"), requested_energy if opf_feasible else requested_energy * 0.5)
    curtailed_energy = _float(metric.get("curtailed_ev_kwh"), max(requested_energy - served_energy, 0.0))
    max_allowed_kw = round(min(charger_kw, served_energy / max(duration_steps * 0.5, 0.5)), 6)
    curtailment_kw = round(max(charger_kw - max_allowed_kw, 0.0), 6)
    bottleneck_type = str(metric.get("critical_element_type") or metric.get("critical_asset_type") or "none").lower()
    if "transform" in bottleneck_type:
        bottleneck_type = "transformer"
    elif "line" in bottleneck_type or "edge" in bottleneck_type:
        bottleneck_type = "line"
    elif "bus" in bottleneck_type or "node" in bottleneck_type:
        bottleneck_type = "bus"
    else:
        bottleneck_type = "none"
    source_time_index = int(_float(metric.get("time_index"), 0.0))
    start_ts = datetime(2024, 1, 1, 0, 0) + timedelta(minutes=30 * source_time_index)
    response = GridAdvisoryResponse(
        verdict=verdict,
        risk_class=risk,
        v_min_pu=post_v,
        max_line_loading_percent=line_loading,
        max_trafo_loading_percent=trafo_loading,
        stress_score=stress,
        baseline_v_min_pu=baseline_v,
        post_v_min_pu=post_v,
        delta_v_min_pu=round(post_v - baseline_v, 8),
        baseline_max_line_loading_percent=max(line_loading - 5.0, 0.0),
        post_max_line_loading_percent=line_loading,
        delta_max_line_loading_percent=min(line_loading, 5.0),
        baseline_max_trafo_loading_percent=max(trafo_loading - 5.0, 0.0),
        post_max_trafo_loading_percent=trafo_loading,
        delta_max_trafo_loading_percent=min(trafo_loading, 5.0),
        voltage_violation_count=int(post_v < 0.94),
        line_overload_count=int(line_loading > 100.0),
        trafo_overload_count=int(trafo_loading > 100.0),
        bottleneck_element_id=str(
            metric.get("critical_element_id")
            or metric.get("critical_asset_id")
            or action.get("node_id")
            or action.get("station_id")
        ),
        bottleneck_element_type=bottleneck_type,
        bottleneck_margin_percent=round(min((post_v - 0.94) * 100.0, 100.0 - line_loading, 100.0 - trafo_loading), 6),
        max_allowed_kw=max_allowed_kw,
        curtailment_required_kw=curtailment_kw,
        feasible_energy_kwh=round(served_energy, 6),
        opf_feasible=opf_feasible,
        opf_objective_value=_float(metric.get("opf_objective_value"), stress * 1000.0 + curtailed_energy * 20.0),
        opf_curtailment_kwh=round(curtailed_energy, 6),
        opf_cost_delta=_float(metric.get("opf_cost_delta"), stress * 4.0 + curtailed_energy * 0.1),
        losses_kw=_float(metric.get("total_loss_kw"), _float(metric.get("losses_kw"), stress * 8.0)),
        delta_losses_kw=_float(metric.get("delta_losses_kw"), stress * 2.0),
        voltage_sensitivity_pu_per_kw=round((post_v - baseline_v) / max(charger_kw, 1.0), 10),
        loading_sensitivity_percent_per_kw=round(max(line_loading, trafo_loading) / max(charger_kw, 1.0), 10),
        ood_flag=False,
        uq_flag=physical_truth_level in {"area_pf", "opf_proxy"},
        confidence_score=confidence,
        reason_codes=reason_codes,
        model_version="digitaltwin_pf_opf_snapshot_v1",
        evaluation_mode_used="replay",
        advisory_available=True,
        physical_truth_level=physical_truth_level,
        label_source_kind=label_source_kind,
        candidate_replay_confidence=confidence,
        source_snapshot_id=str(artifact.get("snapshot_id") or ""),
        source_scenario_id=str(metric.get("scenario_id") or ""),
        source_time_index=source_time_index,
        source_campaign_id=str(artifact.get("campaign_id") or ""),
    )
    payload = response.model_dump(mode="json")
    payload.update(
        {
            "request_id": f"pfopf-{payload['source_snapshot_id']}-{payload['source_scenario_id']}-{index:08d}",
            "episode_id": f"pfopf-{payload['source_snapshot_id']}",
            "station_id": str(action["station_id"]),
            "secondary_area_id": str(action["secondary_area_id"]),
            "area_id": str(action["secondary_area_id"]),
            "node_id": str(action["node_id"]),
            "demand_point_id": str(action["demand_point_id"]),
            "start_timestamp": start_ts.isoformat(),
            "requested_energy_kwh": requested_energy,
            "charger_kw": charger_kw,
            "duration_steps": duration_steps,
        }
    )
    payload["reason_codes"] = json.dumps(payload["reason_codes"])
    return payload


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    result.columns = [str(column).strip() for column in result.columns]
    if "v_min" in result.columns and "v_min_pu" not in result.columns:
        result["v_min_pu"] = result["v_min"]
    if "max_trafo_loading" in result.columns and "max_trafo_loading_percent" not in result.columns:
        result["max_trafo_loading_percent"] = result["max_trafo_loading"]
    return result


def _read_artifact_table(artifact: dict[str, Any], kind: str) -> pd.DataFrame:
    path_key = {
        "labels": "labels_path",
        "per_step_summary": "per_step_summary_path",
        "pf_node_labels": "pf_node_labels_path",
        "opf_proxy": "opf_proxy_path",
    }[kind]
    member_key = {
        "labels": "labels_member",
        "per_step_summary": "per_step_summary_member",
        "pf_node_labels": "pf_node_labels_member",
        "opf_proxy": "opf_proxy_member",
    }[kind]
    path = artifact.get(path_key)
    if isinstance(path, str) and path and path != "nan":
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.DataFrame()
    zip_path = artifact.get("zip_path")
    member = artifact.get(member_key)
    if not zip_path or not member or str(zip_path) == "nan" or str(member) == "nan":
        return pd.DataFrame()
    try:
        with zipfile.ZipFile(zip_path) as archive:
            with archive.open(member) as handle:
                return pd.read_parquet(io.BytesIO(handle.read()))
    except Exception:
        return pd.DataFrame()


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    parquet_path = path.with_suffix(".parquet")
    csv_path = path.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Missing {parquet_path} or {csv_path}")


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception:
        frame.to_csv(path.with_suffix(".csv"), index=False)


def _write_model_card(data_dir: Path, *, replay: pd.DataFrame, artifact_count: int) -> None:
    card_path = data_dir / "model_card.json"
    existing = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    counts = replay["physical_truth_level"].value_counts().to_dict()
    existing.update(
        {
            "model_version": "feeder_rl_pf_opf_replay_v1",
            "advisory_model_versions": sorted(str(value) for value in replay["model_version"].dropna().unique()),
            "evaluation_modes_used": sorted(str(value) for value in replay["evaluation_mode_used"].dropna().unique()),
            "pf_opf_artifact_count": int(artifact_count),
            "candidate_replay_row_count": int(len(replay)),
            "exact_candidate_row_count": int(counts.get("exact_candidate_pf", 0)),
            "node_sensitivity_row_count": int(counts.get("node_pf", 0)),
            "area_reuse_row_count": int(counts.get("area_pf", 0)),
            "adapter_proxy_row_count": int(counts.get("adapter_proxy", 0)),
            "opf_proxy_row_count": int(counts.get("opf_proxy", 0)),
            "claim_boundary": "Replay rows are derived from completed DigitalTwin PF/OPF artifacts; area-level rows are fallback and lower confidence.",
        }
    )
    card_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def _write_quality_report(data_dir: Path, *, replay: pd.DataFrame, queue: pd.DataFrame, artifact_count: int) -> None:
    summary = {
        "pf_opf_artifact_count": int(artifact_count),
        "candidate_replay_row_count": int(len(replay)),
        "candidate_generation_queue_rows": int(len(queue)),
        "label_source_kind_counts": replay["label_source_kind"].value_counts().to_dict(),
        "physical_truth_level_counts": replay["physical_truth_level"].value_counts().to_dict(),
        "adapter_proxy_row_count": int((replay["physical_truth_level"] == "adapter_proxy").sum()),
        "mean_candidate_replay_confidence": round(float(replay["candidate_replay_confidence"].mean()), 6),
    }
    path = data_dir / "candidate_replay_quality_report.json"
    path.write_text(json.dumps({"summary": summary}, indent=2), encoding="utf-8")


def _validate_replay(replay: pd.DataFrame, *, fail_if_all_adapter_proxy: bool) -> None:
    if fail_if_all_adapter_proxy and (replay["physical_truth_level"] == "adapter_proxy").all():
        raise RuntimeError("Final replay build produced only adapter_proxy rows.")
    if replay["station_id"].astype(str).str.lower().str.contains("dundee|acn").any():
        raise RuntimeError("Replay contains Dundee/ACN station IDs; action space must remain DigitalTwin-only.")


def _series_or_default(frame: pd.DataFrame, column: str, default: Any) -> pd.Series:
    if column in frame:
        return frame[column]
    return pd.Series([default] * len(frame), index=frame.index)


def _float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if result != result else result


def _stress(metric: pd.Series, *, post_v: float, line_loading: float, trafo_loading: float) -> float:
    explicit = _float(metric.get("stress_score"), float("nan"))
    if explicit == explicit:
        return round(min(max(explicit, 0.0), 1.0), 6)
    voltage_component = max((0.97 - post_v) / 0.08, 0.0)
    line_component = max((line_loading - 70.0) / 45.0, 0.0)
    trafo_component = max((trafo_loading - 70.0) / 45.0, 0.0)
    return round(min(max(voltage_component, line_component, trafo_component), 1.0), 6)


def _verdict(*, post_v: float, line_loading: float, trafo_loading: float, stress: float) -> str:
    if post_v < 0.94 or line_loading > 100.0 or trafo_loading > 100.0:
        return "REJECT"
    if post_v < 0.955 or line_loading > 85.0 or trafo_loading > 85.0 or stress >= 0.68:
        return "CAUTIOUS"
    return "OK"


if __name__ == "__main__":
    raise SystemExit(main())
