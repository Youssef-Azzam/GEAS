"""Export feeder-aligned EV-side RL artifacts from DigitalTwin public-EV assets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grid_advisory.contracts import GridSchedulePoint, GridScheduleProposal
from grid_advisory.service import GridAdvisoryService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--demand-points-path", type=Path, required=True)
    parser.add_argument("--nodes-path", type=Path, default=None)
    parser.add_argument(
        "--engine-label-dir",
        type=Path,
        default=None,
        help="Optional directory containing PF/OPF/surrogate label tables for replay generation.",
    )
    parser.add_argument(
        "--max-actions",
        default="0",
        help="Maximum public-EV actions to export. Use 0 or none for an uncapped/full export.",
    )
    parser.add_argument("--max-replay-rows", type=int, default=0)
    parser.add_argument("--secondary-area-id", default=None, help="Export only one LV feeder/secondary area.")
    parser.add_argument(
        "--all-areas",
        action="store_true",
        help="Explicitly export all valid areas. This is the default when --secondary-area-id is omitted.",
    )
    parser.add_argument(
        "--grid-evaluation-mode",
        default="mock",
        choices=["mock", "replay", "surrogate", "ac_pf", "opf", "hybrid"],
        help="Advisory mode label used for the generated replay rows.",
    )
    parser.add_argument(
        "--quality-report",
        action="store_true",
        help="Accepted for clarity; quality_report.json is always written.",
    )
    parser.add_argument("--timebase-minutes", type=int, default=30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rerun_status = _rerun_with_repo_venv_if_parquet_engine_missing(args)
    if rerun_status is not None:
        return rerun_status
    _validate_engine_label_dir(args.engine_label_dir)
    max_actions = _parse_max_actions(args.max_actions)
    demand_points = _read_frame(args.demand_points_path)
    nodes = _read_frame(args.nodes_path) if args.nodes_path else pd.DataFrame()
    action_catalog = _build_action_catalog(demand_points, nodes)
    public_ev_source_count = _count_public_ev_assets(demand_points)
    if args.secondary_area_id:
        action_catalog = action_catalog[
            action_catalog["secondary_area_id"].astype(str) == str(args.secondary_area_id)
        ].copy()
    if max_actions is not None and max_actions > 0:
        action_catalog = action_catalog.head(max_actions).copy()
    if action_catalog.empty:
        raise RuntimeError("No DigitalTwin public_ev assets with feeder/node identifiers were found.")
    export_mode = _export_mode(
        max_actions=max_actions,
        secondary_area_id=args.secondary_area_id,
        area_count=int(action_catalog["secondary_area_id"].nunique()),
    )
    expected_public_ev_count = len(action_catalog) if args.secondary_area_id else public_ev_source_count
    if export_mode != "smoke_50":
        _assert_full_export_quality(action_catalog, public_ev_source_count=expected_public_ev_count)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_frame(action_catalog, output_dir / "feeder_ev_action_catalog")
    priors = _build_request_priors(action_catalog)
    _write_frame(priors, output_dir / "feeder_request_priors")
    replay = _build_advisory_replay(
        action_catalog=action_catalog,
        max_rows=args.max_replay_rows,
        timebase_minutes=args.timebase_minutes,
        evaluation_mode=args.grid_evaluation_mode,
        engine_label_dir=args.engine_label_dir,
    )
    _write_frame(replay, output_dir / "feeder_grid_advisory_replay")
    episodes = _build_episode_catalog(action_catalog)
    _write_frame(episodes, output_dir / "feeder_episode_catalog")
    feature_stats = _build_feature_stats(
        action_catalog=action_catalog,
        priors=priors,
        replay=replay,
    )
    (output_dir / "feature_stats.json").write_text(json.dumps(feature_stats, indent=2), encoding="utf-8")
    quality_report = _build_quality_report(
        action_catalog=action_catalog,
        priors=priors,
        replay=replay,
        public_ev_source_count=expected_public_ev_count,
        export_mode=export_mode,
        max_actions=max_actions,
    )
    (output_dir / "quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
    _write_model_card(output_dir, export_mode=export_mode, replay=replay)
    _write_manifest(
        output_dir=output_dir,
        demand_points_path=args.demand_points_path,
        nodes_path=args.nodes_path,
        engine_label_dir=args.engine_label_dir,
        action_catalog=action_catalog,
        priors=priors,
        replay=replay,
        export_mode=export_mode,
        max_actions=max_actions,
        quality_report=quality_report,
    )

    print("exported_feeder_rl_dataset")
    print(f"output_dir: {output_dir}")
    print(f"export_mode: {export_mode}")
    print(f"public_ev_action_count: {len(action_catalog)}")
    print(f"area_count: {action_catalog['secondary_area_id'].nunique()}")
    print(f"request_prior_rows: {len(priors)}")
    print(f"advisory_replay_rows: {len(replay)}")
    print(f"quality_report: {output_dir / 'quality_report.json'}")
    return 0


def _build_action_catalog(demand_points: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    frame = demand_points.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    type_column = _first_column(frame, ["demand_type", "asset_type", "type", "category"])
    if type_column:
        frame = frame[frame[type_column].astype(str).str.lower().isin({"public_ev", "public-ev", "public ev"})].copy()
    else:
        frame = frame[frame.astype(str).apply(lambda col: col.str.lower().eq("public_ev")).any(axis=1)].copy()

    demand_id_col = _first_column(frame, ["demand_point_id", "demand_id", "asset_id", "id"])
    area_col = _first_column(frame, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    node_col = _first_column(frame, ["node_id", "assigned_node_id", "electrical_node_id", "bus_id"])
    if demand_id_col is None or area_col is None:
        raise ValueError("Demand point data must include public_ev demand id and secondary_area_id/area_id columns.")

    if node_col is None and not nodes.empty:
        frame = _merge_node_ids(frame, nodes, demand_id_col)
        node_col = "node_id"
    elif node_col is not None:
        frame["_mapping_confidence"] = "exact"
    if node_col is None:
        raise ValueError("DigitalTwin public_ev assets must include or join to node_id/assigned_node_id/electrical_node_id.")

    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        demand_point_id = str(row.get(demand_id_col, "")).strip()
        secondary_area_id = str(row.get(area_col, "")).strip()
        node_id = str(row.get(node_col, "")).strip()
        if not demand_point_id or not secondary_area_id or not node_id or node_id.lower() == "nan":
            continue
        p_base_kw = _number_from(row, ["p_base_kw", "kw", "p_kw", "estimated_p_kw"], default=0.0)
        capacity_source = _first_present_key(row, ["public_ev_capacity_kw", "ev_capacity_kw", "capacity_kw", "charger_capacity_kw"])
        public_ev_capacity_kw = _number_from(
            row,
            ["public_ev_capacity_kw", "ev_capacity_kw", "capacity_kw", "charger_capacity_kw"],
            default=max(p_base_kw, 22.0),
        )
        charger_source = _first_present_key(row, ["charger_kw", "rated_kw"])
        charger_kw = _number_from(row, ["charger_kw", "rated_kw"], default=min(max(public_ev_capacity_kw, 7.0), 150.0))
        latitude = _optional_number(row, ["latitude", "lat"])
        longitude = _optional_number(row, ["longitude", "lon", "lng"])
        x = _optional_number(row, ["x", "easting"])
        y = _optional_number(row, ["y", "northing"])
        records.append(
            {
                "station_id": f"dt_public_ev:{secondary_area_id}:{demand_point_id}",
                "secondary_area_id": secondary_area_id,
                "demand_point_id": demand_point_id,
                "node_id": node_id,
                "p_base_kw": round(float(p_base_kw), 6),
                "public_ev_capacity_kw": round(float(public_ev_capacity_kw), 6),
                "charger_kw": round(float(charger_kw), 6),
                "connector_type": _connector_type(charger_kw),
                "latitude": latitude,
                "longitude": longitude,
                "x": x,
                "y": y,
                "mapping_confidence": str(row.get("_mapping_confidence") or "exact"),
                "capacity_source": capacity_source or "imputed_from_p_base_or_default_22kw",
                "charger_source": charger_source or "imputed_from_capacity",
                "coordinate_status": _coordinate_status(latitude, longitude, x, y),
                "truth_status": "feeder_aligned",
                "source_system": "digitaltwin_phase39",
            }
        )
    catalog = pd.DataFrame.from_records(records).drop_duplicates(subset=["station_id"])
    return catalog.sort_values(["secondary_area_id", "station_id"]).reset_index(drop=True)


def _merge_node_ids(frame: pd.DataFrame, nodes: pd.DataFrame, demand_id_col: str) -> pd.DataFrame:
    nodes = nodes.copy()
    nodes.columns = [str(column).strip() for column in nodes.columns]
    node_id_col = _first_column(nodes, ["node_id", "assigned_node_id", "electrical_node_id", "bus_id"])
    linked_col = _first_column(nodes, ["demand_point_id", "linked_demand_point_id", "demand_id", "asset_id"])
    if node_id_col is None or linked_col is None:
        return _assign_nearest_node_ids(frame, nodes, node_id_col=node_id_col)
    merged = frame.merge(
        nodes[[linked_col, node_id_col]].rename(columns={linked_col: demand_id_col, node_id_col: "node_id"}),
        on=demand_id_col,
        how="left",
    )
    merged["_mapping_confidence"] = merged["node_id"].apply(lambda value: "exact" if pd.notna(value) else "fallback")
    return merged


def _assign_nearest_node_ids(frame: pd.DataFrame, nodes: pd.DataFrame, *, node_id_col: str | None) -> pd.DataFrame:
    if node_id_col is None:
        raise ValueError("Node join data must include node_id/assigned_node_id/electrical_node_id.")
    demand_area_col = _first_column(frame, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    node_area_col = _first_column(nodes, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    demand_x_col = _first_column(frame, ["x", "easting"])
    demand_y_col = _first_column(frame, ["y", "northing"])
    node_x_col = _first_column(nodes, ["x", "easting"])
    node_y_col = _first_column(nodes, ["y", "northing"])
    if not all([demand_area_col, node_area_col, demand_x_col, demand_y_col, node_x_col, node_y_col]):
        raise ValueError(
            "Node join data must include either linked demand ids or area/x/y columns for nearest-node assignment."
        )
    node_role_col = _first_column(nodes, ["bus_role", "node_role"])
    candidate_nodes = nodes.copy()
    if node_role_col is not None:
        non_anchor = ~candidate_nodes[node_role_col].astype(str).str.lower().isin({"mv_anchor", "lv_transformer_bus"})
        if non_anchor.any():
            candidate_nodes = candidate_nodes[non_anchor].copy()

    assigned: list[str | None] = []
    confidence: list[str] = []
    grouped_nodes = {
        str(area_id): group.reset_index(drop=True)
        for area_id, group in candidate_nodes.groupby(candidate_nodes[node_area_col].astype(str))
    }
    for row in frame.to_dict(orient="records"):
        area_nodes = grouped_nodes.get(str(row.get(demand_area_col)))
        if area_nodes is None or area_nodes.empty:
            assigned.append(None)
            confidence.append("fallback")
            continue
        x = _number_from(row, [str(demand_x_col)], float("nan"))
        y = _number_from(row, [str(demand_y_col)], float("nan"))
        if x != x or y != y:
            assigned.append(str(area_nodes.iloc[0][node_id_col]))
            confidence.append("inferred")
            continue
        distances = (area_nodes[node_x_col].astype(float) - x) ** 2 + (area_nodes[node_y_col].astype(float) - y) ** 2
        assigned.append(str(area_nodes.iloc[int(distances.idxmin())][node_id_col]))
        confidence.append("nearest_node")
    result = frame.copy()
    result["node_id"] = assigned
    result["_mapping_confidence"] = confidence
    return result


def _build_request_priors(action_catalog: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    sources = [
        ("dundee", 12.0, 28.0, 120, "ac"),
        ("acn", 18.0, 65.0, 240, "ac"),
        ("digitaltwin", 9.0, 40.0, 90, "rapid"),
    ]
    base_ts = datetime(2024, 2, 1, 17, 0, tzinfo=timezone.utc)
    for area_index, area_id in enumerate(sorted(action_catalog["secondary_area_id"].astype(str).unique())):
        area_actions = action_catalog[action_catalog["secondary_area_id"].astype(str) == area_id]
        origin_x = float(area_actions["x"].dropna().mean()) if "x" in area_actions and area_actions["x"].notna().any() else None
        origin_y = float(area_actions["y"].dropna().mean()) if "y" in area_actions and area_actions["y"].notna().any() else None
        for source_index, (source, energy, battery, slack, preference) in enumerate(sources):
            arrival = base_ts.replace(hour=[8, 12, 17][source_index])
            duration_steps = max(int(math.ceil((energy / max(22.0 if preference == "ac" else 50.0, 1.0)) * 2.0)), 1)
            rows.append(
                {
                    "request_prior_id": f"{area_id}:{source}:template-{source_index + 1}",
                    "secondary_area_id": area_id,
                    "source_system": source,
                    "source": source,
                    "arrival_timestamp": arrival.isoformat(),
                    "requested_energy_kwh": energy,
                    "duration_steps": duration_steps,
                    "latest_finish_timestamp": (arrival + pd.Timedelta(minutes=slack + duration_steps * 30)).isoformat(),
                    "battery_kwh": battery,
                    "current_soc": 0.22,
                    "target_soc": min(0.88, 0.22 + energy / max(battery, 1.0)),
                    "slack_minutes": slack,
                    "charger_type_preference": preference,
                    "max_ac_kw": 22.0,
                    "max_dc_kw": 50.0,
                    "origin_x": origin_x,
                    "origin_y": origin_y,
                    "scenario_family": "public_charging_behavior_prior",
                    "source_mix_metadata": json.dumps(
                        {
                            "dundee": "timing_energy_public_session_prior",
                            "acn": "arrival_departure_workplace_style_prior",
                            "digitaltwin": "feeder_timestamp_and_public_ev_profile_context",
                            "area_template_index": area_index,
                        },
                        sort_keys=True,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _build_advisory_replay(
    action_catalog: pd.DataFrame,
    max_rows: int,
    timebase_minutes: int,
    evaluation_mode: str,
    engine_label_dir: Path | None,
) -> pd.DataFrame:
    service = GridAdvisoryService(engine_label_dir=engine_label_dir)
    rows: list[dict[str, Any]] = []
    base_ts = datetime(2024, 2, 1, 17, 0, tzinfo=timezone.utc)
    iterable = action_catalog.head(max_rows) if max_rows and max_rows > 0 else action_catalog
    for index, action in iterable.reset_index(drop=True).iterrows():
        charger_kw = float(action["charger_kw"])
        proposal = GridScheduleProposal(
            request_id=f"feeder-export-{index:05d}",
            episode_id="feeder-export-replay",
            station_id=str(action["station_id"]),
            area_id=str(action["secondary_area_id"]),
            secondary_area_id=str(action["secondary_area_id"]),
            demand_point_id=str(action["demand_point_id"]),
            node_id=str(action["node_id"]),
            asset_type="public_ev",
            source_system="digitaltwin_phase39",
            start_timestamp=base_ts,
            timebase_minutes=timebase_minutes,
            duration_steps=4,
            requested_energy_kwh=min(charger_kw * 2.0, 60.0),
            charger_kw=charger_kw,
            ev_schedule=[GridSchedulePoint(time_index=step, p_kw=charger_kw, q_kvar=0.0) for step in range(4)],
            evaluation_mode=evaluation_mode,
        )
        response = service.evaluate(proposal).model_dump(mode="json")
        response.update(
            {
                "request_id": proposal.request_id,
                "episode_id": proposal.episode_id,
                "station_id": proposal.station_id,
                "secondary_area_id": proposal.secondary_area_id,
                "node_id": proposal.node_id,
                "demand_point_id": proposal.demand_point_id,
                "start_timestamp": proposal.start_timestamp.isoformat(),
                "requested_energy_kwh": proposal.requested_energy_kwh,
                "charger_kw": proposal.charger_kw,
                "duration_steps": proposal.duration_steps,
                "source_snapshot_id": "feeder_rl_export_bootstrap",
            }
        )
        response["reason_codes"] = json.dumps(response.get("reason_codes", []))
        rows.append(response)
    return pd.DataFrame(rows)


def _build_episode_catalog(action_catalog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index, area_id in enumerate(sorted(action_catalog["secondary_area_id"].astype(str).unique())):
        rows.append(
            {
                "scenario_id": f"feeder-rl-area-{index:03d}",
                "secondary_area_id": area_id,
                "split": "train",
                "start_ts": "2024-02-01T17:00:00+00:00",
                "duration_hours": 1,
                "request_count": 8,
                "grid_evaluation_mode": "replay",
            }
        )
    return pd.DataFrame(rows)


def _write_manifest(
    *,
    output_dir: Path,
    demand_points_path: Path,
    nodes_path: Path | None,
    engine_label_dir: Path | None,
    action_catalog: pd.DataFrame,
    priors: pd.DataFrame,
    replay: pd.DataFrame,
    export_mode: str,
    max_actions: int | None,
    quality_report: dict[str, Any],
) -> None:
    manifest = {
        "artifact": "evside_feeder_rl",
        "version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "truth_status": "feeder_aligned",
        "export_mode": export_mode,
        "max_actions": max_actions,
        "source_snapshots": {
            "digitaltwin_public_ev_assets": str(demand_points_path.resolve()),
            "digitaltwin_nodes": None if nodes_path is None else str(nodes_path.resolve()),
            "digitaltwin_engine_labels": None if engine_label_dir is None else str(engine_label_dir.resolve()),
            "dundee": "request-prior-only",
            "acn": "request-prior-only",
            "digitaltwin": "action-catalog-and-grid-truth",
        },
        "rows": {
            "feeder_ev_action_catalog": int(len(action_catalog)),
            "feeder_request_priors": int(len(priors)),
            "feeder_grid_advisory_replay": int(len(replay)),
        },
        "area_count": int(action_catalog["secondary_area_id"].nunique()),
        "action_space_source": "DigitalTwin public_ev low-voltage feeder nodes",
        "forbidden_action_sources": ["Dundee station_master.csv", "ACN station/session identifiers"],
        "quality_summary": quality_report.get("summary", {}),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_model_card(output_dir: Path, *, export_mode: str, replay: pd.DataFrame) -> None:
    versions = sorted(set(str(value) for value in replay.get("model_version", pd.Series(dtype=str)).dropna()))
    modes = sorted(set(str(value) for value in replay.get("evaluation_mode_used", pd.Series(dtype=str)).dropna()))
    card = {
        "model_version": "feeder_rl_dataset_v2",
        "export_mode": export_mode,
        "source": "DigitalTwin public_ev action catalog with advisory replay/bootstrap metrics",
        "intended_use": "offline EV-side RL station-selection training smoke path",
        "grid_truth_policy": "DigitalTwin advisory/PF/OPF is authoritative; EV2Gym is benchmark-only",
        "advisory_model_versions": versions,
        "evaluation_modes_used": modes,
        "limitations": [
            "Rows labeled mock or adapter_proxy are not full AC-PF/OPF truth.",
            "Use ac_pf/opf replay generated from DigitalTwin solver runs before thesis-grade training claims.",
            "Dundee and ACN are request priors only; they never define the action space.",
        ],
    }
    (output_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")


def _build_feature_stats(
    *,
    action_catalog: pd.DataFrame,
    priors: pd.DataFrame,
    replay: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "schema": "feeder_rl_feature_stats_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "actions": _numeric_stats(action_catalog),
        "request_priors": _numeric_stats(priors),
        "grid_replay": _numeric_stats(replay),
        "normalization_policy": {
            "soc": "0_to_1",
            "power_kw": "divide_by_observed_or_domain_scale",
            "loading_percent": "divide_by_100",
            "voltage_pu": "kept_in_per_unit",
        },
    }


def _build_quality_report(
    *,
    action_catalog: pd.DataFrame,
    priors: pd.DataFrame,
    replay: pd.DataFrame,
    public_ev_source_count: int,
    export_mode: str,
    max_actions: int | None,
) -> dict[str, Any]:
    mapping_counts = (
        action_catalog.get("mapping_confidence", pd.Series(dtype=str)).fillna("unknown").astype(str).value_counts().to_dict()
    )
    summary = {
        "export_mode": export_mode,
        "max_actions": max_actions,
        "public_ev_source_count": int(public_ev_source_count),
        "action_count": int(len(action_catalog)),
        "dropped_public_ev_source_count": int(max(public_ev_source_count - len(action_catalog), 0)),
        "area_count": int(action_catalog["secondary_area_id"].nunique()),
        "request_prior_rows": int(len(priors)),
        "grid_replay_rows": int(len(replay)),
        "duplicate_station_id_count": int(action_catalog["station_id"].duplicated().sum()),
        "missing_node_id_count": int(action_catalog["node_id"].isna().sum()),
        "missing_capacity_count": int((action_catalog["public_ev_capacity_kw"].astype(float) <= 0.0).sum()),
    }
    return {
        "schema": "feeder_rl_quality_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "mapping_confidence_counts": mapping_counts,
        "coordinate_status_counts": action_catalog.get("coordinate_status", pd.Series(dtype=str))
        .fillna("unknown")
        .astype(str)
        .value_counts()
        .to_dict(),
        "replay_model_version_counts": replay.get("model_version", pd.Series(dtype=str))
        .fillna("unknown")
        .astype(str)
        .value_counts()
        .to_dict(),
        "replay_evaluation_mode_counts": replay.get("evaluation_mode_used", pd.Series(dtype=str))
        .fillna("unknown")
        .astype(str)
        .value_counts()
        .to_dict(),
        "claim_guidance": {
            "smoke_50": "Architecture smoke package only; do not claim full feeder-realistic training data.",
            "single_feeder_full": "One validated feeder action catalog; suitable for controlled feeder studies if replay is PF/OPF-backed.",
            "all_feeders_full": "Full validated action catalog; suitable for broad training if replay is PF/OPF-backed.",
        }.get(export_mode, "Review export metadata before making claims."),
    }


def _write_frame(frame: pd.DataFrame, stem_path: Path) -> None:
    try:
        frame.to_parquet(stem_path.with_suffix(".parquet"), index=False)
    except Exception:
        frame.to_csv(stem_path.with_suffix(".csv"), index=False)


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            raise RuntimeError(_parquet_dependency_message(path)) from exc
    return pd.read_csv(path)


def _rerun_with_repo_venv_if_parquet_engine_missing(args: argparse.Namespace) -> int | None:
    parquet_paths = [
        path
        for path in (args.demand_points_path, args.nodes_path, args.engine_label_dir)
        if path is not None and _path_may_need_parquet(path)
    ]
    if not parquet_paths or _has_parquet_engine():
        return None

    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    current_python = Path(sys.executable).resolve()
    if venv_python.exists() and venv_python.resolve() != current_python and _python_has_parquet_engine(venv_python):
        print(
            "Parquet support is missing from the current Python environment; "
            f"rerunning with project venv: {venv_python}",
            flush=True,
        )
        completed = subprocess.run([str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)
        return int(completed.returncode)

    raise RuntimeError(_parquet_dependency_message(parquet_paths[0]))


def _path_may_need_parquet(path: Path) -> bool:
    if path.suffix.lower() == ".parquet":
        return True
    if path.is_dir():
        return any(path.glob("*.parquet"))
    return False


def _validate_engine_label_dir(path: Path | None) -> None:
    if path is None:
        return
    normalized = str(path).replace("/", "\\").lower()
    if "path\\to\\" in normalized or "<" in normalized or ">" in normalized:
        raise RuntimeError(f"Engine label directory is a placeholder, not a real path: {path}")
    if not path.exists():
        raise RuntimeError(f"Engine label directory does not exist: {path}")


def _has_parquet_engine() -> bool:
    return importlib.util.find_spec("pyarrow") is not None or importlib.util.find_spec("fastparquet") is not None


def _python_has_parquet_engine(python_exe: Path) -> bool:
    probe = (
        "import importlib.util; "
        "raise SystemExit(0 if importlib.util.find_spec('pyarrow') or "
        "importlib.util.find_spec('fastparquet') else 1)"
    )
    completed = subprocess.run(
        [str(python_exe), "-c", probe],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def _parquet_dependency_message(path: Path) -> str:
    return (
        f"Cannot read Parquet file or directory with this Python environment: {path}\n"
        f"Current Python: {sys.executable}\n"
        "Install a Parquet engine in this environment:\n"
        f"  {sys.executable} -m pip install pyarrow\n"
        "or run the exporter with the project venv that already has pyarrow:\n"
        f"  {ROOT / '.venv' / 'Scripts' / 'python.exe'} scripts\\export_feeder_rl_dataset.py ..."
    )


def _first_column(frame: pd.DataFrame, names: list[str]) -> str | None:
    lower_to_original = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name.lower() in lower_to_original:
            return lower_to_original[name.lower()]
    return None


def _parse_max_actions(value: object) -> int | None:
    text = str(value).strip().lower()
    if text in {"", "0", "none", "no", "null", "all", "full", "uncapped"}:
        return None
    result = int(text)
    return None if result <= 0 else result


def _export_mode(*, max_actions: int | None, secondary_area_id: str | None, area_count: int) -> str:
    if max_actions == 50:
        return "smoke_50"
    if secondary_area_id or area_count == 1:
        return "single_feeder_full" if max_actions is None else f"single_feeder_sample_{max_actions}"
    return "all_feeders_full" if max_actions is None else f"all_feeders_sample_{max_actions}"


def _assert_full_export_quality(action_catalog: pd.DataFrame, *, public_ev_source_count: int) -> None:
    del public_ev_source_count
    missing_columns = [
        column
        for column in ("station_id", "secondary_area_id", "demand_point_id", "node_id", "public_ev_capacity_kw", "charger_kw")
        if column not in action_catalog.columns
    ]
    if missing_columns:
        raise RuntimeError(f"Full feeder export missing required columns: {', '.join(missing_columns)}")
    if action_catalog["station_id"].duplicated().any():
        raise RuntimeError("Full feeder export contains duplicate station_id values.")
    if action_catalog["node_id"].isna().any() or action_catalog["node_id"].astype(str).str.strip().eq("").any():
        raise RuntimeError("Full feeder export contains public-EV actions without usable node_id values.")
    if (action_catalog["public_ev_capacity_kw"].astype(float) <= 0.0).any():
        raise RuntimeError("Full feeder export contains non-positive public_ev_capacity_kw values.")


def _count_public_ev_assets(frame: pd.DataFrame) -> int:
    local = frame.copy()
    local.columns = [str(column).strip() for column in local.columns]
    type_column = _first_column(local, ["demand_type", "asset_type", "type", "category"])
    if type_column:
        return int(local[type_column].astype(str).str.lower().isin({"public_ev", "public-ev", "public ev"}).sum())
    return int(local.astype(str).apply(lambda col: col.str.lower().eq("public_ev")).any(axis=1).sum())


def _first_present_key(row: dict[str, Any], names: list[str]) -> str | None:
    lower_to_original = {str(key).lower(): str(key) for key in row}
    for name in names:
        original = lower_to_original.get(name.lower())
        if original is not None and pd.notna(row.get(original)):
            return original
    return None


def _coordinate_status(
    latitude: float | None,
    longitude: float | None,
    x: float | None,
    y: float | None,
) -> str:
    if latitude is not None and longitude is not None:
        return "lat_lon"
    if x is not None and y is not None:
        return "xy"
    return "missing"


def _numeric_stats(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for column in frame.columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        series = series.dropna()
        if series.empty:
            continue
        stats[str(column)] = {
            "min": round(float(series.min()), 8),
            "max": round(float(series.max()), 8),
            "mean": round(float(series.mean()), 8),
            "std": round(float(series.std(ddof=0)), 8),
        }
    return stats


def _number_from(row: dict[str, Any], names: list[str], default: float) -> float:
    for name in names:
        if name in row and pd.notna(row[name]):
            try:
                return float(row[name])
            except (TypeError, ValueError):
                continue
    return float(default)


def _optional_number(row: dict[str, Any], names: list[str]) -> float | None:
    value = _number_from(row, names, float("nan"))
    return None if value != value else value


def _connector_type(charger_kw: float) -> str:
    if charger_kw >= 150.0:
        return "ultra_rapid"
    if charger_kw >= 43.0:
        return "rapid"
    return "ac"


if __name__ == "__main__":
    raise SystemExit(main())
