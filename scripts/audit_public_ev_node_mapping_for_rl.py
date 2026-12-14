"""Audit public-EV-to-node mapping coverage for feeder RL action expansion."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMAND_POINTS = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "v3"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_pylovo_v3_topology_ready_020"
    / "corrected_public_ev_assignment.parquet"
)
DEFAULT_NODES = DEFAULT_DEMAND_POINTS.parent / "electrical_nodes.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand-points-path", type=Path, default=DEFAULT_DEMAND_POINTS)
    parser.add_argument("--nodes-path", type=Path, default=DEFAULT_NODES)
    parser.add_argument("--feeder-rl-data-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    demand = _read_frame(args.demand_points_path)
    nodes = _read_frame(args.nodes_path)
    actions = _read_frame(args.feeder_rl_data_dir / "feeder_ev_action_catalog")
    public_ev = _public_ev_rows(demand)
    node_col = _first_column(public_ev, ["node_id", "assigned_node_id", "electrical_node_id", "bus_id"])
    area_col = _first_column(public_ev, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    demand_id_col = _first_column(public_ev, ["demand_point_id", "demand_id", "asset_id", "id"])
    node_area_col = _first_column(nodes, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "demand_points_path": str(args.demand_points_path.resolve()),
        "nodes_path": str(args.nodes_path.resolve()),
        "public_ev_source_count": int(len(public_ev)),
        "current_action_count": int(len(actions)),
        "dropped_public_ev_source_count": int(max(len(public_ev) - len(actions), 0)),
        "source_columns": list(public_ev.columns),
        "node_columns": list(nodes.columns),
        "detected_demand_id_column": demand_id_col,
        "detected_area_column": area_col,
        "detected_node_column": node_col,
        "source_rows_with_node_id": int(public_ev[node_col].notna().sum()) if node_col else 0,
        "source_rows_with_area": int(public_ev[area_col].notna().sum()) if area_col else 0,
        "nodes_area_count": int(nodes[node_area_col].nunique()) if node_area_col else 0,
        "action_area_count": int(actions["secondary_area_id"].nunique()) if "secondary_area_id" in actions else 0,
        "action_mapping_confidence_counts": actions.get("mapping_confidence", pd.Series(dtype=str))
        .fillna("unknown")
        .astype(str)
        .value_counts()
        .to_dict(),
        "recommendation": "Run repair_public_ev_node_mapping_for_rl.py and review nearest/inferred mappings before Stage B training.",
    }
    output_path = args.output_json or args.feeder_rl_data_dir / "public_ev_node_mapping_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _read_frame(path: Path) -> pd.DataFrame:
    parquet_path = path.with_suffix(".parquet")
    csv_path = path.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Missing {parquet_path} or {csv_path}")


def _public_ev_rows(frame: pd.DataFrame) -> pd.DataFrame:
    local = frame.copy()
    local.columns = [str(column).strip() for column in local.columns]
    type_col = _first_column(local, ["demand_type", "asset_type", "type", "category"])
    if type_col:
        return local[local[type_col].astype(str).str.lower().isin({"public_ev", "public-ev", "public ev"})].copy()
    return local[local.astype(str).apply(lambda col: col.str.lower().eq("public_ev")).any(axis=1)].copy()


def _first_column(frame: pd.DataFrame, names: list[str]) -> str | None:
    lower = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


if __name__ == "__main__":
    raise SystemExit(main())
