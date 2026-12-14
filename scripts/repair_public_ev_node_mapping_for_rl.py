"""Create a reviewable repaired public-EV node assignment candidate table."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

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
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl" / "mapping_repair")
    parser.add_argument("--allow-nearest-node", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    demand = _public_ev_rows(_read_frame(args.demand_points_path))
    nodes = _read_frame(args.nodes_path)
    repaired = _repair(demand, nodes, allow_nearest_node=args.allow_nearest_node)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "repaired_public_ev_assignment_for_rl.parquet"
    repaired.to_parquet(output_path, index=False)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(repaired)),
        "usable_node_count": int(repaired["node_id"].notna().sum()),
        "mapping_confidence_counts": repaired["mapping_confidence"].fillna("unknown").value_counts().to_dict(),
        "allow_nearest_node": bool(args.allow_nearest_node),
        "output_path": str(output_path.resolve()),
    }
    (args.output_dir / "mapping_repair_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _repair(demand: pd.DataFrame, nodes: pd.DataFrame, *, allow_nearest_node: bool) -> pd.DataFrame:
    demand = demand.copy()
    nodes = nodes.copy()
    demand.columns = [str(column).strip() for column in demand.columns]
    nodes.columns = [str(column).strip() for column in nodes.columns]
    demand_id_col = _first_column(demand, ["demand_point_id", "demand_id", "asset_id", "id"])
    area_col = _first_column(demand, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    node_col = _first_column(demand, ["node_id", "assigned_node_id", "electrical_node_id", "bus_id"])
    if demand_id_col is None or area_col is None:
        raise RuntimeError("Demand points need demand id and secondary area columns for mapping repair.")
    demand["demand_point_id"] = demand[demand_id_col].astype(str)
    demand["secondary_area_id"] = demand[area_col].astype(str)
    if node_col:
        demand["node_id"] = demand[node_col]
        demand["mapping_confidence"] = demand["node_id"].apply(lambda value: "exact" if pd.notna(value) else "unmapped")
    else:
        demand["node_id"] = None
        demand["mapping_confidence"] = "unmapped"

    linked_col = _first_column(nodes, ["demand_point_id", "linked_demand_point_id", "demand_id", "asset_id"])
    node_id_col = _first_column(nodes, ["node_id", "assigned_node_id", "electrical_node_id", "bus_id"])
    if linked_col and node_id_col:
        linked = nodes[[linked_col, node_id_col]].rename(columns={linked_col: "demand_point_id", node_id_col: "_linked_node_id"})
        demand = demand.merge(linked, on="demand_point_id", how="left")
        needs = demand["node_id"].isna() & demand["_linked_node_id"].notna()
        demand.loc[needs, "node_id"] = demand.loc[needs, "_linked_node_id"]
        demand.loc[needs, "mapping_confidence"] = "linked_demand_id"
        demand = demand.drop(columns=["_linked_node_id"])

    if allow_nearest_node:
        demand = _nearest_node_repair(demand, nodes, node_id_col=node_id_col)

    demand["truth_status"] = "feeder_aligned"
    demand["source_system"] = "digitaltwin_phase39_mapping_repair"
    return demand


def _nearest_node_repair(demand: pd.DataFrame, nodes: pd.DataFrame, *, node_id_col: str | None) -> pd.DataFrame:
    if node_id_col is None:
        return demand
    area_col = _first_column(nodes, ["secondary_area_id", "area_id", "lv_feeder_id", "feeder_id"])
    demand_x = _first_column(demand, ["x", "easting"])
    demand_y = _first_column(demand, ["y", "northing"])
    node_x = _first_column(nodes, ["x", "easting"])
    node_y = _first_column(nodes, ["y", "northing"])
    if not all([area_col, demand_x, demand_y, node_x, node_y]):
        return demand
    grouped = {str(area): group for area, group in nodes.groupby(nodes[area_col].astype(str))}
    repaired = demand.copy()
    for index, row in repaired[repaired["node_id"].isna()].iterrows():
        area_nodes = grouped.get(str(row["secondary_area_id"]))
        if area_nodes is None or area_nodes.empty:
            continue
        try:
            x = float(row[demand_x])
            y = float(row[demand_y])
        except (TypeError, ValueError):
            continue
        distances = (area_nodes[node_x].astype(float) - x) ** 2 + (area_nodes[node_y].astype(float) - y) ** 2
        nearest = area_nodes.loc[distances.idxmin()]
        repaired.at[index, "node_id"] = nearest[node_id_col]
        repaired.at[index, "mapping_confidence"] = "nearest_node"
    return repaired


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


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
