"""Run original PyLoVo cable installation on Phase 3.9 area data.

PyLoVo's public workflow is database-backed: it expects PostgreSQL/PostGIS,
pgRouting tables, buildings, ways, postcodes, and transformer records. Phase
3.9 currently stores its run outputs as parquet/JSON. This runner keeps PyLoVo's
original cable-installation code in the loop by replacing only its database
client with a small adapter backed by our retained OS road graph and demand
snap tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import typing
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import wkb
from shapely.geometry import LineString, Point, mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
PYLOVO_ROOT = REPO_ROOT / "data" / "pylovo-main" / "pylovo-main"
SNAPSHOT_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_rehearsal_1000_topology_001"
)
AREA_WORK = SNAPSHOT_ROOT / "area_work"
OUTPUT_DIR = REPO_ROOT / "outputs" / "phase39_original_pylovo"
REPORT_PATH = REPO_ROOT / "reports" / "phase3_9_original_pylovo_adapter_run.md"

DEFAULT_AREA_IDS = [
    "LPN-S000000031961",
    "LPN-S000000044114",
]
DEFAULT_CANDIDATE_RELATIVE = Path("fallback") / "04_dedicated_ev_transformer_repair"
FALLBACK_CANDIDATE_RELATIVES = [
    Path("fallback") / "04_dedicated_ev_transformer_repair",
    Path("production") / "01_average_brownfield",
    Path("fallback") / "01_split_feeder_repair",
    Path("fallback") / "02_stronger_cable_repair",
    Path("fallback") / "03_split_secondary_area_repair",
]

TO_WGS84 = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
TO_BNG = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)


def main() -> None:
    global SNAPSHOT_ROOT, AREA_WORK
    configure_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-id", action="append", dest="area_ids", help="Secondary area tail, e.g. LPN-S000000031961")
    parser.add_argument("--snapshot-root", type=Path, default=SNAPSHOT_ROOT, help="Phase 3.9 snapshot root to read.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--snapshot-layout", action="store_true", help="Write area outputs under area_work/<area_slug>.")
    args = parser.parse_args()

    SNAPSHOT_ROOT = args.snapshot_root.resolve()
    AREA_WORK = SNAPSHOT_ROOT / "area_work"

    area_ids = args.area_ids or DEFAULT_AREA_IDS
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ensure_pylovo_import_environment()
    pylovo = import_pylovo_runtime()

    summaries: list[dict[str, Any]] = []
    for area_id in area_ids:
        safe_print(f"running original PyLoVo adapter for {area_id}")
        result = run_area(area_id=area_id, output_dir=output_dir, pylovo=pylovo, snapshot_layout=args.snapshot_layout)
        summaries.append(result)
        safe_print(
            f"  demands={result['input']['demand_count']} "
            f"pylovo_lines={result['pylovo']['line_count']} "
            f"pylovo_feeder_m={result['pylovo']['feeder_length_m']:.1f} "
            f"legacy_seed_feeder_m={result['legacy_seed_stage']['feeder_length_m']:.1f}"
        )

    manifest = {
        "artifact": "phase3_9_original_pylovo_adapter_manifest",
        "status": "completed_with_phase39_adapter",
        "pylovo_package_root": str(PYLOVO_ROOT),
        "normal_pylovo_pipeline_status": normal_pipeline_status(),
        "areas": summaries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(summaries, manifest_path)
    safe_print(f"wrote {manifest_path}")
    safe_print(f"wrote {REPORT_PATH}")


def configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(message: str) -> None:
    print(str(message).encode("ascii", errors="replace").decode("ascii"))


def ensure_pylovo_import_environment() -> None:
    if not hasattr(typing, "override"):
        typing.override = lambda func: func  # type: ignore[attr-defined]
    if "osm2geojson" not in sys.modules:
        stub = types.ModuleType("osm2geojson")
        stub.json2geojson = lambda value: {"type": "FeatureCollection", "features": []}
        sys.modules["osm2geojson"] = stub
    os.environ.setdefault("DBNAME", "phase39_adapter")
    os.environ.setdefault("DBUSER", "phase39_adapter")
    os.environ.setdefault("HOST", "localhost")
    os.environ.setdefault("PORT", "5432")
    os.environ.setdefault("PASSWORD", "phase39_adapter")
    os.environ.setdefault("TARGET_SCHEMA", "phase39_adapter")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.path.insert(0, str(PYLOVO_ROOT))


@dataclass(frozen=True)
class PyLoVoRuntime:
    GridGenerator: Any
    consumer_categories: pd.DataFrame
    equipment_data: pd.DataFrame


def import_pylovo_runtime() -> PyLoVoRuntime:
    from src.config_loader import CONSUMER_CATEGORIES, EQUIPMENT_DATA
    from src.grid_generator import GridGenerator

    consumer_categories = CONSUMER_CATEGORIES.copy()
    consumer_categories.set_index("definition", drop=False, inplace=True)
    consumer_categories.sort_index(inplace=True)
    return PyLoVoRuntime(
        GridGenerator=GridGenerator,
        consumer_categories=consumer_categories,
        equipment_data=EQUIPMENT_DATA.copy(),
    )


@dataclass
class AreaInput:
    area_id: str
    area_slug: str
    routing_dir: Path
    candidate_dir: Path
    road_nodes: pd.DataFrame
    road_edges: pd.DataFrame
    road_snaps: pd.DataFrame
    feeder_clusters: pd.DataFrame
    demand_points: pd.DataFrame
    rnm_nodes: pd.DataFrame
    rnm_edges: pd.DataFrame


def run_area(area_id: str, output_dir: Path, pylovo: PyLoVoRuntime, snapshot_layout: bool = False) -> dict[str, Any]:
    area_input = load_area_input(area_id)
    adapter = Phase39PyLoVoDatabaseAdapter(area_input, pylovo)

    fake = pylovo.GridGenerator.__new__(pylovo.GridGenerator)
    fake.plz = adapter.plz
    fake.dbc = adapter
    fake.logger = PrintLogger(area_id)

    pylovo_error: str | None = None
    try:
        pylovo.GridGenerator.install_cables(fake)
    except Exception as exc:  # Keep the partial evidence if PyLoVo cannot finish.
        message = str(exc)
        pylovo_error = f"missing_bus_geodata_source: {message}" if "missing_bus_geodata_source" in message else repr(exc)
        safe_print(f"  PyLoVo install_cables raised: {pylovo_error}")

    area_output = output_dir / "area_work" / area_input.area_slug if snapshot_layout else output_dir / area_id
    area_output.mkdir(parents=True, exist_ok=True)

    geojson_path = area_output / "original_pylovo_adapter_lines.geojson"
    comparison_png = area_output / "legacy_seed_vs_original_pylovo_adapter.png"
    summary_path = area_output / "pylovo_run_report.json"
    summary_md_path = area_output / "pylovo_run_report.md"

    features = adapter.line_features_geojson()
    geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
        encoding="utf-8",
    )

    rnm_stats = rnm_lite_stats(area_input)
    pylovo_stats = adapter.pylovo_stats()
    plot_comparison(area_input, adapter, comparison_png, rnm_stats, pylovo_stats)
    export_area_tables(area_output, area_input, adapter, rnm_stats, pylovo_stats)

    summary = {
        "area_id": area_id,
        "area_slug": area_input.area_slug,
        "status": "pylovo_install_cables_completed" if pylovo_error is None else "pylovo_install_cables_partial",
        "pylovo_error": pylovo_error,
        "input": {
            "road_node_count": int(len(area_input.road_nodes)),
            "road_edge_count": int(len(area_input.road_edges)),
            "demand_count": int(len(adapter.consumer_id_by_demand_id)),
            "connected_demand_count": int(len(adapter.consumer_id_by_demand_id) - len(adapter.unreachable_demands)),
            "unreachable_demand_count": int(len(adapter.unreachable_demands)),
            "transformer_anchor_source": adapter.transformer_anchor_source,
            "transformer_nearest_road_node": adapter.root_road_node_original,
        },
        "normal_pylovo_pipeline_status": normal_pipeline_status(),
        "pylovo": pylovo_stats,
        "legacy_seed_stage": rnm_stats,
        "outputs": {
            "geojson": str(geojson_path),
            "comparison_png": str(comparison_png),
            "summary_json": str(summary_path),
            "run_report_md": str(summary_md_path),
        },
        "data_mapping": data_mapping_notes(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_md_path.write_text(area_run_markdown(summary), encoding="utf-8")
    return summary


def load_area_input(area_id: str) -> AreaInput:
    area_slug = f"phase3_9_secondary_area_{area_id}"
    area_dir = AREA_WORK / area_slug
    routing_dir = area_dir / "routing"
    candidate_dir = resolve_candidate_dir(area_dir)
    required = [
        routing_dir / "road_graph_nodes.parquet",
        routing_dir / "road_graph_edges.parquet",
        routing_dir / "road_snap_points.parquet",
        routing_dir / "feeder_clusters.parquet",
        SNAPSHOT_ROOT / "lv_demand_points.parquet",
        candidate_dir / "electrical_nodes.parquet",
        candidate_dir / "electrical_edges.parquet",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing Phase 3.9 inputs for {area_id}:\n{joined}")

    road_nodes = pd.read_parquet(routing_dir / "road_graph_nodes.parquet")
    road_edges = pd.read_parquet(routing_dir / "road_graph_edges.parquet")
    road_snaps = pd.read_parquet(routing_dir / "road_snap_points.parquet")
    feeder_clusters = pd.read_parquet(routing_dir / "feeder_clusters.parquet")
    demand_points = pd.read_parquet(SNAPSHOT_ROOT / "lv_demand_points.parquet")
    demand_points = demand_points[demand_points["secondary_area_id"].astype(str).str.endswith(area_id)].copy()
    rnm_nodes = pd.read_parquet(candidate_dir / "electrical_nodes.parquet")
    rnm_edges = pd.read_parquet(candidate_dir / "electrical_edges.parquet")

    return AreaInput(
        area_id=area_id,
        area_slug=area_slug,
        routing_dir=routing_dir,
        candidate_dir=candidate_dir,
        road_nodes=road_nodes,
        road_edges=road_edges,
        road_snaps=road_snaps,
        feeder_clusters=feeder_clusters,
        demand_points=demand_points,
        rnm_nodes=rnm_nodes,
        rnm_edges=rnm_edges,
    )


def resolve_candidate_dir(area_dir: Path) -> Path:
    for relative in FALLBACK_CANDIDATE_RELATIVES:
        candidate_dir = area_dir / relative
        if (candidate_dir / "electrical_edges.parquet").exists() and (candidate_dir / "electrical_nodes.parquet").exists():
            return candidate_dir
    raise FileNotFoundError(f"No usable candidate directory found under {area_dir}")


class Phase39PyLoVoDatabaseAdapter:
    def __init__(self, area_input: AreaInput, pylovo: PyLoVoRuntime):
        self.area_input = area_input
        self.pylovo = pylovo
        self.plz = 390000
        self.kcid = 1
        self.bcid = 1
        self.inserted_lines: list[dict[str, Any]] = []
        self.saved_net_json: str | None = None
        self.saved_transformer_description: str | None = None
        self.powerflow_metrics: dict[str, Any] = {}
        self.used_road_edge_ids: set[str] = set()
        self.unreachable_demands: list[str] = []

        self.road_id_by_int: dict[int, str] = {}
        self.road_int_by_id: dict[str, int] = {}
        self.road_bng_by_int: dict[int, Point] = {}
        self.road_wgs_by_int: dict[int, tuple[float, float]] = {}
        self.consumer_id_by_demand_id: dict[str, int] = {}
        self.consumer_demand_by_id: dict[int, str] = {}
        self.consumer_bng_by_id: dict[int, Point] = {}
        self.consumer_wgs_by_id: dict[int, tuple[float, float]] = {}
        self.connection_by_consumer_id: dict[int, int] = {}
        self.vertices_dict: dict[int, float] = {}

        self.graph = self._build_graph()
        self.transformer_anchor_bng, self.transformer_anchor_source = self._choose_transformer_anchor()
        self.root_road_node_original = self._nearest_road_node(self.transformer_anchor_bng)
        self.ont_vertice_id = self.road_int_by_id[self.root_road_node_original]
        self.transformer_wgs = bng_point_to_wgs(self.transformer_anchor_bng)
        self.shortest_distances_m = nx.single_source_dijkstra_path_length(
            self.graph, self.root_road_node_original, weight="weight_m"
        )
        self.buildings_df = self._build_buildings()
        self.consumer_categories = pylovo.consumer_categories.copy()
        self.cables = self._equipment_to_cables()

    def _build_graph(self) -> nx.Graph:
        graph = nx.Graph()
        for index, row in enumerate(self.area_input.road_nodes.itertuples(index=False), start=1):
            road_id = str(row.road_node_id)
            point = Point(float(row.x), float(row.y))
            self.road_int_by_id[road_id] = index
            self.road_id_by_int[index] = road_id
            self.road_bng_by_int[index] = point
            self.road_wgs_by_int[index] = bng_point_to_wgs(point)
            graph.add_node(road_id, int_id=index, x=float(row.x), y=float(row.y))

        for row in self.area_input.road_edges.itertuples(index=False):
            start = str(row.from_road_node_id)
            end = str(row.to_road_node_id)
            length_m = finite_float(getattr(row, "length_m", None))
            if length_m is None or length_m <= 0:
                geom = wkb_to_geom(getattr(row, "geometry", None))
                length_m = float(geom.length) if geom else 1.0
            existing = graph.get_edge_data(start, end)
            if existing is None or length_m < float(existing.get("weight_m", math.inf)):
                graph.add_edge(
                    start,
                    end,
                    weight_m=float(length_m),
                    road_edge_id=str(row.road_edge_id),
                    geometry=wkb_to_geom(getattr(row, "geometry", None)),
                )
        return graph

    def _choose_transformer_anchor(self) -> tuple[Point, str]:
        preferred_roles = ["mv_anchor", "lv_transformer_bus", "lv_feeder_bus"]
        for role in preferred_roles:
            subset = self.area_input.rnm_nodes[self.area_input.rnm_nodes["bus_role"].astype(str) == role]
            for row in subset.itertuples(index=False):
                x = finite_float(getattr(row, "x", None))
                y = finite_float(getattr(row, "y", None))
                if x is not None and y is not None:
                    return Point(x, y), role
        first = self.area_input.road_nodes.iloc[0]
        return Point(float(first.x), float(first.y)), "fallback_first_road_node"

    def _nearest_road_node(self, point: Point) -> str:
        best_id = None
        best_distance = math.inf
        for int_id, road_point in self.road_bng_by_int.items():
            distance = point.distance(road_point)
            if distance < best_distance:
                best_distance = distance
                best_id = self.road_id_by_int[int_id]
        if best_id is None:
            raise ValueError("No road nodes available")
        return best_id

    def _build_buildings(self) -> pd.DataFrame:
        demand_by_id = {str(row.demand_point_id): row for row in self.area_input.demand_points.itertuples(index=False)}
        load_by_id = {
            str(row.demand_point_id): float(getattr(row, "estimated_p_kw", 0.0) or 0.0)
            for row in self.area_input.feeder_clusters.itertuples(index=False)
        }
        rows: list[dict[str, Any]] = []
        next_consumer_id = 1_000_001
        for snap in self.area_input.road_snaps.itertuples(index=False):
            demand_id = str(snap.demand_point_id)
            road_node_id = str(snap.nearest_road_node_id)
            if road_node_id not in self.shortest_distances_m:
                self.unreachable_demands.append(demand_id)
                continue
            consumer_id = next_consumer_id
            next_consumer_id += 1
            connection_id = self.road_int_by_id[road_node_id]
            demand_row = demand_by_id.get(demand_id)
            demand_point = geometry_point_from_row(demand_row) if demand_row is not None else None
            if demand_point is None:
                demand_point = geometry_point_from_row(snap)
            if demand_point is None:
                demand_point = self.road_bng_by_int[connection_id]
            snap_distance = finite_float(getattr(snap, "snap_distance_m", None), 0.0) or 0.0
            peak_kw = load_by_id.get(demand_id)
            if not peak_kw:
                if demand_row is not None:
                    peak_kw = (
                        finite_float(getattr(demand_row, "p_ev_capacity_kw", None))
                        or finite_float(getattr(demand_row, "p_base_kw", None))
                        or 7.0
                    )
                else:
                    peak_kw = 7.0
            peak_kw = max(float(peak_kw), 0.1)

            self.consumer_id_by_demand_id[demand_id] = consumer_id
            self.consumer_demand_by_id[consumer_id] = demand_id
            self.consumer_bng_by_id[consumer_id] = demand_point
            self.consumer_wgs_by_id[consumer_id] = bng_point_to_wgs(demand_point)
            self.connection_by_consumer_id[consumer_id] = connection_id

            connection_distance = float(self.shortest_distances_m[road_node_id])
            self.vertices_dict[connection_id] = connection_distance
            self.vertices_dict[consumer_id] = connection_distance + float(snap_distance)

            rows.append(
                {
                    "vertice_id": consumer_id,
                    "connection_point": connection_id,
                    "households_per_building": 1,
                    "type": "Public",
                    "peak_load_in_kw": peak_kw,
                    "demand_point_id": demand_id,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "vertice_id",
                "connection_point",
                "households_per_building",
                "type",
                "peak_load_in_kw",
                "demand_point_id",
            ],
        )

    def _equipment_to_cables(self) -> list[tuple[str, float, float, float]]:
        rows = []
        cables = self.pylovo.equipment_data[self.pylovo.equipment_data["typ"].astype(str) == "Cable"]
        for row in cables.itertuples(index=False):
            name = str(getattr(row, "name"))
            if not name.startswith(("NAYY_4", "NYY_4")):
                continue
            rows.append(
                (
                    name,
                    float(getattr(row, "r_mohm_per_km")) / 1000.0,
                    float(getattr(row, "x_mohm_per_km")) / 1000.0,
                    float(getattr(row, "max_i_a")) / 1000.0,
                )
            )
        return rows

    def get_list_from_plz(self, plz: int) -> list[tuple[int, int]]:
        return [(self.kcid, self.bcid)]

    def get_vertices_from_bcid(self, plz: int, kcid: int, bcid: int) -> tuple[dict[int, float], int]:
        return dict(sorted(self.vertices_dict.items(), key=lambda item: item[1])), self.ont_vertice_id

    def get_buildings_from_bcid(self, plz: int, kcid: int, bcid: int) -> pd.DataFrame:
        return self.buildings_df.copy()

    def get_consumer_categories(self) -> pd.DataFrame:
        return self.consumer_categories.copy()

    def fetch_cables(self) -> list[tuple[str, float, float, float]]:
        return list(self.cables)

    def get_ont_geom_from_bcid(self, plz: int, kcid: int, bcid: int) -> tuple[float, float]:
        return self.transformer_wgs

    def get_transformer_rated_power_from_bcid(self, plz: int, kcid: int, bcid: int) -> int:
        return 630

    def get_node_geom(self, vid: int) -> tuple[float, float]:
        if vid in self.road_wgs_by_int:
            return self.road_wgs_by_int[vid]
        if vid in self.consumer_wgs_by_id:
            return self.consumer_wgs_by_id[vid]
        raise KeyError(f"Unknown node id for geodata: {vid}")

    def get_vertices_from_connection_points(self, connection: list[int]) -> list[int]:
        wanted = set(int(node) for node in connection)
        return [consumer for consumer, point in self.connection_by_consumer_id.items() if point in wanted]

    def get_path_to_bus(self, vertice: int, ont: int) -> list[int]:
        if vertice in self.consumer_demand_by_id:
            connection_id = self.connection_by_consumer_id[vertice]
            return [vertice] + self._road_path(connection_id, ont, track_edges=False)
        return self._road_path(int(vertice), int(ont), track_edges=True)

    def _road_path(self, start_int: int, end_int: int, track_edges: bool) -> list[int]:
        start = self.road_id_by_int[start_int]
        end = self.road_id_by_int[end_int]
        path = nx.shortest_path(self.graph, start, end, weight="weight_m")
        if track_edges:
            for left, right in zip(path, path[1:]):
                data = self.graph.get_edge_data(left, right) or {}
                edge_id = data.get("road_edge_id")
                if edge_id:
                    self.used_road_edge_ids.add(str(edge_id))
        return [self.road_int_by_id[node] for node in path]

    def insert_lines(
        self,
        geom: list[tuple[float, float]],
        plz: int,
        bcid: int,
        kcid: int,
        line_name: str,
        std_type: str,
        from_bus: int,
        to_bus: int,
        length_km: float,
    ) -> None:
        category = "feeder"
        if int(to_bus) in self.consumer_demand_by_id or int(from_bus) in self.consumer_demand_by_id:
            category = "service"
        elif int(from_bus) == self.ont_vertice_id or int(to_bus) == self.ont_vertice_id:
            category = "transformer_to_feeder"
        self.inserted_lines.append(
            {
                "line_name": line_name,
                "std_type": std_type,
                "from_bus": int(from_bus),
                "to_bus": int(to_bus),
                "category": category,
                "length_km": float(length_km),
                "geometry_wgs84": [(float(x), float(y)) for x, y in geom],
            }
        )

    def save_pp_net_with_json(self, plz: int, kcid: int, bcid: int, json_string: str, transformer_description: str) -> None:
        self.saved_net_json = json_string
        self.saved_transformer_description = transformer_description
        self.powerflow_metrics = pandapower_metrics_from_json(json_string)

    def __del__(self) -> None:
        pass

    def line_features_geojson(self) -> list[dict[str, Any]]:
        features = []
        for row in self.inserted_lines:
            coords = row["geometry_wgs84"]
            if len(coords) < 2:
                continue
            props = {key: value for key, value in row.items() if key != "geometry_wgs84"}
            demand_id = self.consumer_demand_by_id.get(int(row["to_bus"])) or self.consumer_demand_by_id.get(int(row["from_bus"]))
            if demand_id:
                props["demand_point_id"] = demand_id
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": mapping(LineString(coords)),
                }
            )
        return features

    def pylovo_stats(self) -> dict[str, Any]:
        by_category: dict[str, dict[str, float | int]] = {}
        for row in self.inserted_lines:
            cat = row["category"]
            bucket = by_category.setdefault(cat, {"line_count": 0, "length_m": 0.0})
            bucket["line_count"] = int(bucket["line_count"]) + 1
            bucket["length_m"] = float(bucket["length_m"]) + float(row["length_km"]) * 1000.0
        feeder_geoms = [
            wgs_line_to_bng(row["geometry_wgs84"])
            for row in self.inserted_lines
            if row["category"] in {"feeder", "transformer_to_feeder"}
        ]
        feeder_geoms = [geom for geom in feeder_geoms if not geom.is_empty and geom.length > 0]
        directness_values = [edge_directness(geom) for geom in feeder_geoms]
        feeder_length = sum(
            float(row["length_km"]) * 1000.0
            for row in self.inserted_lines
            if row["category"] in {"feeder", "transformer_to_feeder"}
        )
        return {
            "adapter_kind": "original_pylovo_install_cables_with_phase39_fake_database",
            "line_count": int(len(self.inserted_lines)),
            "feeder_line_count": int(sum(1 for row in self.inserted_lines if row["category"] != "service")),
            "service_line_count": int(sum(1 for row in self.inserted_lines if row["category"] == "service")),
            "total_length_m": round(sum(float(row["length_km"]) * 1000.0 for row in self.inserted_lines), 3),
            "feeder_length_m": round(feeder_length, 3),
            "service_length_m": round(
                sum(float(row["length_km"]) * 1000.0 for row in self.inserted_lines if row["category"] == "service"),
                3,
            ),
            "chord_crossing_count": int(count_line_crossings(feeder_geoms)),
            "average_edge_directness": finite_metric(np.nanmean(directness_values)) if directness_values else None,
            "max_edge_directness": finite_metric(np.nanmax(directness_values)) if directness_values else None,
            "connected_demand_count": int(len(self.consumer_id_by_demand_id) - len(self.unreachable_demands)),
            "total_demand_count": int(len(self.consumer_id_by_demand_id)),
            "disconnected_demand_count": int(len(self.unreachable_demands)),
            "by_category": by_category,
            "transformer_description": self.saved_transformer_description,
            "saved_net_json_available": self.saved_net_json is not None,
            "retained_road_edges_used": int(len(self.used_road_edge_ids)),
            **self.powerflow_metrics,
        }


class PrintLogger:
    def __init__(self, name: str):
        self.name = name

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        safe_print(f"  [{self.name}] {msg}")

    def warning(self, msg: str) -> None:
        safe_print(f"  [{self.name}] warning: {msg}")

    def error(self, msg: str) -> None:
        safe_print(f"  [{self.name}] error: {msg}")


def rnm_lite_stats(area_input: AreaInput) -> dict[str, Any]:
    line_rows = area_input.rnm_edges[area_input.rnm_edges["element_type"].astype(str) == "line"].copy()
    service_rows = area_input.rnm_edges[area_input.rnm_edges["element_type"].astype(str) == "service"].copy()
    geoms = [wkb_to_geom(value) for value in line_rows["geometry"].tolist()]
    nonempty = [geom for geom in geoms if geom is not None and not geom.is_empty and geom.length > 0]
    crossing_count = count_line_crossings(nonempty)
    directness_values = [edge_directness(geom) for geom in nonempty]
    connected_demands = set(
        str(value)
        for value in area_input.rnm_nodes.get("linked_demand_point_id", pd.Series(dtype=object)).dropna().tolist()
        if str(value) and str(value) != "None"
    )
    total_demands = int(len(area_input.road_snaps))
    powerflow = rnm_powerflow_metrics(area_input)
    return {
        "candidate_path": str(area_input.candidate_dir),
        "node_count": int(len(area_input.rnm_nodes)),
        "feeder_line_count": int(len(line_rows)),
        "service_edge_count": int(len(service_rows)),
        "feeder_length_m": round(float(line_rows["length_km"].fillna(0).sum()) * 1000.0, 3),
        "nonempty_geometry_count": int(len(nonempty)),
        "endpoint_chord_crossing_count": int(crossing_count),
        "average_edge_directness": finite_metric(np.nanmean(directness_values)) if directness_values else None,
        "max_edge_directness": finite_metric(np.nanmax(directness_values)) if directness_values else None,
        "disconnected_demand_count": int(max(total_demands - len(connected_demands), 0)),
        **powerflow,
    }


def rnm_powerflow_metrics(area_input: AreaInput) -> dict[str, Any]:
    path = area_input.candidate_dir / "base_powerflow_results.parquet"
    if not path.exists():
        return {
            "pandapower_converged": None,
            "min_voltage_pu": None,
            "max_line_loading_percent": None,
            "max_transformer_loading_percent": None,
        }
    df = pd.read_parquet(path)
    if df.empty:
        return {
            "pandapower_converged": None,
            "min_voltage_pu": None,
            "max_line_loading_percent": None,
            "max_transformer_loading_percent": None,
        }
    row = df.iloc[0]
    return {
        "pandapower_converged": bool(row.get("converged")) if pd.notna(row.get("converged")) else None,
        "min_voltage_pu": finite_metric(row.get("v_min_pu")),
        "max_voltage_pu": finite_metric(row.get("v_max_pu")),
        "max_line_loading_percent": finite_metric(row.get("line_loading_max_percent")),
        "max_transformer_loading_percent": finite_metric(row.get("trafo_loading_max_percent")),
    }


def pandapower_metrics_from_json(json_string: str) -> dict[str, Any]:
    try:
        import pandapower as pp

        net = pp.from_json_string(json_string)
    except Exception as exc:
        return {
            "pandapower_converged": None,
            "min_voltage_pu": None,
            "max_voltage_pu": None,
            "max_line_loading_percent": None,
            "max_transformer_loading_percent": None,
            "powerflow_metric_error": repr(exc),
        }
    metrics = {
        "pandapower_converged": bool(getattr(net, "converged", False)),
        "min_voltage_pu": None,
        "max_voltage_pu": None,
        "max_line_loading_percent": None,
        "max_transformer_loading_percent": None,
    }
    if hasattr(net, "res_bus") and not net.res_bus.empty:
        metrics["min_voltage_pu"] = finite_metric(net.res_bus["vm_pu"].min())
        metrics["max_voltage_pu"] = finite_metric(net.res_bus["vm_pu"].max())
    if hasattr(net, "res_line") and not net.res_line.empty and "loading_percent" in net.res_line:
        metrics["max_line_loading_percent"] = finite_metric(net.res_line["loading_percent"].max())
    if hasattr(net, "res_trafo") and not net.res_trafo.empty and "loading_percent" in net.res_trafo:
        metrics["max_transformer_loading_percent"] = finite_metric(net.res_trafo["loading_percent"].max())
    return metrics


def export_area_tables(
    area_output: Path,
    area_input: AreaInput,
    adapter: Phase39PyLoVoDatabaseAdapter,
    rnm_stats: dict[str, Any],
    pylovo_stats: dict[str, Any],
) -> None:
    nodes_df = pylovo_nodes_dataframe(adapter)
    all_edges_df = pylovo_edges_dataframe(adapter)
    feeder_df = all_edges_df[all_edges_df["edge_category"] == "feeder"].copy()
    service_df = all_edges_df[all_edges_df["edge_category"] == "service"].copy()
    transformer_df = all_edges_df[all_edges_df["edge_category"] == "transformer_to_feeder"].copy()
    summary_df = pd.DataFrame(
        [
            {
                "secondary_area_id": f"phase3_9_secondary_area:{area_input.area_id}",
                "area_id": area_input.area_id,
                "source_candidate_dir": str(area_input.candidate_dir),
                **flatten_metrics("rnm", rnm_stats),
                **flatten_metrics("pylovo", pylovo_stats),
            }
        ]
    )
    nodes_df.to_parquet(area_output / "pylovo_nodes.parquet", index=False)
    feeder_df.to_parquet(area_output / "pylovo_edges.parquet", index=False)
    service_df.to_parquet(area_output / "pylovo_service_connectors.parquet", index=False)
    transformer_df.to_parquet(area_output / "pylovo_transformer_links.parquet", index=False)
    summary_df.to_parquet(area_output / "pylovo_candidate_summary.parquet", index=False)


def pylovo_nodes_dataframe(adapter: Phase39PyLoVoDatabaseAdapter) -> pd.DataFrame:
    rows = [
        {
            "pylovo_node_id": adapter.ont_vertice_id,
            "node_role": "transformer_anchor_snapped_road_node",
            "x": adapter.road_bng_by_int[adapter.ont_vertice_id].x,
            "y": adapter.road_bng_by_int[adapter.ont_vertice_id].y,
            "lon": adapter.road_wgs_by_int[adapter.ont_vertice_id][0],
            "lat": adapter.road_wgs_by_int[adapter.ont_vertice_id][1],
            "linked_demand_point_id": None,
            "geometry": adapter.road_bng_by_int[adapter.ont_vertice_id].wkb,
        }
    ]
    endpoint_ids = set()
    for line in adapter.inserted_lines:
        endpoint_ids.add(int(line["from_bus"]))
        endpoint_ids.add(int(line["to_bus"]))
    for node_id in sorted(endpoint_ids):
        if node_id in adapter.road_bng_by_int:
            point = adapter.road_bng_by_int[node_id]
            lon, lat = adapter.road_wgs_by_int[node_id]
            role = "road_connection_node"
            demand_id = None
        elif node_id in adapter.consumer_bng_by_id:
            point = adapter.consumer_bng_by_id[node_id]
            lon, lat = adapter.consumer_wgs_by_id[node_id]
            role = "demand_consumer_node"
            demand_id = adapter.consumer_demand_by_id.get(node_id)
        else:
            continue
        rows.append(
            {
                "pylovo_node_id": node_id,
                "node_role": role,
                "x": point.x,
                "y": point.y,
                "lon": lon,
                "lat": lat,
                "linked_demand_point_id": demand_id,
                "geometry": point.wkb,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["pylovo_node_id", "node_role"])


def pylovo_edges_dataframe(adapter: Phase39PyLoVoDatabaseAdapter) -> pd.DataFrame:
    rows = []
    for index, line in enumerate(adapter.inserted_lines):
        geom = wgs_line_to_bng(line["geometry_wgs84"])
        rows.append(
            {
                "pylovo_edge_id": f"{adapter.area_input.area_id}:pylovo_edge:{index:04d}",
                "from_node_id": int(line["from_bus"]),
                "to_node_id": int(line["to_bus"]),
                "edge_category": line["category"],
                "line_name": line["line_name"],
                "std_type": line["std_type"],
                "length_km": float(line["length_km"]),
                "geometry_length_m": float(geom.length) if not geom.is_empty else None,
                "edge_directness": edge_directness(geom),
                "linked_demand_point_id": adapter.consumer_demand_by_id.get(int(line["to_bus"]))
                or adapter.consumer_demand_by_id.get(int(line["from_bus"])),
                "route_truth_status": "pylovo_backed_road_graph_route_not_observed_ukpn_cable_truth"
                if line["category"] != "service"
                else "pylovo_service_connector_from_road_node_to_demand_not_observed_service_truth",
                "geometry": geom.wkb if not geom.is_empty else None,
                "geometry_wgs84_json": json.dumps(line["geometry_wgs84"]),
            }
        )
    return pd.DataFrame(rows)


def area_run_markdown(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# PyLoVo-backed pilot run: {summary['area_id']}",
            "",
            f"- Status: `{summary['status']}`",
            f"- Demand connected: {summary['input']['connected_demand_count']}/{summary['input']['demand_count']}",
            f"- Legacy seed crossings: {summary['legacy_seed_stage']['endpoint_chord_crossing_count']}",
            f"- PyLoVo crossings: {summary['pylovo'].get('chord_crossing_count')}",
            f"- PyLoVo pandapower converged: {summary['pylovo'].get('pandapower_converged')}",
            f"- Legacy seed pandapower converged: {summary['legacy_seed_stage'].get('pandapower_converged')}",
            f"- Transformer anchor source: `{summary['input']['transformer_anchor_source']}`",
            "",
            "This is original PyLoVo cable installation executed through the Phase 3.9 data adapter, not a full official PyLoVo PostGIS workflow and not hidden UKPN cable truth.",
            "",
        ]
    )


def flatten_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            flat[f"{prefix}_{key}"] = value
    return flat


def count_line_crossings(lines: list[LineString]) -> int:
    count = 0
    for i, left in enumerate(lines):
        for right in lines[i + 1 :]:
            if not left.bounds or not right.bounds:
                continue
            if not bounds_overlap(left.bounds, right.bounds):
                continue
            inter = left.intersection(right)
            if inter.is_empty:
                continue
            if inter.geom_type in {"Point", "MultiPoint"} and not shares_endpoint(left, right):
                count += 1
            elif inter.geom_type in {"LineString", "MultiLineString"}:
                count += 1
    return count


def bounds_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def shares_endpoint(left: LineString, right: LineString) -> bool:
    left_ends = {tuple(left.coords[0]), tuple(left.coords[-1])}
    right_ends = {tuple(right.coords[0]), tuple(right.coords[-1])}
    return bool(left_ends & right_ends)


def plot_comparison(
    area_input: AreaInput,
    adapter: Phase39PyLoVoDatabaseAdapter,
    output_path: Path,
    rnm_stats: dict[str, Any],
    pylovo_stats: dict[str, Any],
) -> None:
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_facecolor("#0b1020")

    for geom in (wkb_to_geom(value) for value in area_input.road_edges["geometry"].tolist()):
        if geom is not None and not geom.is_empty:
            x, y = geom.xy
            ax.plot(x, y, color="#c8d3df", linewidth=0.6, alpha=0.25, zorder=1)

    for geom in (
        wkb_to_geom(value)
        for value in area_input.rnm_edges.loc[area_input.rnm_edges["element_type"].astype(str) == "line", "geometry"].tolist()
    ):
        if geom is not None and not geom.is_empty and geom.length > 0:
            x, y = geom.xy
            ax.plot(x, y, color="#ff8a35", linewidth=1.1, alpha=0.45, zorder=2)

    category_style = {
        "service": ("#80ffb4", 0.55, 0.8),
        "feeder": ("#4db8ff", 0.95, 2.0),
        "transformer_to_feeder": ("#e8f36a", 1.0, 2.3),
    }
    for line in adapter.inserted_lines:
        geom = wgs_line_to_bng(line["geometry_wgs84"])
        if geom.is_empty:
            continue
        color, alpha, width = category_style.get(line["category"], ("#4db8ff", 0.9, 1.5))
        x, y = geom.xy
        ax.plot(x, y, color=color, linewidth=width, alpha=alpha, zorder=4 if line["category"] != "service" else 3)

    if adapter.consumer_bng_by_id:
        xs = [point.x for point in adapter.consumer_bng_by_id.values()]
        ys = [point.y for point in adapter.consumer_bng_by_id.values()]
        ax.scatter(xs, ys, s=18, color="#ff5277", edgecolor="#ffffff", linewidth=0.3, zorder=5, label="Phase 3.9 demand")

    ax.scatter(
        [adapter.transformer_anchor_bng.x],
        [adapter.transformer_anchor_bng.y],
        marker="*",
        s=220,
        color="#fff36a",
        edgecolor="#161616",
        linewidth=0.8,
        zorder=6,
        label="Transformer anchor",
    )

    ax.set_title(f"{area_input.area_id}: legacy seed bootstrap vs original PyLoVo cable installer adapter", color="#f7fbff")
    ax.set_xlabel("British National Grid x (m)", color="#c5d2e5")
    ax.set_ylabel("British National Grid y (m)", color="#c5d2e5")
    ax.tick_params(colors="#91a4bd")
    for spine in ax.spines.values():
        spine.set_color("#52627a")
    ax.grid(color="#23324a", linewidth=0.4, alpha=0.35)
    ax.axis("equal")

    legend_lines = [
        ("Road graph", "#c8d3df"),
        ("Legacy seed feeder geometry", "#ff8a35"),
        ("Original PyLoVo feeder/backbone", "#4db8ff"),
        ("Original PyLoVo service connectors", "#80ffb4"),
        ("Transformer-to-feeder", "#e8f36a"),
    ]
    handles = [plt.Line2D([0], [0], color=color, lw=2, label=label) for label, color in legend_lines]
    handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff5277", markersize=6, label="Demand"))
    handles.append(plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#fff36a", markersize=12, label="Transformer"))
    legend = ax.legend(handles=handles, loc="upper right", framealpha=0.9, facecolor="#101827", edgecolor="#34415a")
    for text in legend.get_texts():
        text.set_color("#e9f1ff")

    note = (
        f"Legacy seed: {rnm_stats['feeder_line_count']} feeder lines, "
        f"{rnm_stats['feeder_length_m']:.0f} m, "
        f"{rnm_stats['endpoint_chord_crossing_count']} chord crossings\n"
        f"PyLoVo original code: {pylovo_stats['feeder_line_count']} feeder/backbone lines, "
        f"{pylovo_stats['feeder_length_m']:.0f} m feeder, "
        f"{pylovo_stats['service_line_count']} service connectors\n"
        "Adapter limit: our inputs are EV/demand snap points plus road graph, not PyLoVo's full building/postcode/PostGIS source schema."
    )
    ax.text(
        0.01,
        0.01,
        note,
        transform=ax.transAxes,
        color="#e9f1ff",
        fontsize=10,
        va="bottom",
        ha="left",
        bbox={"facecolor": "#111827", "edgecolor": "#2c3b55", "alpha": 0.92, "pad": 8},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def wkb_to_geom(value: Any):
    if value is None:
        return None
    if hasattr(value, "is_empty"):
        return value
    try:
        return wkb.loads(value)
    except Exception:
        return None


def geometry_point_from_row(row: Any) -> Point | None:
    x = finite_float(getattr(row, "x", None))
    y = finite_float(getattr(row, "y", None))
    if x is not None and y is not None:
        return Point(x, y)
    geom = wkb_to_geom(getattr(row, "geometry", None))
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Point":
        return geom
    return geom.centroid


def bng_point_to_wgs(point: Point) -> tuple[float, float]:
    lon, lat = TO_WGS84.transform(point.x, point.y)
    return float(lon), float(lat)


def wgs_line_to_bng(coords: list[tuple[float, float]]) -> LineString:
    if len(coords) < 2:
        return LineString()
    return LineString([TO_BNG.transform(float(lon), float(lat)) for lon, lat in coords])


def finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def finite_metric(value: Any) -> float | None:
    number = finite_float(value)
    if number is None:
        return None
    return round(float(number), 6)


def edge_directness(geom: LineString | None) -> float | None:
    if geom is None or geom.is_empty or geom.length <= 0:
        return None
    coords = list(geom.coords)
    if len(coords) < 2:
        return None
    straight = Point(coords[0]).distance(Point(coords[-1]))
    return finite_metric(straight / float(geom.length))


def normal_pipeline_status() -> dict[str, Any]:
    return {
        "status": "not_runnable_from_phase39_files_without_adapter",
        "reason": (
            "PyLoVo's official constructor/generation workflow requires a populated PostgreSQL/PostGIS/pgRouting "
            "database with postcode, buildings_tem, ways_tem, ways_tem_vertices_pgr, grid_result, "
            "consumer_categories, equipment_data, and transformer_positions tables. Phase 3.9 currently provides "
            "London parquet/JSON outputs and a retained road graph, but not PyLoVo's full German-style postcode/"
            "building/raw ways schema."
        ),
        "what_was_run": (
            "The original PyLoVo GridGenerator.install_cables and CableInstaller were executed with a Phase 3.9 "
            "fake database adapter that supplies equivalent method calls from our road graph and demand snap data."
        ),
    }


def data_mapping_notes() -> list[str]:
    return [
        "PyLoVo consumer/building vertices are mapped from Phase 3.9 demand points.",
        "PyLoVo connection points are mapped from road_snap_points.nearest_road_node_id.",
        "PyLoVo ways_tem/pgRouting paths are mapped from road_graph_nodes and road_graph_edges shortest paths.",
        "The transformer/Ortsnetztrafo anchor is mapped from the Phase 3.9 candidate mv_anchor, snapped to the nearest retained road node.",
        "Loads are mapped from feeder_clusters.estimated_p_kw, with Phase 3.9 demand power as fallback.",
        "This is a real PyLoVo cable-installer run, but not a full official PyLoVo DB constructor run.",
    ]


def write_report(summaries: list[dict[str, Any]], manifest_path: Path) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 3.9 Original PyLoVo Adapter Run",
        "",
        "## What ran",
        "",
        "The isolated environment installed the local `data/pylovo-main/pylovo-main` package and executed PyLoVo's original `GridGenerator.install_cables()` / `CableInstaller` path. The only substitution is a fake database adapter that answers PyLoVo's database methods from Phase 3.9 parquet files.",
        "",
        "The official PyLoVo constructor/generator was not run end to end because it requires a populated PostgreSQL/PostGIS/pgRouting schema with PyLoVo source tables. Phase 3.9 does not currently have those tables for London.",
        "",
        f"Manifest: `{manifest_path}`",
        "",
        "## Mapping",
        "",
    ]
    for note in data_mapping_notes():
        lines.append(f"- {note}")
    lines.extend(["", "## Area Results", ""])
    for summary in summaries:
        png = summary["outputs"]["comparison_png"]
        geojson = summary["outputs"]["geojson"]
        lines.extend(
            [
                f"### {summary['area_id']}",
                "",
                f"- Status: `{summary['status']}`",
                f"- Inputs: {summary['input']['road_node_count']} road nodes, {summary['input']['road_edge_count']} road edges, {summary['input']['demand_count']} demand points.",
                f"- Legacy seed bootstrap: {summary['legacy_seed_stage']['feeder_line_count']} feeder lines, {summary['legacy_seed_stage']['feeder_length_m']:.1f} m, {summary['legacy_seed_stage']['endpoint_chord_crossing_count']} crossings.",
                f"- Original PyLoVo adapter: {summary['pylovo']['feeder_line_count']} feeder/backbone lines, {summary['pylovo']['service_line_count']} service connectors, {summary['pylovo']['feeder_length_m']:.1f} m feeder/backbone, {summary['pylovo']['service_length_m']:.1f} m service.",
                f"- Transformer anchor source: `{summary['input']['transformer_anchor_source']}` snapped to `{summary['input']['transformer_nearest_road_node']}`.",
                f"- GeoJSON: `{geojson}`",
                f"- Visual comparison: `{png}`",
                "",
            ]
        )
        if summary.get("pylovo_error"):
            lines.extend([f"- PyLoVo error: `{summary['pylovo_error']}`", ""])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
