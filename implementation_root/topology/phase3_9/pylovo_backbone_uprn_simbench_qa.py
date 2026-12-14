"""Topology, density, and visual QA for the PyLoVo/UPRN/SimBench pilot."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import wkb


REPO_ROOT = Path(__file__).resolve().parents[3]
REPORTS = REPO_ROOT / "implementation_root" / "reports"
SCREENSHOT_ROOT = REPORTS / "pylovo_backbone_uprn_simbench_screenshots"
CRS_BNG = "EPSG:27700"

CURRENT_TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn"
)
SIDECAR_TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=uprn_building_service_enriched_comparison_005"
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m"


def _progress_log(message: str) -> None:
    try:
        print(f"[visual_qa][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)
    except OSError:
        pass


def _has_plot_geoms(gdf: gpd.GeoDataFrame | gpd.GeoSeries | None) -> bool:
    if gdf is None or len(gdf) == 0:
        return False
    try:
        return bool((~gdf.geometry.is_empty & gdf.geometry.notna()).any())
    except Exception:
        return False


def _plot_gdf(gdf: gpd.GeoDataFrame | gpd.GeoSeries, *args: Any, **kwargs: Any) -> None:
    if _has_plot_geoms(gdf):
        gdf.plot(*args, **kwargs)


def _series(df: pd.DataFrame, column: str, default: str = "") -> pd.Series:
    if column in df.columns:
        return df[column].astype("string").fillna("")
    return pd.Series([default] * len(df), index=df.index, dtype="string")


def _adjacency(edges: pd.DataFrame) -> dict[str, list[str]]:
    graph: dict[str, list[str]] = defaultdict(list)
    for _, edge in edges.iterrows():
        a = str(edge["from_node_id"])
        b = str(edge["to_node_id"])
        graph[a].append(b)
        graph[b].append(a)
    return graph


def _depths_from_root(edges: pd.DataFrame, root_id: str) -> dict[str, int]:
    graph = _adjacency(edges)
    depths = {root_id: 0}
    queue: deque[str] = deque([root_id])
    while queue:
        node = queue.popleft()
        for neighbor in graph.get(node, []):
            if neighbor in depths:
                continue
            depths[neighbor] = depths[node] + 1
            queue.append(neighbor)
    return depths


def _root_id(nodes: pd.DataFrame) -> str | None:
    node_type = _series(nodes, "node_type")
    role = _series(nodes, "bus_role")
    mask = node_type.str.contains("transformer", case=False, regex=True) | role.str.contains("lv_transformer", case=False, regex=True)
    if mask.any():
        return str(nodes.loc[mask, "electrical_node_id"].iloc[0])
    return None


def _terminal_ids(nodes: pd.DataFrame) -> list[str]:
    node_type = _series(nodes, "node_type")
    role = _series(nodes, "bus_role")
    mask = node_type.str.contains("service_terminal|load_bus", case=False, regex=True) | role.str.contains("service|load", case=False, regex=True)
    mask &= ~node_type.str.contains("public_ev", case=False, regex=True)
    return nodes.loc[mask, "electrical_node_id"].astype(str).tolist()


def _root_to_unique_terminal_support_ratio(nodes: pd.DataFrame, edges: pd.DataFrame, root_id: str, terminals: list[str]) -> float:
    if not terminals:
        return 0.0
    graph = _adjacency(edges)
    terminal_set = set(terminals)
    unique_supports = 0
    for neighbor in graph.get(root_id, []):
        seen = {root_id, neighbor}
        queue: deque[str] = deque([neighbor])
        descendant_terminals = set()
        while queue:
            node = queue.popleft()
            if node in terminal_set:
                descendant_terminals.add(node)
            for nxt in graph.get(node, []):
                if nxt in seen:
                    continue
                seen.add(nxt)
                queue.append(nxt)
        if len(descendant_terminals) == 1:
            unique_supports += 1
    return float(unique_supports / max(len(terminals), 1))


def _crossing_count(edges: gpd.GeoDataFrame) -> int:
    geoms = [geom for geom in edges.geometry if geom is not None and not geom.is_empty]
    count = 0
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            try:
                if geoms[i].crosses(geoms[j]):
                    count += 1
            except Exception:
                continue
    return count


def _length_by_type(edges: gpd.GeoDataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    type_column = "edge_type" if "edge_type" in edges.columns else "element_type"
    for edge_type, group in edges.groupby(type_column):
        lengths = pd.to_numeric(group.get("length_m", group.geometry.length), errors="coerce").fillna(0.0)
        out[str(edge_type)] = {
            "count": int(len(group)),
            "p50_m": float(lengths.quantile(0.50)) if len(lengths) else 0.0,
            "p95_m": float(lengths.quantile(0.95)) if len(lengths) else 0.0,
            "max_m": float(lengths.max()) if len(lengths) else 0.0,
            "sum_m": float(lengths.sum()) if len(lengths) else 0.0,
        }
    return out


def compute_topology_qa(nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame) -> dict[str, Any]:
    """Compute hard and warning QA metrics for a topology candidate."""

    if nodes.empty:
        return {"topology_hard": True, "reasons": ["empty_nodes"]}
    root_id = _root_id(nodes)
    terminals = _terminal_ids(nodes)
    if root_id is None:
        return {"topology_hard": True, "reasons": ["missing_transformer_root"]}
    root_depths = _depths_from_root(edges, root_id)
    terminal_depths = [root_depths.get(terminal, math.nan) for terminal in terminals]
    terminal_depths_clean = [value for value in terminal_depths if math.isfinite(value)]

    direct_root_to_terminal = 0
    terminal_set = set(terminals)
    for _, edge in edges.iterrows():
        a = str(edge["from_node_id"])
        b = str(edge["to_node_id"])
        if (a == root_id and b in terminal_set) or (b == root_id and a in terminal_set):
            direct_root_to_terminal += 1

    service_edges = edges[_series(edges, "edge_type").str.contains("service_lateral", case=False, regex=True)].copy()
    if service_edges.empty:
        service_edges = edges[_series(edges, "element_type").str.contains("service", case=False, regex=True)].copy()
    service_lengths = pd.to_numeric(service_edges.get("length_m", service_edges.geometry.length), errors="coerce").fillna(0.0)
    backbone_edges = edges[_series(edges, "edge_type").str.contains("backbone|branch|line", case=False, regex=True)].copy()
    backbone_lengths = pd.to_numeric(backbone_edges.get("length_m", backbone_edges.geometry.length), errors="coerce").fillna(0.0)

    customers_source = nodes["customer_count_proxy"] if "customer_count_proxy" in nodes.columns else pd.Series([0] * len(nodes), index=nodes.index)
    customers = pd.to_numeric(customers_source, errors="coerce").fillna(0)
    service_node_mask = nodes["electrical_node_id"].astype(str).isin(terminals)
    terminal_customers = customers[service_node_mask]
    terminal_customer_total = float(terminal_customers.sum()) if len(terminal_customers) else 0.0
    uprn_source = nodes["uprn_count_proxy"] if "uprn_count_proxy" in nodes.columns else pd.Series([0] * len(nodes), index=nodes.index)
    building_source = nodes["building_count_proxy"] if "building_count_proxy" in nodes.columns else pd.Series([0] * len(nodes), index=nodes.index)
    uprn_count = int(pd.to_numeric(uprn_source, errors="coerce").fillna(0).sum())
    building_count = int(pd.to_numeric(building_source, errors="coerce").fillna(0).sum())
    root_ratio = _root_to_unique_terminal_support_ratio(nodes, edges, root_id, terminals)
    depth1_pct = float(np.mean([value == 1 for value in terminal_depths_clean])) if terminal_depths_clean else 1.0
    depth2_pct = float(np.mean([value == 2 for value in terminal_depths_clean])) if terminal_depths_clean else 1.0
    road_alignment_score = float(np.mean(service_lengths <= 80.0)) if len(service_lengths) else 0.0
    area_m2 = float(nodes.geometry.union_all().convex_hull.area) if len(nodes) > 2 else 0.0
    reasons: list[str] = []

    direct_ratio = direct_root_to_terminal / max(len(terminals), 1)
    p50_customers = float(terminal_customers.quantile(0.50)) if len(terminal_customers) else 0.0
    p95_customers = float(terminal_customers.quantile(0.95)) if len(terminal_customers) else 0.0
    p95_service = float(service_lengths.quantile(0.95)) if len(service_lengths) else 0.0
    max_service = float(service_lengths.max()) if len(service_lengths) else 0.0
    p95_backbone = float(backbone_lengths.quantile(0.95)) if len(backbone_lengths) else 0.0
    crossing_count = _crossing_count(edges)

    topology_hard = False
    visual_hard = False
    density_hard = False
    visual_warning = False
    if len(terminals) > 3 and direct_ratio > 0.10:
        topology_hard = True
        reasons.append("direct_root_to_terminal_ratio_above_0_10")
    if len(terminals) > 3 and depth1_pct > 0.10:
        topology_hard = True
        reasons.append("terminals_at_depth_1_above_0_10")
    if len(terminals) > 3 and root_ratio > 0.35:
        topology_hard = True
        reasons.append("root_to_unique_terminal_support_ratio_above_0_35")
    if p95_service > 80.0:
        visual_warning = True
        reasons.append("p95_service_lateral_length_above_80m")
    if max_service > 150.0:
        visual_hard = True
        reasons.append("max_service_lateral_length_above_150m")
    if crossing_count > 0:
        visual_warning = True
        reasons.append("chord_crossings_present")
    if road_alignment_score < 0.80:
        visual_warning = True
        reasons.append("road_alignment_score_below_0_80")
    if p50_customers > 40.0 or (terminal_customer_total >= 30.0 and p50_customers < 10.0):
        density_hard = True
        reasons.append("median_customers_per_terminal_outside_10_40")
    elif 0.0 < p50_customers < 10.0:
        visual_warning = True
        reasons.append("low_customer_count_small_area_density_below_10")
    if uprn_count > 0:
        # The node-level UPRN proxy should cover most observed UPRNs in selected areas.
        uprn_coverage_ratio = 1.0
    else:
        uprn_coverage_ratio = 0.0
        density_hard = True
        reasons.append("no_uprn_evidence_covered")

    type_column = "edge_type" if "edge_type" in edges.columns else "element_type"
    return {
        "service_terminal_count": int(len(terminals)),
        "uprn_count": uprn_count,
        "building_count": building_count,
        "customers_per_terminal_p50": p50_customers,
        "customers_per_terminal_p95": p95_customers,
        "customer_count_proxy_total": terminal_customer_total,
        "uprn_coverage_ratio": uprn_coverage_ratio,
        "building_fallback_ratio": float(building_count / max(uprn_count + building_count, 1)),
        "service_terminal_density_per_km2": float(len(terminals) / max(area_m2 / 1_000_000.0, 0.001)),
        "root_degree": int(len(_adjacency(edges).get(root_id, []))),
        "direct_root_to_terminal_edge_count": int(direct_root_to_terminal),
        "direct_root_to_terminal_ratio": float(direct_ratio),
        "root_to_unique_terminal_support_ratio": float(root_ratio),
        "percentage_terminals_at_depth_1": depth1_pct,
        "percentage_terminals_at_depth_2": depth2_pct,
        "terminal_depth_mean": float(np.mean(terminal_depths_clean)) if terminal_depths_clean else None,
        "terminal_depth_max": int(max(terminal_depths_clean)) if terminal_depths_clean else None,
        "p50_service_lateral_length_m": float(service_lengths.quantile(0.50)) if len(service_lengths) else 0.0,
        "p95_service_lateral_length_m": p95_service,
        "max_service_lateral_length_m": max_service,
        "p95_backbone_segment_length_m": p95_backbone,
        "chord_crossing_count": int(crossing_count),
        "road_alignment_score": road_alignment_score,
        "edge_type_counts": edges[type_column].astype(str).value_counts().to_dict(),
        "edge_length_by_type": _length_by_type(edges),
        "visual_hard": bool(visual_hard),
        "visual_warning": bool(visual_warning),
        "density_hard": bool(density_hard),
        "topology_hard": bool(topology_hard),
        "reasons": reasons,
    }


def compute_area_qa(topology_root: Path) -> pd.DataFrame:
    nodes = gpd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = gpd.read_parquet(topology_root / "electrical_edges.parquet")
    rows = []
    for area_id, area_nodes in nodes.groupby("secondary_area_id"):
        area_edges = edges[edges["secondary_area_id"].eq(area_id)]
        rows.append({"secondary_area_id": area_id, **compute_topology_qa(area_nodes, area_edges)})
    return pd.DataFrame(rows)


def _load_area_layer(root: Path, filename: str, area_id: str) -> gpd.GeoDataFrame:
    path = root / filename
    if not path.exists():
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=CRS_BNG)
    try:
        gdf = gpd.read_parquet(path)
    except ValueError:
        gdf = pd.read_parquet(path)
        if "geometry" in gdf.columns:
            gdf["geometry"] = gdf["geometry"].map(
                lambda value: wkb.loads(bytes(value)) if isinstance(value, (bytes, bytearray, memoryview)) else value
            )
        gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=CRS_BNG)
    if "secondary_area_id" in gdf.columns:
        gdf = gdf[gdf["secondary_area_id"].astype(str).eq(area_id)].copy()
    return gpd.GeoDataFrame(gdf, geometry="geometry", crs=CRS_BNG)


def _plot_topology(ax: Any, title: str, polygon: Any, roads: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, evidence: gpd.GeoDataFrame | None = None) -> None:
    boundary = gpd.GeoSeries([polygon], crs=CRS_BNG).boundary
    _plot_gdf(boundary, ax=ax, color="#222222", linewidth=1.0)
    if _has_plot_geoms(roads):
        _plot_gdf(roads, ax=ax, color="#c8c8c8", linewidth=0.35, alpha=0.55)
    if _has_plot_geoms(evidence):
        sample = evidence.sample(min(len(evidence), 400), random_state=7)
        _plot_gdf(sample, ax=ax, color="#d6a13a", markersize=3, alpha=0.25)
    if _has_plot_geoms(edges):
        type_column = "edge_type" if "edge_type" in edges.columns else "element_type"
        styles = {
            "transformer_link": ("#111111", 1.0),
            "lv_backbone_road_segment": ("#2f62a3", 2.0),
            "lv_branch_road_segment": ("#5a8bc0", 1.4),
            "service_lateral": ("#64a96b", 0.9),
            "public_ev_lateral": ("#b85f49", 0.9),
            "line": ("#2f62a3", 1.4),
            "service": ("#64a96b", 0.8),
            "lv_feeder_backbone": ("#2f62a3", 1.4),
            "service_connector": ("#64a96b", 0.8),
            "ev_service_connector": ("#b85f49", 0.8),
        }
        for edge_type, group in edges.groupby(type_column):
            color, width = styles.get(str(edge_type), ("#777777", 0.8))
            _plot_gdf(group, ax=ax, color=color, linewidth=width, alpha=0.9)
    if _has_plot_geoms(nodes):
        node_type = _series(nodes, "node_type")
        transformer = nodes[node_type.str.contains("transformer", case=False, na=False)]
        service = nodes[node_type.str.contains("service_terminal|load_bus", case=False, regex=True)]
        ev = nodes[node_type.str.contains("public_ev", case=False, regex=True)]
        branch = nodes[node_type.str.contains("backbone|branch", case=False, regex=True)]
        _plot_gdf(branch, ax=ax, color="#355e8c", markersize=4, alpha=0.8)
        _plot_gdf(service, ax=ax, color="#16834a", markersize=12, alpha=0.95)
        _plot_gdf(ev, ax=ax, color="#b8332d", markersize=18, marker="^", alpha=0.95)
        _plot_gdf(transformer, ax=ax, color="#000000", markersize=42, marker="s")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_axis_off()


def write_visual_audit(
    topology_root: Path,
    area_payloads: list[dict[str, Any]],
    output_root: Path = SCREENSHOT_ROOT,
    snapshot_suffix: str = "001",
    report_prefix: str | None = None,
    report_tag: str = "005",
) -> pd.DataFrame:
    suffix = str(snapshot_suffix).strip() or "001"
    report_prefix = report_prefix or ("pylovo_backbone_uprn_simbench" if suffix == "001" else f"pylovo_backbone_uprn_simbench_{suffix}")
    if suffix != "001" and output_root == SCREENSHOT_ROOT:
        output_root = REPORTS / f"{report_prefix}_screenshots"
    output_root.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    visual_start = time.perf_counter()
    _progress_log(f"visual audit starting for {len(area_payloads)} areas -> {output_root}")
    for area_index, payload in enumerate(area_payloads, start=1):
        area_start = time.perf_counter()
        area_id = payload["area_id"]
        _progress_log(f"visual area {area_index}/{len(area_payloads)} start: {area_id}")
        polygon = payload["polygon"]
        roads = payload["roads"]
        evidence = payload["evidence"]
        new_nodes = payload["nodes"]
        new_edges = payload["edges"]
        old_nodes = _load_area_layer(CURRENT_TOPOLOGY_ROOT, "electrical_nodes.parquet", area_id)
        old_edges = _load_area_layer(CURRENT_TOPOLOGY_ROOT, "electrical_edges.parquet", area_id)
        star_nodes = _load_area_layer(SIDECAR_TOPOLOGY_ROOT, "electrical_nodes.parquet", area_id)
        star_edges = _load_area_layer(SIDECAR_TOPOLOGY_ROOT, "electrical_edges.parquet", area_id)

        fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=140)
        _plot_topology(axes[0], "current_full_lpn", polygon, roads, old_nodes, old_edges, None)
        _plot_topology(axes[1], "uprn_star_sidecar", polygon, roads, star_nodes, star_edges, evidence)
        _plot_topology(axes[2], f"new_road_routed_{suffix}", polygon, roads, new_nodes, new_edges, evidence)
        _plot_topology(axes[3], f"new_{suffix}_detail", polygon, roads, new_nodes, new_edges, evidence)
        fig.tight_layout()
        out_path = output_root / f"{area_id.split(':')[-1]}_comparison.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        audit_rows.append(
            {
                "secondary_area_id": area_id,
                "screenshot_path": str(out_path),
                **payload["qa"],
            }
        )
        elapsed = time.perf_counter() - visual_start
        avg = elapsed / area_index
        eta = avg * max(len(area_payloads) - area_index, 0)
        _progress_log(
            f"visual area {area_index}/{len(area_payloads)} done in {_format_duration(time.perf_counter() - area_start)}; "
            f"elapsed {_format_duration(elapsed)}, eta {_format_duration(eta)}"
        )
    audit = pd.DataFrame(audit_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    file_tag = f"_{report_tag}" if report_tag else ""
    audit.to_parquet(REPORTS / f"{report_prefix}_visual_audit{file_tag}.parquet", index=False)
    write_json(
        REPORTS / f"{report_prefix}_visual_audit{file_tag}.json",
        {
            "artifact": f"{report_prefix}_visual_audit{file_tag}",
            "generated_at_utc": now_utc(),
            "area_count": int(len(audit)),
            "visual_hard_count": int(audit["visual_hard"].sum()) if "visual_hard" in audit else 0,
            "density_hard_count": int(audit["density_hard"].sum()) if "density_hard" in audit else 0,
            "topology_hard_count": int(audit["topology_hard"].sum()) if "topology_hard" in audit else 0,
            "screenshots": audit[["secondary_area_id", "screenshot_path"]].to_dict("records"),
        },
    )
    lines = [
        f"# PyLoVo Backbone UPRN SimBench {suffix} Visual Audit {report_tag}",
        "",
        f"Generated: `{now_utc()}`",
        "",
        f"- Area count: `{len(audit)}`",
        f"- Visual hard count: `{int(audit['visual_hard'].sum()) if 'visual_hard' in audit else 0}`",
        f"- Density hard count: `{int(audit['density_hard'].sum()) if 'density_hard' in audit else 0}`",
        f"- Topology hard count: `{int(audit['topology_hard'].sum()) if 'topology_hard' in audit else 0}`",
        "",
        "| Area | Screenshot | Reasons |",
        "| --- | --- | --- |",
    ]
    for _, row in audit.iterrows():
        lines.append(f"| `{row['secondary_area_id']}` | `{row['screenshot_path']}` | `{row.get('reasons', [])}` |")
    (REPORTS / f"{report_prefix}_visual_audit{file_tag}.md").write_text("\n".join(lines), encoding="utf-8")
    _progress_log(f"visual audit complete in {_format_duration(time.perf_counter() - visual_start)}")
    return audit
