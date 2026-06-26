"""Render large single-area thesis figures for PyLoVo/UPRN/SimBench topology evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from shapely import wkb
from shapely.geometry import Point


ROOT = Path(__file__).resolve().parents[1]
THESIS_FIG = ROOT / "thesis" / "diagrams" / "compiled"
CRS = "EPSG:27700"

CONTAINERS = ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=phase39_4_high_ev_repair_010" / "secondary_area_containers.parquet"
ROADS = ROOT / "data" / "processed" / "os" / "london" / "roads_london.parquet"
OLD_ROOT = ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn"
STAR_ROOT = ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=uprn_building_service_enriched_comparison_005"
NEW20_ROOT = ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=pylovo_backbone_uprn_simbench_20area_fix1"
NEW100_ROOT = ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=pylovo_backbone_uprn_simbench_100area_fix1_sleep1000_batch001_offset20"


def _geom(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return wkb.loads(bytes(value))
    return value


def load_gdf(path: Path) -> gpd.GeoDataFrame:
    df = pd.read_parquet(path)
    if "geometry" in df.columns:
        df["geometry"] = df["geometry"].map(_geom)
        return gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)
    if "area_geometry" in df.columns:
        df["geometry"] = df["area_geometry"].map(_geom)
        return gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)
    if {"x", "y"}.issubset(df.columns):
        return gpd.GeoDataFrame(df, geometry=[Point(float(x), float(y)) for x, y in zip(df["x"], df["y"])], crs=CRS)
    df["geometry"] = [None] * len(df)
    return gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)


def area_filter(gdf: gpd.GeoDataFrame, area_id: str) -> gpd.GeoDataFrame:
    if gdf.empty or "secondary_area_id" not in gdf.columns:
        return gdf.iloc[0:0].copy()
    return gdf[gdf["secondary_area_id"].astype(str).eq(area_id)].copy()


def plot_gdf(ax, gdf: gpd.GeoDataFrame, **kwargs) -> None:
    if gdf is None or gdf.empty:
        return
    valid = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if not valid.empty:
        valid.plot(ax=ax, **kwargs)


def clip_roads(area_poly, buffer_m: float = 80.0) -> gpd.GeoDataFrame:
    roads = load_gdf(ROADS)
    try:
        clip = area_poly.buffer(buffer_m)
        return roads[roads.intersects(clip)].copy()
    except Exception:
        return roads.iloc[0:0].copy()


def area_polygon(area_id: str):
    containers = load_gdf(CONTAINERS)
    row = containers[containers["secondary_area_id"].astype(str).eq(area_id)]
    if row.empty:
        return None
    return row.geometry.iloc[0]


def area_extent(*layers: gpd.GeoDataFrame, polygon=None, pad: float = 60.0):
    geoms = []
    if polygon is not None:
        geoms.append(polygon)
    for layer in layers:
        if layer is not None and not layer.empty:
            geoms.extend(layer.geometry.dropna().tolist())
    if not geoms:
        return None
    union = gpd.GeoSeries(geoms, crs=CRS).unary_union
    minx, miny, maxx, maxy = union.bounds
    width = max(maxx - minx, 1.0)
    height = max(maxy - miny, 1.0)
    pad = max(pad, 0.08 * max(width, height))
    return minx - pad, maxx + pad, miny - pad, maxy + pad


def set_extent(ax, extent):
    if extent:
        minx, maxx, miny, maxy = extent
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def split_new_layers(root: Path, area_id: str):
    nodes = area_filter(load_gdf(root / "electrical_nodes.parquet"), area_id)
    edges = area_filter(load_gdf(root / "electrical_edges.parquet"), area_id)
    terms = area_filter(load_gdf(root / "service_terminals.parquet"), area_id)
    evidence = area_filter(load_gdf(root / "evidence_points.parquet"), area_id)
    qa = area_filter(load_gdf(root / "topology_qa.parquet"), area_id) if (root / "topology_qa.parquet").exists() else gpd.GeoDataFrame()
    return nodes, edges, terms, evidence, qa


def split_old_layers(root: Path, area_id: str):
    nodes = area_filter(load_gdf(root / "electrical_nodes.parquet"), area_id)
    edges = area_filter(load_gdf(root / "electrical_edges.parquet"), area_id)
    terms = area_filter(load_gdf(root / "service_terminals.parquet"), area_id) if (root / "service_terminals.parquet").exists() else gpd.GeoDataFrame(geometry=[], crs=CRS)
    return nodes, edges, terms


def render_network(ax, polygon, roads, nodes, edges, terms=None, evidence=None, title="", detail=False):
    if polygon is not None:
        gpd.GeoSeries([polygon], crs=CRS).boundary.plot(ax=ax, color="#2c3e50", linewidth=1.4)
    plot_gdf(ax, roads, color="#d5dbdb", linewidth=0.45, alpha=0.55)
    if evidence is not None and not evidence.empty:
        plot_gdf(ax, evidence, color="#f5b041", markersize=3 if detail else 1.5, alpha=0.22)
    if not edges.empty:
        etype = edges["edge_type"] if "edge_type" in edges.columns else edges.get("element_type", pd.Series([""] * len(edges)))
        service = edges[etype.astype(str).str.contains("service|connector|lateral", case=False, regex=True, na=False)]
        branch = edges[etype.astype(str).str.contains("branch", case=False, regex=True, na=False)]
        backbone = edges[etype.astype(str).str.contains("backbone|line|feeder|lv_", case=False, regex=True, na=False)]
        other = edges.drop(index=service.index.union(branch.index).union(backbone.index), errors="ignore")
        plot_gdf(ax, backbone, color="#2166ac", linewidth=2.1 if detail else 1.4, alpha=0.95)
        plot_gdf(ax, branch, color="#4393c3", linewidth=1.8 if detail else 1.2, alpha=0.95)
        plot_gdf(ax, service, color="#1b9e77", linewidth=1.0 if detail else 0.75, alpha=0.90)
        plot_gdf(ax, other, color="#636363", linewidth=0.8, alpha=0.75)
    if not nodes.empty:
        ntype = nodes["node_type"] if "node_type" in nodes.columns else nodes.get("bus_role", pd.Series([""] * len(nodes)))
        root = nodes[ntype.astype(str).str.contains("transformer|lv_transformer", case=False, regex=True, na=False)]
        ev = nodes[ntype.astype(str).str.contains("ev", case=False, regex=True, na=False)]
        terminals = nodes[ntype.astype(str).str.contains("service_terminal|load", case=False, regex=True, na=False)]
        plot_gdf(ax, terminals, color="#008837", markersize=16 if detail else 9, alpha=0.95)
        plot_gdf(ax, ev, color="#d73027", markersize=28 if detail else 16, marker="^", alpha=0.95)
        plot_gdf(ax, root, color="#000000", markersize=45 if detail else 25, marker="s", alpha=0.98)
    if terms is not None and not terms.empty:
        plot_gdf(ax, terms, color="#008837", markersize=18 if detail else 10, alpha=0.85)
    ax.set_title(title, fontsize=13 if detail else 11, fontweight="bold")


def summarize_area(root: Path, area_id: str) -> dict:
    qa_path = root / "topology_qa.parquet"
    if not qa_path.exists():
        return {}
    qa = area_filter(load_gdf(qa_path), area_id)
    if qa.empty:
        return {}
    row = qa.iloc[0]
    keys = [
        "service_terminal_count",
        "uprn_count",
        "p95_service_lateral_length_m",
        "direct_root_to_terminal_ratio",
        "root_to_unique_terminal_support_ratio",
        "terminal_depth_mean",
        "visual_hard",
        "density_hard",
        "topology_hard",
    ]
    return {k: row.get(k) for k in keys}


def render_area_comparison(area_id: str, root: Path, out_name: str, subtitle: str = "") -> None:
    polygon = area_polygon(area_id)
    roads = clip_roads(polygon)
    old_nodes, old_edges, old_terms = split_old_layers(OLD_ROOT, area_id)
    star_nodes, star_edges, star_terms = split_old_layers(STAR_ROOT, area_id)
    new_nodes, new_edges, new_terms, evidence, qa = split_new_layers(root, area_id)
    extent = area_extent(old_nodes, old_edges, star_nodes, star_edges, new_nodes, new_edges, evidence, polygon=polygon, pad=70)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8))
    render_network(axes[0], polygon, roads, old_nodes, old_edges, old_terms, None, "Old sparse full-LPN")
    render_network(axes[1], polygon, roads, star_nodes, star_edges, star_terms, None, "UPRN sidecar / star check")
    render_network(axes[2], polygon, roads, new_nodes, new_edges, new_terms, evidence, "Fix1 road-routed hybrid", detail=True)
    for ax in axes:
        set_extent(ax, extent)
    title = area_id.replace("phase3_9_secondary_area:", "")
    metrics = summarize_area(root, area_id)
    metric_text = ""
    if metrics:
        metric_text = (
            f"terminals={int(metrics['service_terminal_count'])}, UPRN={int(metrics['uprn_count'])}, "
            f"p95 lateral={float(metrics['p95_service_lateral_length_m']):.1f} m, "
            f"direct-root={float(metrics['direct_root_to_terminal_ratio']):.2f}, "
            f"root-support={float(metrics['root_to_unique_terminal_support_ratio']):.2f}"
        )
    fig.suptitle(f"{title}: {subtitle}\n{metric_text}", fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.02,
        "Black square: transformer/root. Blue: shared LV feeder/backbone/branch. Green: service terminals/laterals. Red triangle: public EV node. Orange cloud: UPRN/building evidence.",
        ha="center",
        fontsize=10,
    )
    THESIS_FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0.05, 1, 0.92])
    plt.savefig(THESIS_FIG / out_name, dpi=240, bbox_inches="tight")
    plt.close()


def render_new_detail(area_id: str, root: Path, out_name: str, subtitle: str = "") -> None:
    polygon = area_polygon(area_id)
    roads = clip_roads(polygon)
    nodes, edges, terms, evidence, qa = split_new_layers(root, area_id)
    extent = area_extent(nodes, edges, evidence, polygon=polygon, pad=80)
    fig, ax = plt.subplots(1, 1, figsize=(11, 10.5))
    render_network(ax, polygon, roads, nodes, edges, terms, evidence, "Fix1 road-routed hybrid, detailed view", detail=True)
    set_extent(ax, extent)
    title = area_id.replace("phase3_9_secondary_area:", "")
    metrics = summarize_area(root, area_id)
    metric_lines = []
    if metrics:
        metric_lines = [
            f"Service terminals: {int(metrics['service_terminal_count'])}",
            f"UPRN evidence: {int(metrics['uprn_count'])}",
            f"P95 service lateral: {float(metrics['p95_service_lateral_length_m']):.1f} m",
            f"Direct root-terminal ratio: {float(metrics['direct_root_to_terminal_ratio']):.2f}",
            f"Root unique-support ratio: {float(metrics['root_to_unique_terminal_support_ratio']):.2f}",
            f"Hard gates V/D/T: {bool(metrics['visual_hard'])}/{bool(metrics['density_hard'])}/{bool(metrics['topology_hard'])}",
        ]
    ax.text(
        0.01,
        0.01,
        "\n".join(metric_lines),
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
        bbox=dict(fc="white", ec="#566573", alpha=0.88, boxstyle="round,pad=0.45"),
    )
    fig.suptitle(f"{title}: {subtitle}", fontsize=16, fontweight="bold", y=0.97)
    THESIS_FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(THESIS_FIG / out_name, dpi=260, bbox_inches="tight")
    plt.close()


def main() -> None:
    jobs = [
        ("comparison", "phase3_9_secondary_area:LPN-S000000006001", NEW20_ROOT, "fig4_20_area_006001_single_comparison.png", "original five-area diagnostic case"),
        ("comparison", "phase3_9_secondary_area:LPN-S000000006050", NEW20_ROOT, "fig4_21_area_006050_single_comparison.png", "base-load/electrical-calibration diagnostic case"),
        ("comparison", "phase3_9_secondary_area:LPN-S000000027119", NEW20_ROOT, "fig4_22_area_027119_single_comparison.png", "dense UPRN and public-EV stress case"),
        ("detail", "phase3_9_secondary_area:LPN-S000000006005", NEW20_ROOT, "fig4_23_area_006005_dense_detail.png", "high terminal-count 20-area Fix1 example"),
        ("detail", "phase3_9_secondary_area:LPN-S000000006071", NEW100_ROOT, "fig4_24_area_006071_100batch_dense_detail.png", "100-area batch dense successful example"),
        ("detail", "phase3_9_secondary_area:LPN-S000000006177", NEW100_ROOT, "fig4_25_area_006177_100batch_dense_detail.png", "100-area batch high-evidence example"),
        ("detail", "phase3_9_secondary_area:LPN-S000000006199", NEW100_ROOT, "fig4_26_area_006199_density_warning_detail.png", "density-warning example retained for review"),
        ("detail", "phase3_9_secondary_area:LPN-S000000006237", NEW100_ROOT, "fig4_27_area_006237_stress_failure_detail.png", "EV/stress violation example"),
    ]
    produced = []
    for mode, area_id, root, out, subtitle in jobs:
        if mode == "comparison":
            render_area_comparison(area_id, root, out, subtitle)
        else:
            render_new_detail(area_id, root, out, subtitle)
        produced.append({"area_id": area_id, "figure": out, "mode": mode, "subtitle": subtitle})
    (THESIS_FIG / "pylovo_single_area_figure_manifest.json").write_text(json.dumps(produced, indent=2), encoding="utf-8")
    print(json.dumps(produced, indent=2))


if __name__ == "__main__":
    main()
