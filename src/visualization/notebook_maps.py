from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go


UKPN_AREA_COLORS = {
    "EPN": "#2f6f4e",
    "LPN": "#bf5b17",
    "SPN": "#2b5c9e",
    "unknown": "#6b7280",
}

COMPLETION_MODE_COLORS = {
    "single_network": "#2563eb",
    "multi_network_composition": "#c2410c",
    "unplaced_review": "#991b1b",
    "unknown": "#6b7280",
}


def _valid_geo(frame: pd.DataFrame, lat_col: str, lon_col: str) -> pd.DataFrame:
    """Return rows with numeric latitude/longitude inside normal geographic bounds."""
    if frame.empty or lat_col not in frame.columns or lon_col not in frame.columns:
        return frame.iloc[0:0].copy()

    out = frame.copy()
    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")
    return out[
        out[lat_col].between(-90, 90)
        & out[lon_col].between(-180, 180)
        & out[lat_col].notna()
        & out[lon_col].notna()
    ].copy()


def _sample(frame: pd.DataFrame, max_rows: int, seed: int = 42) -> pd.DataFrame:
    """Sample deterministically so notebook maps stay responsive across reruns."""
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame.copy()
    return frame.sample(n=max_rows, random_state=seed).copy()


def _hover(frame: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    """Build compact HTML hover labels from any columns present in the frame."""
    present = [column for column in columns if column in frame.columns]
    if not present:
        return [""] * len(frame)

    values = frame[present].fillna("").astype(str)
    labels: list[str] = []
    for _, row in values.iterrows():
        parts = [f"<b>{column}</b>: {row[column]}" for column in present if row[column] != ""]
        labels.append("<br>".join(parts))
    return labels


def _scaled_marker_size(series: pd.Series, min_size: int = 5, max_size: int = 24) -> list[float]:
    """Scale a numeric series into marker sizes without letting outliers dominate."""
    numeric = pd.to_numeric(series, errors="coerce").fillna(0).clip(lower=0)
    if numeric.empty:
        return []

    transformed = numeric.map(lambda value: 0 if value <= 0 else value ** 0.35)
    low = transformed.min()
    high = transformed.max()
    if high <= low:
        return [float((min_size + max_size) / 2)] * len(transformed)

    scaled = min_size + (transformed - low) * (max_size - min_size) / (high - low)
    return scaled.astype(float).tolist()


def _map_center(frames: Iterable[tuple[pd.DataFrame, str, str]]) -> dict[str, float]:
    """Compute a center point from all mapped dataframes."""
    latitudes: list[pd.Series] = []
    longitudes: list[pd.Series] = []
    for frame, lat_col, lon_col in frames:
        geo = _valid_geo(frame, lat_col, lon_col)
        if not geo.empty:
            latitudes.append(geo[lat_col])
            longitudes.append(geo[lon_col])

    if not latitudes:
        return {"lat": 51.5, "lon": -0.1}

    return {
        "lat": float(pd.concat(latitudes).median()),
        "lon": float(pd.concat(longitudes).median()),
    }


def _add_points(
    fig: go.Figure,
    frame: pd.DataFrame,
    *,
    lat_col: str,
    lon_col: str,
    name: str,
    color: str,
    size: int | list[float],
    hover_columns: Iterable[str],
    opacity: float = 0.75,
    symbol: str = "circle",
) -> int:
    """Add one point layer and return the number of mapped points."""
    geo = _valid_geo(frame, lat_col, lon_col)
    if geo.empty:
        return 0

    fig.add_trace(
        go.Scattermapbox(
            lat=geo[lat_col],
            lon=geo[lon_col],
            mode="markers",
            name=name,
            marker={
                "size": size,
                "color": color,
                "opacity": opacity,
                "symbol": symbol,
            },
            text=_hover(geo, hover_columns),
            hoverinfo="text",
        )
    )
    return len(geo)


def _add_edge_lines(
    fig: go.Figure,
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    edge_type: str,
    name: str,
    color: str,
    width: int = 2,
) -> int:
    """Draw straight attachment lines between graph nodes for small edge layers."""
    if edges.empty or nodes.empty:
        return 0

    required_edge_cols = {"edge_type", "from_node_id", "to_node_id"}
    required_node_cols = {"node_id", "latitude", "longitude"}
    if not required_edge_cols.issubset(edges.columns) or not required_node_cols.issubset(nodes.columns):
        return 0

    geo_nodes = _valid_geo(nodes[["node_id", "latitude", "longitude"]], "latitude", "longitude")
    from_nodes = geo_nodes.rename(
        columns={"node_id": "from_node_id", "latitude": "from_latitude", "longitude": "from_longitude"}
    )
    to_nodes = geo_nodes.rename(
        columns={"node_id": "to_node_id", "latitude": "to_latitude", "longitude": "to_longitude"}
    )
    edge_geo = (
        edges[edges["edge_type"] == edge_type]
        .merge(from_nodes, on="from_node_id", how="inner")
        .merge(to_nodes, on="to_node_id", how="inner")
    )
    if edge_geo.empty:
        return 0

    latitudes: list[float | None] = []
    longitudes: list[float | None] = []
    for row in edge_geo.itertuples(index=False):
        latitudes.extend([row.from_latitude, row.to_latitude, None])
        longitudes.extend([row.from_longitude, row.to_longitude, None])

    fig.add_trace(
        go.Scattermapbox(
            lat=latitudes,
            lon=longitudes,
            mode="lines",
            name=name,
            line={"color": color, "width": width},
            hoverinfo="skip",
        )
    )
    return len(edge_geo)


def _finish_map(fig: go.Figure, output_path: Path, center: dict[str, float], title: str) -> Path:
    """Apply common layout and write a standalone HTML map."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(
        title=title,
        autosize=True,
        height=760,
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        legend={
            "orientation": "v",
            "yanchor": "top",
            "y": 0.99,
            "xanchor": "left",
            "x": 0.01,
            "bgcolor": "rgba(255,255,255,0.82)",
        },
        mapbox={
            "style": "open-street-map",
            "center": center,
            "zoom": 8,
        },
    )
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)
    return output_path


def build_phase2_graph_map(
    *,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    unresolved_regions: pd.DataFrame,
    output_path: Path,
    max_public_stations: int = 5000,
    max_secondary_nodes: int = 2500,
) -> dict[str, object]:
    """Create an interactive Phase 2 observed-graph map for notebook exploration."""
    fig = go.Figure()
    layer_counts: dict[str, int] = {}

    regions = _valid_geo(unresolved_regions, "mean_latitude", "mean_longitude")
    for licence_area, group in regions.groupby(regions.get("licence_area", "unknown").fillna("unknown")):
        label = str(licence_area or "unknown")
        layer_counts[f"regions_{label}"] = _add_points(
            fig,
            group,
            lat_col="mean_latitude",
            lon_col="mean_longitude",
            name=f"Unresolved regions ({label})",
            color=UKPN_AREA_COLORS.get(label, UKPN_AREA_COLORS["unknown"]),
            size=_scaled_marker_size(group.get("member_node_count", pd.Series(index=group.index)), 6, 24),
            hover_columns=[
                "ukpn_region_id",
                "boundary_display_name",
                "licence_area",
                "member_node_count",
                "secondary_site_count",
                "secondary_transformer_count",
                "depot_count",
                "public_station_count",
            ],
            opacity=0.55,
        )

    public_nodes = nodes[nodes.get("node_type", "") == "public_ev_station"].copy()
    public_nodes = _sample(_valid_geo(public_nodes, "latitude", "longitude"), max_public_stations)
    layer_counts["public_ev_station_sample"] = _add_points(
        fig,
        public_nodes,
        lat_col="latitude",
        lon_col="longitude",
        name=f"Public EV station anchors (sample {len(public_nodes):,})",
        color="#7c3aed",
        size=5,
        hover_columns=["node_id", "display_name", "licence_area", "source_family"],
        opacity=0.55,
    )

    depot_nodes = nodes[nodes.get("node_type", "") == "depot_anchor"].copy()
    layer_counts["depot_anchors"] = _add_points(
        fig,
        depot_nodes,
        lat_col="latitude",
        lon_col="longitude",
        name="Depot anchors",
        color="#dc2626",
        size=16,
        hover_columns=["node_id", "display_name", "licence_area", "source_family"],
        opacity=0.95,
        symbol="star",
    )

    high_level_nodes = nodes[nodes.get("node_type", "").isin(["gsp", "grid_site", "primary_site", "primary_transformer"])].copy()
    layer_counts["high_level_ukpn_nodes"] = _add_points(
        fig,
        high_level_nodes,
        lat_col="latitude",
        lon_col="longitude",
        name="GSP / primary / grid nodes",
        color="#0f766e",
        size=8,
        hover_columns=["node_id", "node_type", "display_name", "licence_area", "capacity_kva"],
        opacity=0.72,
    )

    secondary_nodes = nodes[nodes.get("node_type", "").isin(["secondary_site", "secondary_transformer"])].copy()
    secondary_nodes = _sample(_valid_geo(secondary_nodes, "latitude", "longitude"), max_secondary_nodes)
    layer_counts["secondary_node_sample"] = _add_points(
        fig,
        secondary_nodes,
        lat_col="latitude",
        lon_col="longitude",
        name=f"Secondary graph nodes (sample {len(secondary_nodes):,})",
        color="#64748b",
        size=4,
        hover_columns=["node_id", "node_type", "display_name", "licence_area", "capacity_kva"],
        opacity=0.38,
    )

    layer_counts["depot_attachment_lines"] = _add_edge_lines(
        fig,
        edges,
        nodes,
        edge_type="depot_attachment",
        name="Depot attachment lines",
        color="#991b1b",
        width=3,
    )

    center = _map_center(
        [
            (regions, "mean_latitude", "mean_longitude"),
            (depot_nodes, "latitude", "longitude"),
            (public_nodes, "latitude", "longitude"),
        ]
    )
    output_path = _finish_map(fig, output_path, center, "Phase 2 UKPN Observed Graph Explorer")
    return {"html_path": output_path, "layer_counts": layer_counts}


def build_phase3_bridge_map(
    *,
    nodes: pd.DataFrame,
    depot_final: pd.DataFrame,
    public_final: pd.DataFrame,
    region_features: pd.DataFrame,
    region_final: pd.DataFrame,
    output_path: Path,
    max_public_stations: int = 5000,
) -> dict[str, object]:
    """Create an interactive Phase 3 bridge/completion map for notebook exploration."""
    fig = go.Figure()
    layer_counts: dict[str, int] = {}

    regions = region_features.merge(
        region_final[
            [
                "ukpn_region_id",
                "simbench_network_id",
                "completion_mode",
                "confidence",
                "composition_count",
                "selection_score",
                "review_required",
            ]
        ],
        on="ukpn_region_id",
        how="left",
        suffixes=("", "_completion"),
    )
    regions = _valid_geo(regions, "mean_latitude", "mean_longitude")
    for completion_mode, group in regions.groupby(regions.get("completion_mode", "unknown").fillna("unknown")):
        label = str(completion_mode or "unknown")
        layer_counts[f"completed_regions_{label}"] = _add_points(
            fig,
            group,
            lat_col="mean_latitude",
            lon_col="mean_longitude",
            name=f"Completed regions ({label})",
            color=COMPLETION_MODE_COLORS.get(label, COMPLETION_MODE_COLORS["unknown"]),
            size=_scaled_marker_size(group.get("region_required_capacity_kva", pd.Series(index=group.index)), 7, 25),
            hover_columns=[
                "ukpn_region_id",
                "boundary_display_name",
                "licence_area",
                "simbench_network_id",
                "completion_mode",
                "confidence",
                "selection_score",
                "composition_count",
                "region_required_capacity_kva",
                "ev_pressure_kw",
                "phase3_depot_count",
                "phase3_public_station_count",
            ],
            opacity=0.58,
        )

    node_geo = _valid_geo(nodes[["node_id", "node_type", "display_name", "latitude", "longitude"]], "latitude", "longitude")

    depot_geo = depot_final.merge(
        node_geo.add_prefix("depot_"),
        left_on="depot_node_id",
        right_on="depot_node_id",
        how="left",
    )
    layer_counts["depot_bridges"] = _add_points(
        fig,
        depot_geo,
        lat_col="depot_latitude",
        lon_col="depot_longitude",
        name="Depot bridges",
        color="#dc2626",
        size=18,
        hover_columns=[
            "depot_id",
            "depot_name",
            "ukpn_region_id",
            "ukpn_native_id",
            "confidence",
            "review_required",
            "estimated_depot_kw",
        ],
        opacity=0.98,
        symbol="star",
    )

    public_geo = public_final.merge(
        node_geo.add_prefix("public_"),
        left_on="public_station_node_id",
        right_on="public_node_id",
        how="left",
    )
    public_geo = _sample(_valid_geo(public_geo, "public_latitude", "public_longitude"), max_public_stations)
    accepted_public = public_geo[~public_geo.get("review_required", False).fillna(False)].copy()
    review_public = public_geo[public_geo.get("review_required", False).fillna(False)].copy()

    layer_counts["public_station_bridges_sample"] = _add_points(
        fig,
        accepted_public,
        lat_col="public_latitude",
        lon_col="public_longitude",
        name=f"Public station bridges (sample {len(accepted_public):,})",
        color="#7c3aed",
        size=_scaled_marker_size(accepted_public.get("estimated_public_ev_kw", pd.Series(index=accepted_public.index)), 4, 12),
        hover_columns=[
            "public_station_id",
            "public_station_name",
            "ukpn_region_id",
            "ukpn_native_id",
            "confidence",
            "estimated_public_ev_kw",
        ],
        opacity=0.5,
    )
    layer_counts["public_station_review_sample"] = _add_points(
        fig,
        review_public,
        lat_col="public_latitude",
        lon_col="public_longitude",
        name=f"Public station review-needed (sample {len(review_public):,})",
        color="#f97316",
        size=8,
        hover_columns=[
            "public_station_id",
            "public_station_name",
            "ukpn_region_id",
            "ukpn_native_id",
            "confidence",
            "review_reason",
        ],
        opacity=0.78,
    )

    ukpn_geo = node_geo.add_prefix("ukpn_")
    depot_lines = depot_geo.merge(ukpn_geo, left_on="ukpn_node_id", right_on="ukpn_node_id", how="left")
    line_lats: list[float | None] = []
    line_lons: list[float | None] = []
    for row in _valid_geo(depot_lines, "depot_latitude", "depot_longitude").itertuples(index=False):
        ukpn_lat = getattr(row, "ukpn_latitude", None)
        ukpn_lon = getattr(row, "ukpn_longitude", None)
        if pd.notna(ukpn_lat) and pd.notna(ukpn_lon):
            line_lats.extend([row.depot_latitude, ukpn_lat, None])
            line_lons.extend([row.depot_longitude, ukpn_lon, None])
    if line_lats:
        fig.add_trace(
            go.Scattermapbox(
                lat=line_lats,
                lon=line_lons,
                mode="lines",
                name="Depot-to-UKPN bridge lines",
                line={"color": "#991b1b", "width": 3},
                hoverinfo="skip",
            )
        )
    layer_counts["depot_bridge_lines"] = len(line_lats) // 3

    center = _map_center(
        [
            (regions, "mean_latitude", "mean_longitude"),
            (depot_geo, "depot_latitude", "depot_longitude"),
            (public_geo, "public_latitude", "public_longitude"),
        ]
    )
    output_path = _finish_map(fig, output_path, center, "Phase 3 Bridge and Regional Completion Explorer")
    return {"html_path": output_path, "layer_counts": layer_counts}
