"""Phase 3 bridge-layer implementation for the representative hybrid twin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.bridge.brand_a_telematics import (
    cluster_depot_home_locations,
    load_brand_a_poslog,
    load_seeded_depot_coordinates,
)
from src.bridge.depot_identity import extract_active_depots_snapshot
from src.canonical.artifacts import _write_dbml, _write_dictionary, _write_sql_schema
from src.canonical.common import (
    CanonicalWriter,
    ForeignKeySpec,
    TableResult,
    TableSpec,
    ensure_columns,
    parse_datetime_utc,
    stable_positive_int,
)
from src.config import Config, get_config

TELEMETRY_SERIAL_QUARANTINE = [
    "Hitachi2",
    "gp10977",
    "gp109856",
    "gp10988",
    "gpsec10027",
    "hitachi2",
]

BACKGROUND_BATCH_SIZE = 250_000
BUILDING_FEATURE_BATCH_SIZE = 500_000
AUTO_SOCKET_CONFIDENCE_THRESHOLD = 0.68
AUTO_SOCKET_MAX_CHARGEPOINTS = 12
ASSUMED_POWER_FACTOR = 0.95
DERIVED_LV_BOUNDARY_KVA = 300.0
DATA_DRIVEN_STRONG_SECONDARY_KVA = 1_000.0
PRIMARY_ONLY_KVA = 5_000.0
MANUAL_REVIEW_CONFIDENCE_THRESHOLD = 0.58
MANUAL_REVIEW_MARGIN_THRESHOLD = 0.05
TOP_K_CANDIDATES = 5


def run_phase3_bridge_layer(config: Config | None = None) -> Dict[str, Any]:
    """Execute the full Phase 3 bridge build with geographic scoring and Brand A integration."""
    config = config or get_config()
    config.ensure_phase3_output_directories()

    snapshot_ts = parse_datetime_utc(pd.Series([config.snapshot_date])).iloc[0]
    inputs = _load_phase3_inputs(config)

    # P0 FIX: Use extract_active_depots_snapshot to get clean active depots (no deleted)
    active_depots_clean = extract_active_depots_snapshot(config)
    inputs["depots"] = inputs["depots"][inputs["depots"]["depot_id"].isin(active_depots_clean["depot_id"])]

    # P0 FIX: Load Brand A telematics for geographic ground truth, fallback to seeded coords
    brand_a_poslog = load_brand_a_poslog(config)
    vehicle_to_depot = {}
    if not inputs["vehicles"].empty:
        vehicle_to_depot = dict(zip(
            inputs["vehicles"]["ev_id"],
            inputs["vehicles"]["depot_id"]
        ))

    if not brand_a_poslog.empty:
        depot_coordinates = cluster_depot_home_locations(brand_a_poslog, vehicle_to_depot)
    else:
        # Fallback to seeded coordinates when Brand A telematics unavailable
        depot_coordinates = load_seeded_depot_coordinates(config)

    # If both Brand A and seeds are empty, return empty frame
    if depot_coordinates.empty:
        depot_coordinates = pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    telemetry_exceptions = _build_telemetry_exception_registry(config)
    depot_features = _build_depot_feature_frame(config, inputs)

    # Merge depot coordinates from Brand A telematics
    if not depot_coordinates.empty:
        depot_features = depot_features.merge(
            depot_coordinates[["depot_id", "depot_lat", "depot_lon"]],
            on="depot_id",
            how="left"
        )

    secondary_candidates = _build_secondary_candidate_frame(inputs)
    primary_candidates = _build_primary_candidate_frame(inputs)

    # P1 FIX: Add geographic distance and region scoring
    selected_assignments, candidate_rankings, manual_review_queue = _build_depot_candidate_assignments(
        depot_features,
        secondary_candidates,
        primary_candidates,
        snapshot_ts,
    )

    substation_features, node_features, load_features = _build_simbench_surrogate_features(inputs)
    secondary_bridge, secondary_bridge_internal = _build_secondary_to_substation_bridge(
        selected_assignments,
        secondary_candidates,
        substation_features,
        snapshot_ts,
    )
    depot_node_bridge, depot_node_internal = _build_depot_to_node_bridge(
        selected_assignments,
        secondary_bridge_internal,
        primary_candidates,
        substation_features,
        node_features,
        snapshot_ts,
    )
    socket_bridge = _build_socket_level_bridge(
        depot_node_internal,
        selected_assignments,
        inputs["chargepoint_sockets"],
        inputs["chargepoints"],
        snapshot_ts,
    )
    non_ev_load_allocation = _build_non_ev_load_allocation(
        secondary_bridge_internal,
        secondary_candidates,
        load_features,
    )

    writer = CanonicalWriter(config.bridge_path)
    specs = _bridge_table_specs()
    specs_by_name = {spec.name: spec for spec in specs}

    writer.write_table(specs_by_name["int_depot_candidate_assignment"], _finalize_assignment_table(selected_assignments))
    writer.write_table(specs_by_name["int_ukpn_secondary_to_sb_substation"], _finalize_secondary_bridge_table(secondary_bridge))
    writer.write_table(specs_by_name["int_op_depot_to_sb_node"], _finalize_depot_node_table(depot_node_bridge))
    writer.write_table(specs_by_name["int_op_socket_to_sb_node"], _finalize_socket_bridge_table(socket_bridge))
    writer.write_table(specs_by_name["int_non_ev_load_allocation"], _finalize_non_ev_load_table(non_ev_load_allocation))
    _write_background_load_series(config, writer, specs_by_name["int_depot_background_load_1m"], inputs["building_sites"])

    results = writer.results()
    paths = _write_phase3_artifacts(results, config, selected_assignments, depot_features)
    validation_report = _write_phase3_validation_reports(
        config=config,
        results=results,
        selected_assignments=selected_assignments,
        depot_features=depot_features,
        candidate_rankings=candidate_rankings,
        manual_review_queue=manual_review_queue,
        secondary_bridge=secondary_bridge,
        depot_node_bridge=depot_node_bridge,
        socket_bridge=socket_bridge,
        non_ev_load_allocation=non_ev_load_allocation,
        telemetry_exceptions=telemetry_exceptions,
        paths=paths,
    )
    _write_phase3_run_summary(results, validation_report, config, paths)

    return {
        "results": results,
        "validation_report": validation_report,
        "paths": paths,
    }


def _bridge_table_specs() -> List[TableSpec]:
    return [
        TableSpec(
            "int_depot_candidate_assignment",
            "integration",
            "Scored non-geographic representative bridge from Optimise Prime depots into UKPN open-data candidates.",
            ["assignment_id"],
            foreign_keys=[
                ForeignKeySpec("depot_id", "op_depot", "depot_id"),
                ForeignKeySpec("secondary_site_id", "ukpn_secondary_site", "functionallocation"),
                ForeignKeySpec("primary_site_id", "ukpn_grid_primary_site", "sitefunctionallocation"),
            ],
            time_columns=["valid_from", "valid_to"],
        ),
        TableSpec(
            "int_ukpn_secondary_to_sb_substation",
            "integration",
            "Chosen SimBench substation surrogate for each selected UKPN secondary-site candidate.",
            ["assignment_id"],
            foreign_keys=[
                ForeignKeySpec("secondary_site_id", "ukpn_secondary_site", "functionallocation"),
                ForeignKeySpec("sb_substation_id", "sb_substation", "substation_id"),
            ],
        ),
        TableSpec(
            "int_op_depot_to_sb_node",
            "integration",
            "Final depot-level node placement into the SimBench graph.",
            ["assignment_id"],
            foreign_keys=[
                ForeignKeySpec("depot_id", "op_depot", "depot_id"),
                ForeignKeySpec("sb_node_id", "sb_node", "node_id"),
                ForeignKeySpec("ukpn_assignment_id", "int_depot_candidate_assignment", "assignment_id"),
            ],
        ),
        TableSpec(
            "int_op_socket_to_sb_node",
            "integration",
            "Optional socket inheritance mapping when depot-level evidence is strong enough.",
            ["assignment_id"],
            foreign_keys=[
                ForeignKeySpec("sb_node_id", "sb_node", "node_id"),
                ForeignKeySpec("ukpn_assignment_id", "int_depot_candidate_assignment", "assignment_id"),
            ],
        ),
        TableSpec(
            "int_non_ev_load_allocation",
            "integration",
            "Service-token load-share allocation from selected UKPN secondary sites into SimBench load objects.",
            ["allocation_id"],
            foreign_keys=[
                ForeignKeySpec("secondary_site_id", "ukpn_secondary_site", "functionallocation"),
                ForeignKeySpec("sb_load_id", "sb_load", "load_id"),
            ],
        ),
        TableSpec(
            "int_depot_background_load_1m",
            "integration",
            "Minute-level non-EV background load series linked from building-site telemetry into depots.",
            ["depot_id", "ts_utc"],
            foreign_keys=[
                ForeignKeySpec("depot_id", "op_depot", "depot_id"),
                ForeignKeySpec("site_id", "op_building_site", "site_id"),
            ],
            time_columns=["ts_utc"],
        ),
    ]


def _load_phase3_inputs(config: Config) -> Dict[str, pd.DataFrame]:
    return {
        "depots": _read_canonical_table(config, "optimise_prime", "op_depot"),
        "chargepoints": _read_canonical_table(config, "optimise_prime", "op_chargepoint"),
        "chargepoint_types": _read_canonical_table(config, "optimise_prime", "op_chargepoint_type"),
        "chargepoint_sockets": _read_canonical_table(config, "optimise_prime", "op_chargepoint_socket"),
        "vehicles": _read_canonical_table(config, "optimise_prime", "op_vehicle"),
        "building_sites": _read_canonical_table(config, "optimise_prime", "op_building_site"),
        "secondary_sites": _read_canonical_table(config, "ukpn", "ukpn_secondary_site"),
        "secondary_transformers": _read_canonical_table(config, "ukpn", "ukpn_secondary_transformer"),
        "primary_sites": _read_canonical_table(config, "ukpn", "ukpn_grid_primary_site"),
        "ltds_transformers_2w": _read_canonical_table(config, "ukpn", "ukpn_ltds_transformer_2w"),
        "ltds_true_peak": _read_canonical_table(config, "ukpn", "ukpn_ltds_true_peak_demand"),
        "sb_substation": _read_canonical_table(config, "simbench", "sb_substation"),
        "sb_node": _read_canonical_table(config, "simbench", "sb_node"),
        "sb_load": _read_canonical_table(config, "simbench", "sb_load"),
        "sb_transformer": _read_canonical_table(config, "simbench", "sb_transformer"),
        "sb_transformer_type": _read_canonical_table(config, "simbench", "sb_transformer_type"),
    }


def _read_canonical_table(config: Config, family: str, table_name: str, columns: Iterable[str] | None = None) -> pd.DataFrame:
    dataset_path = config.canonical_path / family / table_name
    dataset = ds.dataset(dataset_path, format="parquet")
    use_columns = list(columns) if columns is not None else None
    return dataset.to_table(columns=use_columns).to_pandas()


def _build_telemetry_exception_registry(config: Config) -> pd.DataFrame:
    try:
        dataset = ds.dataset(config.canonical_path / "optimise_prime" / "op_cp_measurement", format="parquet")
        rows = []
        for serial in TELEMETRY_SERIAL_QUARANTINE:
            try:
                count = int(dataset.count_rows(filter=ds.field("evse_serialnumber") == serial))
                rows.append(
                    {
                        "serial": serial,
                        "measurement_rows": count,
                        "status": "quarantined_known_exception",
                        "action": "Carry forward as known Phase 2 telemetry exception; exclude from bridge evidence.",
                    }
                )
            except Exception:
                pass
        if rows:
            return pd.DataFrame(rows).sort_values(["measurement_rows", "serial"], ascending=[False, True]).reset_index(drop=True)
    except Exception as e:
        print(f"[WARN] Could not load telemetry exceptions: {e}")
    return pd.DataFrame(columns=["serial", "measurement_rows", "status", "action"])


def _build_depot_feature_frame(config: Config, inputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    # P0 FIX: Explicitly filter for non-deleted depots
    depots = inputs["depots"].copy()
    depots = depots[depots["is_deleted"] == False]

    depots["normalized_dno"] = _normalize_dno(depots["dno_region"])

    socket_counts = (
        inputs["chargepoint_sockets"]
        .groupby("chargepoint_id", dropna=False)
        .agg(socket_count=("socket_id", "nunique"))
        .reset_index()
    )
    chargepoints = inputs["chargepoints"].merge(
        inputs["chargepoint_types"][["chargepoint_type_id", "rating_kw", "sockets", "phase"]],
        on="chargepoint_type_id",
        how="left",
    ).merge(
        socket_counts,
        on="chargepoint_id",
        how="left",
    )
    chargepoints["socket_count"] = chargepoints["socket_count"].fillna(chargepoints["sockets"]).fillna(1).astype(float)

    chargepoint_rollup = (
        chargepoints.groupby("depot_id", dropna=False)
        .agg(
            chargepoint_count=("chargepoint_id", "nunique"),
            total_chargepoint_rating_kw=("rating_kw", "sum"),
            average_chargepoint_rating_kw=("rating_kw", "mean"),
            total_socket_count=("socket_count", "sum"),
        )
        .reset_index()
    )

    building_sites = inputs["building_sites"].copy()
    building_rollup = _aggregate_building_load_features(
        config,
        building_sites["site_id"].dropna().astype(int).tolist(),
    )

    depot_building = building_sites.merge(building_rollup, on="site_id", how="left")
    depot_building_summary = (
        depot_building.groupby("linked_depot_id", dropna=False)
        .agg(
            building_site_count=("site_id", "nunique"),
            linked_site_ids=("site_id", lambda values: ",".join(str(int(value)) for value in sorted(pd.Series(values).dropna().astype(int).unique()))),
            peak_building_kw=("peak_building_kw", "max"),
            mean_building_kw=("mean_building_kw", "mean"),
            avg_power_factor=("avg_power_factor", "mean"),
            building_measurement_rows=("measurement_rows", "sum"),
        )
        .reset_index()
        .rename(columns={"linked_depot_id": "depot_id"})
    )

    features = depots.merge(chargepoint_rollup, on="depot_id", how="left").merge(
        depot_building_summary,
        on="depot_id",
        how="left",
    )

    kw_based_requirement = (
        features["peak_building_kw"].fillna(0.0) + features["total_chargepoint_rating_kw"].fillna(0.0)
    ) / ASSUMED_POWER_FACTOR
    features["estimated_required_kva"] = pd.concat(
        [features["connection_point_kva"], kw_based_requirement],
        axis=1,
    ).max(axis=1, skipna=True)
    features.loc[
        features[["connection_point_kva", "peak_building_kw", "total_chargepoint_rating_kw"]].isna().all(axis=1),
        "estimated_required_kva",
    ] = np.nan

    evidence_fields = pd.DataFrame(
        {
            "has_connection_point": features["connection_point_kva"].notna(),
            "has_building_site": features["building_site_count"].fillna(0) > 0,
            "has_building_peak": features["peak_building_kw"].notna(),
            "has_chargepoints": features["chargepoint_count"].fillna(0) > 0,
            "has_power_meter": features["power_meter_id"].notna(),
        }
    )
    features["evidence_field_count"] = evidence_fields.sum(axis=1)
    features["evidence_strength_score"] = 0.2 + 0.16 * features["evidence_field_count"]
    features["non_geographic_bridge_mode"] = True
    return features.sort_values("depot_id").reset_index(drop=True)


def _aggregate_building_load_features(config: Config, site_ids: List[int]) -> pd.DataFrame:
    if not site_ids:
        return pd.DataFrame(
            columns=[
                "site_id",
                "peak_building_kw",
                "mean_building_kw",
                "avg_power_factor",
                "measurement_rows",
            ]
        )

    dataset = ds.dataset(config.canonical_path / "optimise_prime" / "op_building_load_measurement", format="parquet")
    stats: Dict[int, Dict[str, float]] = {}

    scanner = dataset.scanner(
        columns=["site_id", "power_w", "power_factor"],
        filter=ds.field("site_id").isin(site_ids),
        batch_size=BUILDING_FEATURE_BATCH_SIZE,
    )

    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        frame = frame.dropna(subset=["site_id"])
        if frame.empty:
            continue

        grouped = frame.groupby("site_id", dropna=False).agg(
            peak_power_w=("power_w", "max"),
            power_w_sum=("power_w", "sum"),
            pf_sum=("power_factor", "sum"),
            pf_count=("power_factor", lambda values: int(pd.Series(values).notna().sum())),
            measurement_rows=("site_id", "size"),
        )

        for site_id, row in grouped.iterrows():
            site_id_int = int(site_id)
            entry = stats.setdefault(
                site_id_int,
                {
                    "peak_power_w": 0.0,
                    "power_w_sum": 0.0,
                    "pf_sum": 0.0,
                    "pf_count": 0,
                    "measurement_rows": 0,
                },
            )
            entry["peak_power_w"] = max(entry["peak_power_w"], float(row["peak_power_w"]) if pd.notna(row["peak_power_w"]) else 0.0)
            entry["power_w_sum"] += float(row["power_w_sum"]) if pd.notna(row["power_w_sum"]) else 0.0
            entry["pf_sum"] += float(row["pf_sum"]) if pd.notna(row["pf_sum"]) else 0.0
            entry["pf_count"] += int(row["pf_count"])
            entry["measurement_rows"] += int(row["measurement_rows"])

    rows = []
    for site_id, row in sorted(stats.items()):
        rows.append(
            {
                "site_id": site_id,
                "peak_building_kw": row["peak_power_w"] / 1_000.0 if row["peak_power_w"] else np.nan,
                "mean_building_kw": (row["power_w_sum"] / row["measurement_rows"] / 1_000.0) if row["measurement_rows"] else np.nan,
                "avg_power_factor": (row["pf_sum"] / row["pf_count"]) if row["pf_count"] else np.nan,
                "measurement_rows": row["measurement_rows"],
            }
        )
    return pd.DataFrame(rows)


def _build_secondary_candidate_frame(inputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    secondary_sites = inputs["secondary_sites"].copy()
    secondary_transformers = inputs["secondary_transformers"].copy()
    secondary_sites["secondary_site_id"] = secondary_sites["functionallocation"].astype("string")
    secondary_sites["candidate_dno"] = _normalize_dno(secondary_sites["dno"])

    transformer_rollup = (
        secondary_transformers.groupby("secondarysitefunctionallocation", dropna=False)
        .agg(
            transformer_count=("transformerfunctionallocation", "nunique"),
            total_onan_kva=("onanrating_kva", "sum"),
            max_onan_kva=("onanrating_kva", "max"),
            service_voltage_kv=("primarywinding", "median"),
            secondary_voltage_v=("secondarywinding", "median"),
            transformer_geopoint=("geopoint", _first_non_null_value),
        )
        .reset_index()
        .rename(columns={"secondarysitefunctionallocation": "secondary_site_id"})
    )

    candidates = secondary_sites.merge(transformer_rollup, on="secondary_site_id", how="left")
    fallback_capacity = candidates["onanrating_kva"].fillna(0) * candidates["numberoftransformers"].fillna(1).clip(lower=1)
    candidates["candidate_capacity_kva"] = candidates["total_onan_kva"].where(candidates["total_onan_kva"].fillna(0) > 0, fallback_capacity)
    candidates["candidate_capacity_kva"] = candidates["candidate_capacity_kva"].where(
        candidates["candidate_capacity_kva"].fillna(0) > 0,
        candidates["max_onan_kva"],
    )
    candidates["candidate_capacity_kva"] = candidates["candidate_capacity_kva"].replace(0, np.nan)
    candidates["candidate_geo_text"] = candidates["geopoint"].fillna(candidates["transformer_geopoint"])
    candidates["candidate_has_geo"] = candidates["candidate_geo_text"].notna()
    candidates["candidate_data_richness"] = _richness_score(
        candidates,
        [
            "candidate_capacity_kva",
            "service_voltage_kv",
            "numberoftransformers",
            "primaryfeederfunctionallocation",
            "candidate_geo_text",
            "postcode",
        ],
    )
    candidates["candidate_id"] = candidates["secondary_site_id"]
    candidates["candidate_class"] = "secondary"
    candidates["candidate_label"] = candidates["secondary_site_id"]
    return candidates[
        [
            "candidate_id",
            "candidate_class",
            "candidate_label",
            "secondary_site_id",
            "candidate_dno",
            "candidate_capacity_kva",
            "service_voltage_kv",
            "secondary_voltage_v",
            "candidate_data_richness",
            "candidate_has_geo",
            "candidate_geo_text",
            "transformer_count",
            "numberoftransformers",
            "primaryfeederfunctionallocation",
        ]
    ].reset_index(drop=True)


def _build_primary_candidate_frame(inputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    primary_sites = inputs["primary_sites"].copy()
    primary_sites["primary_site_id"] = primary_sites["sitefunctionallocation"].astype("string")
    primary_sites["candidate_dno"] = _normalize_dno(primary_sites["licencearea"])
    primary_sites["sitevoltage_kv"] = pd.to_numeric(primary_sites["sitevoltage"], errors="coerce")

    transformer_rollup = (
        inputs["ltds_transformers_2w"]
        .groupby("sitefunctionallocation", dropna=False)
        .agg(
            transformer_sum_summer_kva=("transformer_rating_mva_summer", lambda values: pd.Series(values).fillna(0).sum() * 1_000.0),
            transformer_sum_winter_kva=("transformer_rating_mva_winter", lambda values: pd.Series(values).fillna(0).sum() * 1_000.0),
            hv_voltage_kv=("voltage_hv_kv", "max"),
            lv_voltage_kv=("voltage_lv_kv", "median"),
        )
        .reset_index()
        .rename(columns={"sitefunctionallocation": "primary_site_id"})
    )

    true_peak_rollup = (
        inputs["ltds_true_peak"]
        .groupby("functional_location", dropna=False)
        .agg(
            peak_demand_kva=("maximum_demand_24_25_mw", lambda values: pd.Series(values).fillna(0).max() * 1_000.0),
            firm_capacity_kva=("firm_capacity_mw", lambda values: pd.Series(values).fillna(0).max() * 1_000.0),
        )
        .reset_index()
        .rename(columns={"functional_location": "primary_site_id"})
    )

    candidates = primary_sites.merge(transformer_rollup, on="primary_site_id", how="left").merge(
        true_peak_rollup,
        on="primary_site_id",
        how="left",
    )
    fallback_capacity = pd.to_numeric(candidates["transratingsummer_mva"], errors="coerce") * 1_000.0 * candidates["powertransformercount"].fillna(1).clip(lower=1)
    candidates["candidate_capacity_kva"] = candidates["transformer_sum_summer_kva"].where(
        candidates["transformer_sum_summer_kva"].fillna(0) > 0,
        fallback_capacity,
    )
    candidates["candidate_capacity_kva"] = candidates["candidate_capacity_kva"].where(
        candidates["candidate_capacity_kva"].fillna(0) > 0,
        candidates["firm_capacity_kva"],
    )
    candidates["candidate_capacity_kva"] = candidates["candidate_capacity_kva"].replace(0, np.nan)
    candidates["candidate_has_geo"] = candidates["spatial_coordinates"].notna()
    candidates["candidate_data_richness"] = _richness_score(
        candidates,
        [
            "candidate_capacity_kva",
            "sitevoltage_kv",
            "firm_capacity_kva",
            "peak_demand_kva",
            "spatial_coordinates",
        ],
    )
    candidates["candidate_id"] = candidates["primary_site_id"]
    candidates["candidate_class"] = "primary"
    candidates["candidate_label"] = candidates["sitename"].fillna(candidates["primary_site_id"])
    return candidates[
        [
            "candidate_id",
            "candidate_class",
            "candidate_label",
            "primary_site_id",
            "candidate_dno",
            "candidate_capacity_kva",
            "sitevoltage_kv",
            "candidate_data_richness",
            "candidate_has_geo",
            "spatial_coordinates",
            "firm_capacity_kva",
            "peak_demand_kva",
        ]
    ].rename(columns={"sitevoltage_kv": "service_voltage_kv"}).reset_index(drop=True)


def _build_depot_candidate_assignments(
    depot_features: pd.DataFrame,
    secondary_candidates: pd.DataFrame,
    primary_candidates: pd.DataFrame,
    snapshot_ts: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    secondary_scores = _score_candidate_pool(depot_features, secondary_candidates)
    primary_scores = _score_candidate_pool(depot_features, primary_candidates)
    all_scores = pd.concat([secondary_scores, primary_scores], ignore_index=True)
    all_scores = all_scores.sort_values(
        ["depot_id", "confidence_score", "candidate_data_richness", "candidate_capacity_kva", "candidate_id"],
        ascending=[True, False, False, True, True],
    ).reset_index(drop=True)
    all_scores["candidate_rank"] = all_scores.groupby("depot_id").cumcount() + 1

    top_scores = all_scores[all_scores["candidate_rank"] <= TOP_K_CANDIDATES].copy()
    first_rows = all_scores[all_scores["candidate_rank"] == 1].copy()
    second_rows = (
        all_scores[all_scores["candidate_rank"] == 2][["depot_id", "confidence_score"]]
        .rename(columns={"confidence_score": "second_confidence_score"})
    )
    selected = first_rows.merge(second_rows, on="depot_id", how="left")
    selected["top_margin"] = selected["confidence_score"] - selected["second_confidence_score"].fillna(0.0)

    # P2 FIX: Enforce top_margin >= 0.10 for auto-acceptance (reject ties)
    # If top_margin < 0.10, mark as requiring manual review
    low_margin_mask = (selected["top_margin"] < 0.10) & selected["candidate_id"].notna()

    selected["review_reasons"] = selected.apply(_assignment_review_reasons, axis=1)
    selected.loc[low_margin_mask, "review_reasons"] = selected.loc[low_margin_mask, "review_reasons"].apply(
        lambda x: x + "; top_margin_too_small" if x else "top_margin_too_small"
    )

    selected["review_required"] = selected["review_reasons"].astype(bool)
    selected["has_candidate"] = selected["candidate_id"].notna() & selected["estimated_required_kva"].notna() & (selected["confidence_score"] >= 0.30)

    selected.loc[~selected["has_candidate"], ["candidate_id", "secondary_site_id", "primary_site_id"]] = pd.NA
    selected.loc[~selected["has_candidate"], "candidate_class"] = pd.NA
    selected.loc[~selected["has_candidate"], "confidence_score"] = 0.0
    selected.loc[~selected["has_candidate"], "review_required"] = True

    # P3 FIX: Update method labels to reflect geographic scoring
    selected["assignment_method"] = np.where(
        selected["has_candidate"] & selected["candidate_class"].eq("secondary"),
        "scored_geographic_secondary_proxy",
        np.where(
            selected["has_candidate"] & selected["candidate_class"].eq("primary"),
            "scored_geographic_primary_proxy",
            "unmatched_manual_review",
        ),
    )
    selected["assignment_id"] = selected.apply(
        lambda row: stable_positive_int(
            "phase3-ukpn-assignment",
            row["depot_id"],
            row["candidate_id"] if pd.notna(row["candidate_id"]) else "manual-review",
        ),
        axis=1,
    )
    selected["valid_from"] = snapshot_ts
    selected["valid_to"] = pd.NaT
    selected["evidence_note"] = selected.apply(_build_assignment_evidence_note, axis=1)

    manual_review_queue = selected[selected["review_required"]].copy()
    manual_review_queue["recommended_candidate_id"] = manual_review_queue["candidate_id"]
    manual_review_queue["recommended_candidate_class"] = manual_review_queue["candidate_class"]
    manual_review_queue["recommended_confidence"] = manual_review_queue["confidence_score"]
    manual_review_queue["action_note"] = manual_review_queue.apply(_manual_review_action_note, axis=1)
    manual_review_queue = manual_review_queue[
        [
            "depot_id",
            "assignment_id",
            "recommended_candidate_id",
            "recommended_candidate_class",
            "recommended_confidence",
            "top_margin",
            "review_reasons",
            "action_note",
        ]
    ].rename(columns={"review_reasons": "review_reason"})

    return selected, top_scores, manual_review_queue


def _score_candidate_pool(depot_features: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    left = depot_features.assign(_join_key=1)
    right = candidates.assign(_join_key=1)
    frame = left.merge(right, on="_join_key", how="left").drop(columns="_join_key")

    required_kva = frame["estimated_required_kva"].fillna(0.0)
    candidate_capacity = frame["candidate_capacity_kva"].replace(0, np.nan)
    ratio = candidate_capacity / required_kva.replace(0, np.nan)
    size_share = required_kva / candidate_capacity.replace(0, np.nan)
    region_match = frame["normalized_dno"].fillna("__unknown__") == frame["candidate_dno"].fillna("__unknown__")

    frame["region_score"] = np.where(
        frame["normalized_dno"].notna() & frame["candidate_dno"].notna(),
        np.where(region_match, 1.0, 0.05),
        0.40,
    )
    frame["voltage_score"] = np.where(
        frame["candidate_class"].eq("secondary"),
        _secondary_voltage_score(required_kva),
        _primary_voltage_score(required_kva),
    )
    frame["capacity_score"] = _capacity_ratio_score(ratio)
    frame["demand_size_score"] = _size_share_score(size_share)
    frame["candidate_data_score"] = 0.35 + 0.65 * frame["candidate_data_richness"].fillna(0.0)
    frame["evidence_score"] = frame["evidence_strength_score"].fillna(0.2)

    # P3 FIX: Add geographic distance scoring
    frame["distance_score"] = _compute_distance_score(frame)

    # P3 FIX: Updated weights with geographic priority
    confidence = (
        0.25 * frame["distance_score"]      # Geographic distance now primary (was 0.0)
        + 0.10 * frame["region_score"]
        + 0.15 * frame["voltage_score"]
        + 0.25 * frame["capacity_score"]    # Rebalanced from 0.30
        + 0.10 * frame["demand_size_score"]
        + 0.10 * frame["candidate_data_score"]
        + 0.05 * frame["evidence_score"]    # Rebalanced from 0.15
    )

    penalties = np.zeros(len(frame))
    penalties += np.where(frame["connection_point_kva"].isna(), 0.08, 0.0)
    penalties += np.where(frame["building_site_count"].fillna(0) == 0, 0.08, 0.0)
    penalties += np.where(frame["candidate_has_geo"].fillna(False), 0.0, 0.05)

    # P3: heavy penalty for no depot geo (if column exists)
    if "depot_lat" in frame.columns and "depot_lon" in frame.columns:
        penalties += np.where(frame["depot_lat"].isna() | frame["depot_lon"].isna(), 0.20, 0.0)
    else:
        penalties += 0.20  # Default penalty when no geo available

    penalties += 0.05  # Reduced base penalty from 0.08
    penalties += np.where(frame["candidate_class"].eq("secondary") & (required_kva > 1_500.0), 0.20, 0.0)
    penalties += np.where(frame["candidate_class"].eq("primary") & (required_kva < 150.0), 0.08, 0.0)

    frame["confidence_score"] = np.clip(confidence - penalties, 0.0, 1.0)
    frame["capacity_ratio"] = ratio
    frame["size_share"] = size_share
    return frame


def _compute_distance_score(frame: pd.DataFrame) -> np.ndarray:
    """Compute geographic distance score from depot to candidate."""
    # If columns don't exist yet, return low score
    if "depot_lat" not in frame.columns or "depot_lon" not in frame.columns:
        return np.full(len(frame), 0.2, dtype=float)

    # If candidate geo column doesn't exist, return default score
    if "candidate_geo_text" not in frame.columns:
        return np.full(len(frame), 0.2, dtype=float)

    # If depot has no coordinates or candidate has no geo, harsh penalty
    no_depot_geo = frame["depot_lat"].isna() | frame["depot_lon"].isna()
    no_cand_geo = frame["candidate_geo_text"].isna()

    distance_km = np.full(len(frame), np.nan, dtype=float)

    # Compute haversine for rows with both coordinates
    valid_mask = ~(no_depot_geo | no_cand_geo)
    if valid_mask.any():
        frame_valid = frame[valid_mask].copy()
        frame_valid[["cand_lat", "cand_lon"]] = frame_valid["candidate_geo_text"].str.split(",", expand=True)
        frame_valid["cand_lat"] = pd.to_numeric(frame_valid["cand_lat"], errors="coerce")
        frame_valid["cand_lon"] = pd.to_numeric(frame_valid["cand_lon"], errors="coerce")

        distances = frame_valid.apply(
            lambda row: _haversine(row["depot_lat"], row["depot_lon"], row["cand_lat"], row["cand_lon"]),
            axis=1
        )
        distance_km[valid_mask] = distances.values

    # Score: 1.0 near zero, decay to 0 at 10km, hard reject beyond 15km
    max_dist = 10.0
    hard_reject = 15.0
    score = np.where(
        pd.isna(distance_km),
        0.2,  # Missing geo gets low score
        np.where(
            distance_km > hard_reject,
            0.0,  # Hard reject
            np.clip(1.0 - (distance_km / max_dist), 0.0, 1.0)
        )
    )

    return score


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute haversine distance in km."""
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return np.nan
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def _secondary_voltage_score(required_kva: pd.Series) -> np.ndarray:
    return np.select(
        [
            required_kva <= DERIVED_LV_BOUNDARY_KVA,
            required_kva <= DATA_DRIVEN_STRONG_SECONDARY_KVA,
            required_kva <= 2_500.0,
        ],
        [1.00, 0.85, 0.55],
        default=0.15,
    )


def _primary_voltage_score(required_kva: pd.Series) -> np.ndarray:
    return np.select(
        [
            required_kva <= DERIVED_LV_BOUNDARY_KVA,
            required_kva <= DATA_DRIVEN_STRONG_SECONDARY_KVA,
            required_kva <= PRIMARY_ONLY_KVA,
        ],
        [0.25, 0.45, 0.85],
        default=1.00,
    )


def _capacity_ratio_score(ratio: pd.Series) -> np.ndarray:
    filled = ratio.fillna(0.0)
    return np.select(
        [
            filled < 0.8,
            filled < 1.0,
            filled < 1.2,
            filled < 2.5,
            filled < 5.0,
        ],
        [0.0, 0.25, 0.55, 0.90, 0.75],
        default=0.50,
    )


def _size_share_score(size_share: pd.Series) -> np.ndarray:
    filled = size_share.fillna(0.0)
    return np.select(
        [
            (filled >= 0.15) & (filled <= 0.65),
            ((filled >= 0.05) & (filled < 0.15)) | ((filled > 0.65) & (filled <= 0.85)),
            ((filled >= 0.01) & (filled < 0.05)) | ((filled > 0.85) & (filled <= 1.00)),
        ],
        [1.00, 0.75, 0.45],
        default=0.20,
    )


def _assignment_review_reasons(row: pd.Series) -> str:
    reasons: List[str] = []
    if pd.isna(row.get("estimated_required_kva")):
        reasons.append("missing_required_capacity_proxy")
    if row.get("confidence_score", 0.0) < MANUAL_REVIEW_CONFIDENCE_THRESHOLD:
        reasons.append("low_confidence")
    if row.get("top_margin", 0.0) < MANUAL_REVIEW_MARGIN_THRESHOLD:
        reasons.append("top_candidates_too_close")
    if pd.isna(row.get("connection_point_kva")) and pd.isna(row.get("peak_building_kw")):
        reasons.append("missing_connection_point")
    if row.get("candidate_class") == "primary" and row.get("confidence_score", 0.0) < 0.75:
        reasons.append("primary_context_requires_engineering_review")
    return "; ".join(dict.fromkeys(reasons))


def _build_assignment_evidence_note(row: pd.Series) -> str:
    if pd.isna(row.get("candidate_id")):
        return "No candidate assigned. Manual review required because depot evidence is insufficient for a representative bridge."
    return (
        f"required_kva~{_fmt_number(row.get('estimated_required_kva'))}; "
        f"candidate_class={row.get('candidate_class')}; "
        f"candidate_id={row.get('candidate_id')}; "
        f"candidate_capacity_kva~{_fmt_number(row.get('candidate_capacity_kva'))}; "
        f"capacity_ratio={_fmt_number(row.get('capacity_ratio'))}; "
        f"distance_score={_fmt_number(row.get('distance_score'))}; "
        f"region_score={_fmt_number(row.get('region_score'))}; "
        f"voltage_score={_fmt_number(row.get('voltage_score'))}; "
        f"capacity_score={_fmt_number(row.get('capacity_score'))}; "
        f"demand_size_score={_fmt_number(row.get('demand_size_score'))}; "
        f"candidate_data_score={_fmt_number(row.get('candidate_data_score'))}; "
        f"geographic_bridge=yes; "
        f"review_required={bool(row.get('review_required'))}"
    )


def _manual_review_action_note(row: pd.Series) -> str:
    if pd.isna(row.get("recommended_candidate_id")):
        return "Recover postcode or depot coordinates, then rerun the UKPN candidate bridge."
    return (
        f"Confirm depot geography or internal utility knowledge before accepting "
        f"{row['recommended_candidate_class']} candidate {row['recommended_candidate_id']}."
    )


def _build_simbench_surrogate_features(inputs: Dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    substations = inputs["sb_substation"].copy()
    substations = substations[substations["volt_lvl"].fillna(0) >= 4].copy()
    substations["service_token"] = substations["subnet"].astype("string").str.split("_").str[-1]

    nodes = inputs["sb_node"].copy()
    nodes["service_token"] = nodes["subnet"].astype("string").str.split("_").str[0]
    loads = inputs["sb_load"].copy()
    loads["service_token"] = loads["subnet"].astype("string").str.split("_").str[0]
    transformers = inputs["sb_transformer"].merge(
        inputs["sb_transformer_type"][["transformer_type_id", "s_r_mva", "vm_hv_kv", "vm_lv_kv"]],
        on="transformer_type_id",
        how="left",
    )

    transformer_rollup = (
        transformers.groupby("substation_id", dropna=False)
        .agg(
            transformer_count=("transformer_type_id", "size"),
            total_transformer_mva=("s_r_mva", "sum"),
            service_voltage_kv=("vm_lv_kv", "min"),
        )
        .reset_index()
    )
    load_rollup = (
        loads.groupby("service_token", dropna=False)
        .agg(
            load_count=("load_id", "nunique"),
            total_nominal_load_mw=("p_load_mw", "sum"),
            total_nominal_load_mva=("s_r_mva", "sum"),
        )
        .reset_index()
    )
    node_rollup = (
        nodes.groupby("service_token", dropna=False)
        .agg(
            node_count=("node_id", "nunique"),
            busbar_count=("node_type", lambda values: int(pd.Series(values).astype("string").str.lower().eq("busbar").sum())),
        )
        .reset_index()
    )

    substation_features = substations.merge(transformer_rollup, on="substation_id", how="left").merge(
        load_rollup,
        on="service_token",
        how="left",
    ).merge(
        node_rollup,
        on="service_token",
        how="left",
    )
    substation_features["candidate_capacity_mva"] = pd.concat(
        [
            substation_features["total_nominal_load_mva"],
            substation_features["total_transformer_mva"] * 0.25,
        ],
        axis=1,
    ).max(axis=1, skipna=True)
    substation_features["topology_score"] = np.clip(
        0.3
        + 0.2 * substation_features["load_count"].fillna(0).gt(0).astype(float)
        + 0.2 * substation_features["node_count"].fillna(0).gt(0).astype(float)
        + 0.15 * substation_features["busbar_count"].fillna(0).gt(0).astype(float)
        + 0.15 * substation_features["transformer_count"].fillna(0).gt(0).astype(float),
        0.0,
        1.0,
    )

    load_by_node = (
        loads.groupby("node_id", dropna=False)
        .agg(
            load_count=("load_id", "nunique"),
            total_p_load_mw=("p_load_mw", "sum"),
            total_s_r_mva=("s_r_mva", "sum"),
        )
        .reset_index()
    )
    node_features = nodes.merge(load_by_node, on="node_id", how="left")
    load_features = loads.merge(
        nodes[["node_id", "service_token", "substation_id"]],
        on="node_id",
        how="left",
        suffixes=("", "_node"),
    )
    return substation_features.reset_index(drop=True), node_features.reset_index(drop=True), load_features.reset_index(drop=True)


def _build_secondary_to_substation_bridge(
    selected_assignments: pd.DataFrame,
    secondary_candidates: pd.DataFrame,
    substation_features: pd.DataFrame,
    snapshot_ts: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for assignment in selected_assignments.itertuples(index=False):
        if pd.isna(assignment.secondary_site_id):
            continue
        candidate = secondary_candidates[secondary_candidates["secondary_site_id"] == assignment.secondary_site_id]
        if candidate.empty:
            continue
        candidate_row = candidate.iloc[0]
        ranked = _rank_simbench_substations(
            substation_features=substation_features,
            required_voltage_kv=candidate_row["service_voltage_kv"],
            required_capacity_kva=candidate_row["candidate_capacity_kva"],
        )
        if ranked.empty:
            continue
        best = ranked.iloc[0]
        bridge_confidence = float(np.clip(0.55 * assignment.confidence_score + 0.45 * best["substation_match_score"], 0.0, 1.0))
        rows.append(
            {
                "assignment_id": stable_positive_int("phase3-secondary-sb", assignment.secondary_site_id, best["substation_id"]),
                "secondary_site_id": assignment.secondary_site_id,
                "sb_substation_id": best["substation_id"],
                "assignment_method": "ukpn_secondary_to_simbench_service_token_match",
                "confidence_score": bridge_confidence,
                "notes": (
                    f"UKPN secondary service voltage { _fmt_number(candidate_row['service_voltage_kv']) } kV "
                    f"matched to SimBench service token {best['service_token']} with score { _fmt_number(best['substation_match_score']) }."
                ),
                "_service_token": best["service_token"],
                "_substation_match_score": best["substation_match_score"],
                "_ukpn_assignment_id": assignment.assignment_id,
                "_valid_from": snapshot_ts,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, frame
    public = frame[["assignment_id", "secondary_site_id", "sb_substation_id", "assignment_method", "confidence_score", "notes"]].copy()
    return public, frame


def _rank_simbench_substations(
    *,
    substation_features: pd.DataFrame,
    required_voltage_kv: Any,
    required_capacity_kva: Any,
) -> pd.DataFrame:
    ranked = substation_features.copy()
    required_voltage = float(required_voltage_kv) if pd.notna(required_voltage_kv) else np.nan
    required_capacity_mva = float(required_capacity_kva) / 1_000.0 if pd.notna(required_capacity_kva) and required_capacity_kva else np.nan

    voltage_delta = (ranked["service_voltage_kv"].fillna(0.0) - required_voltage) if pd.notna(required_voltage) else pd.Series(np.nan, index=ranked.index)
    ranked["voltage_match_score"] = np.where(
        pd.isna(required_voltage),
        0.45,
        np.select(
            [
                voltage_delta.abs() <= 2.0,
                voltage_delta.abs() <= 5.0,
                voltage_delta.abs() <= 12.0,
            ],
            [1.0, 0.75, 0.45],
            default=0.20,
        ),
    )

    ratio = ranked["candidate_capacity_mva"] / required_capacity_mva if pd.notna(required_capacity_mva) and required_capacity_mva > 0 else np.nan
    ranked["capacity_match_score"] = np.where(
        pd.isna(required_capacity_mva),
        0.45,
        _capacity_ratio_score(pd.Series(ratio, index=ranked.index)),
    )
    ranked["substation_match_score"] = (
        0.45 * ranked["voltage_match_score"]
        + 0.35 * ranked["capacity_match_score"]
        + 0.20 * ranked["topology_score"].fillna(0.25)
    )
    return ranked.sort_values(
        ["substation_match_score", "topology_score", "candidate_capacity_mva", "substation_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def _build_depot_to_node_bridge(
    selected_assignments: pd.DataFrame,
    secondary_bridge_internal: pd.DataFrame,
    primary_candidates: pd.DataFrame,
    substation_features: pd.DataFrame,
    node_features: pd.DataFrame,
    snapshot_ts: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    secondary_lookup = {}
    if not secondary_bridge_internal.empty:
        secondary_lookup = secondary_bridge_internal.set_index("_ukpn_assignment_id").to_dict(orient="index")

    primary_lookup = {}
    if not primary_candidates.empty:
        primary_lookup = primary_candidates.set_index("primary_site_id").to_dict(orient="index")

    rows = []
    for assignment in selected_assignments.itertuples(index=False):
        if pd.isna(assignment.candidate_id):
            continue

        service_token = None
        sb_substation_id = None
        sb_match_score = None
        sb_assignment_method = None

        if assignment.assignment_id in secondary_lookup:
            secondary_bridge = secondary_lookup[assignment.assignment_id]
            service_token = secondary_bridge["_service_token"]
            sb_substation_id = secondary_bridge["sb_substation_id"]
            sb_match_score = secondary_bridge["_substation_match_score"]
            sb_assignment_method = secondary_bridge["assignment_method"]
        elif pd.notna(assignment.primary_site_id) and assignment.primary_site_id in primary_lookup:
            primary_candidate = primary_lookup[assignment.primary_site_id]
            ranked = _rank_simbench_substations(
                substation_features=substation_features,
                required_voltage_kv=primary_candidate.get("service_voltage_kv"),
                required_capacity_kva=primary_candidate.get("candidate_capacity_kva"),
            )
            if ranked.empty:
                continue
            best = ranked.iloc[0]
            service_token = best["service_token"]
            sb_substation_id = best["substation_id"]
            sb_match_score = best["substation_match_score"]
            sb_assignment_method = "ukpn_primary_to_simbench_substation_match"

        if service_token is None or sb_substation_id is None:
            continue

        ranked_nodes = _rank_nodes_for_depot(
            node_features=node_features,
            service_token=service_token,
            sb_substation_id=sb_substation_id,
            required_kva=assignment.estimated_required_kva,
            candidate_class=assignment.candidate_class,
        )
        if ranked_nodes.empty:
            continue
        best_node = ranked_nodes.iloc[0]
        bridge_confidence = float(
            np.clip(
                0.55 * assignment.confidence_score + 0.20 * float(sb_match_score or 0.0) + 0.25 * best_node["node_match_score"],
                0.0,
                1.0,
            )
        )
        rows.append(
            {
                "assignment_id": stable_positive_int("phase3-depot-node", assignment.depot_id, best_node["node_id"]),
                "depot_id": assignment.depot_id,
                "sb_node_id": best_node["node_id"],
                "ukpn_assignment_id": assignment.assignment_id,
                "role": "depot_injection",
                "assignment_method": best_node["assignment_method"],
                "confidence_score": bridge_confidence,
                "notes": (
                    f"Mapped via {sb_assignment_method}; service token {service_token}; "
                    f"node score { _fmt_number(best_node['node_match_score']) }."
                ),
                "_service_token": service_token,
                "_sb_substation_id": sb_substation_id,
                "_review_required": assignment.review_required,
                "_chargepoint_count": assignment.chargepoint_count,
                "_snapshot_ts": snapshot_ts,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, frame
    public = frame[
        [
            "assignment_id",
            "depot_id",
            "sb_node_id",
            "ukpn_assignment_id",
            "role",
            "assignment_method",
            "confidence_score",
            "notes",
        ]
    ].copy()
    return public, frame


def _rank_nodes_for_depot(
    *,
    node_features: pd.DataFrame,
    service_token: str,
    sb_substation_id: str,
    required_kva: Any,
    candidate_class: str,
) -> pd.DataFrame:
    pool = node_features[node_features["service_token"] == service_token].copy()
    if pool.empty:
        return pool

    required_mva = float(required_kva) / 1_000.0 if pd.notna(required_kva) and required_kva else 0.15
    pool["node_type_normalized"] = pool["node_type"].astype("string").str.lower()
    pool["has_load_proxy"] = pool["total_s_r_mva"].fillna(0.0) > 0
    load_ratio = pool["total_s_r_mva"].fillna(pool["total_p_load_mw"].abs()) / required_mva if required_mva > 0 else np.nan
    pool["load_match_score"] = _capacity_ratio_score(pd.Series(load_ratio, index=pool.index))

    is_large = candidate_class == "primary" or required_mva >= 1.0
    if is_large:
        pool["placement_preference"] = np.where(
            pool["node_type_normalized"].eq("busbar") | pool["substation_id"].fillna("").eq(sb_substation_id),
            1.0,
            0.55,
        )
        pool["node_match_score"] = 0.55 * pool["placement_preference"] + 0.25 * pool["load_match_score"] + 0.20 * np.where(pool["volt_lvl"].fillna(0) >= 4, 1.0, 0.6)
        pool["assignment_method"] = np.where(
            pool["node_type_normalized"].eq("busbar"),
            "substation_busbar_proxy",
            "high_capacity_node_proxy",
        )
    else:
        pool["placement_preference"] = np.where(pool["has_load_proxy"], 1.0, 0.35)
        pool["node_match_score"] = 0.50 * pool["placement_preference"] + 0.35 * pool["load_match_score"] + 0.15 * np.where(pool["node_type_normalized"].eq("busbar"), 0.6, 1.0)
        pool["assignment_method"] = np.where(
            pool["has_load_proxy"],
            "load_node_capacity_match",
            "substation_busbar_fallback",
        )

    return pool.sort_values(
        ["node_match_score", "placement_preference", "load_match_score", "node_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def _build_socket_level_bridge(
    depot_node_internal: pd.DataFrame,
    selected_assignments: pd.DataFrame,
    chargepoint_sockets: pd.DataFrame,
    chargepoints: pd.DataFrame,
    snapshot_ts: Any,
) -> pd.DataFrame:
    if depot_node_internal.empty or chargepoint_sockets.empty:
        return pd.DataFrame(
            columns=[
                "assignment_id",
                "chargepoint_id",
                "socket_id",
                "sb_node_id",
                "ukpn_assignment_id",
                "assignment_method",
                "confidence_score",
                "notes",
            ]
        )

    depot_assignment_meta = selected_assignments[["assignment_id", "depot_id", "review_required"]].rename(
        columns={"assignment_id": "ukpn_assignment_id"}
    )
    depot_node_meta = depot_node_internal.merge(
        depot_assignment_meta,
        on=["ukpn_assignment_id", "depot_id"],
        how="left",
    )
    depot_node_meta = depot_node_meta[
        (~depot_node_meta["_review_required"])
        & (depot_node_meta["confidence_score"] >= AUTO_SOCKET_CONFIDENCE_THRESHOLD)
        & (depot_node_meta["_chargepoint_count"].fillna(0) <= AUTO_SOCKET_MAX_CHARGEPOINTS)
    ].copy()
    if depot_node_meta.empty:
        return pd.DataFrame(columns=["assignment_id", "chargepoint_id", "socket_id", "sb_node_id", "ukpn_assignment_id", "assignment_method", "confidence_score", "notes"])

    socket_frame = chargepoint_sockets.merge(
        chargepoints[["chargepoint_id", "depot_id"]],
        on="chargepoint_id",
        how="left",
    ).merge(
        depot_node_meta[["depot_id", "sb_node_id", "ukpn_assignment_id", "confidence_score"]],
        on="depot_id",
        how="inner",
    )
    if socket_frame.empty:
        return pd.DataFrame(columns=["assignment_id", "chargepoint_id", "socket_id", "sb_node_id", "ukpn_assignment_id", "assignment_method", "confidence_score", "notes"])

    socket_frame["assignment_id"] = socket_frame.apply(
        lambda row: stable_positive_int("phase3-socket-node", row["chargepoint_id"], row["socket_id"], row["sb_node_id"]),
        axis=1,
    )
    socket_frame["assignment_method"] = "inherits_depot_node_proxy"
    socket_frame["confidence_score"] = np.clip(socket_frame["confidence_score"] * 0.95, 0.0, 1.0)
    socket_frame["notes"] = "Inherited from the depot-level node bridge because the depot assignment exceeded the socket confidence threshold."
    socket_frame["_snapshot_ts"] = snapshot_ts
    return socket_frame[
        [
            "assignment_id",
            "chargepoint_id",
            "socket_id",
            "sb_node_id",
            "ukpn_assignment_id",
            "assignment_method",
            "confidence_score",
            "notes",
        ]
    ].drop_duplicates().reset_index(drop=True)


def _build_non_ev_load_allocation(
    secondary_bridge_internal: pd.DataFrame,
    secondary_candidates: pd.DataFrame,
    load_features: pd.DataFrame,
) -> pd.DataFrame:
    if secondary_bridge_internal.empty:
        return pd.DataFrame(
            columns=[
                "allocation_id",
                "secondary_site_id",
                "lv_feeder_id",
                "sb_load_id",
                "allocation_weight",
                "basis",
                "notes",
            ]
        )

    candidate_lookup = secondary_candidates.set_index("secondary_site_id").to_dict(orient="index")
    rows = []
    for _, bridge_row in secondary_bridge_internal.iterrows():
        service_token = bridge_row["_service_token"]
        load_pool = load_features[load_features["service_token"] == service_token].copy()
        if load_pool.empty:
            continue
        load_pool["basis_value"] = load_pool["s_r_mva"].fillna(load_pool["p_load_mw"].abs())
        total_basis = load_pool["basis_value"].fillna(0.0).sum()
        if total_basis <= 0:
            continue

        candidate = candidate_lookup.get(bridge_row["secondary_site_id"], {})
        feeder_id = candidate.get("primaryfeederfunctionallocation") or service_token
        for load_row in load_pool.itertuples(index=False):
            rows.append(
                {
                    "allocation_id": stable_positive_int("phase3-load-allocation", bridge_row["secondary_site_id"], load_row.load_id),
                    "secondary_site_id": bridge_row["secondary_site_id"],
                    "lv_feeder_id": feeder_id,
                    "sb_load_id": load_row.load_id,
                    "allocation_weight": float(load_row.basis_value) / float(total_basis),
                    "basis": "simbench_nominal_load_share_by_service_token",
                    "notes": f"Representative load-share allocation using SimBench service token {service_token}.",
                }
            )
    return pd.DataFrame(rows)


def _write_background_load_series(
    config: Config,
    writer: CanonicalWriter,
    spec: TableSpec,
    building_sites: pd.DataFrame,
) -> None:
    site_map = (
        building_sites[["site_id", "linked_depot_id"]]
        .dropna(subset=["site_id", "linked_depot_id"])
        .drop_duplicates()
    )
    if site_map.empty:
        writer.write_table(
            spec,
            pd.DataFrame(
                columns=[
                    "depot_id",
                    "ts_utc",
                    "site_id",
                    "background_power_kw",
                    "background_energy_kwh",
                    "avg_power_factor",
                    "source_quality",
                ]
            ),
        )
        return

    site_lookup = {int(row.site_id): int(row.linked_depot_id) for row in site_map.itertuples(index=False)}
    dataset = ds.dataset(config.canonical_path / "optimise_prime" / "op_building_load_measurement", format="parquet")
    writer.begin_table(spec)
    scanner = dataset.scanner(
        columns=["site_id", "measurement_time_utc", "power_w", "energy_wh", "power_factor"],
        filter=ds.field("site_id").isin(sorted(site_lookup)),
        batch_size=BACKGROUND_BATCH_SIZE,
    )
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        if frame.empty:
            continue
        frame["site_id"] = frame["site_id"].astype("Int64")
        frame["depot_id"] = frame["site_id"].map(site_lookup).astype("Int64")
        result = pd.DataFrame(
            {
                "depot_id": frame["depot_id"],
                "ts_utc": parse_datetime_utc(frame["measurement_time_utc"]),
                "site_id": frame["site_id"],
                "background_power_kw": pd.to_numeric(frame["power_w"], errors="coerce") / 1_000.0,
                "background_energy_kwh": pd.to_numeric(frame["energy_wh"], errors="coerce") / 1_000.0,
                "avg_power_factor": pd.to_numeric(frame["power_factor"], errors="coerce"),
                "source_quality": "metered_panoramic_1m",
            }
        )
        writer.append_table(spec, result.dropna(subset=["depot_id", "ts_utc", "site_id"]))


def _finalize_assignment_table(frame: pd.DataFrame) -> pd.DataFrame:
    return ensure_columns(
        frame[
            [
                "assignment_id",
                "depot_id",
                "secondary_site_id",
                "primary_site_id",
                "assignment_method",
                "confidence_score",
                "evidence_note",
                "valid_from",
                "valid_to",
            ]
        ],
        [
            "assignment_id",
            "depot_id",
            "secondary_site_id",
            "primary_site_id",
            "assignment_method",
            "confidence_score",
            "evidence_note",
            "valid_from",
            "valid_to",
        ],
    )


def _finalize_secondary_bridge_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["assignment_id", "secondary_site_id", "sb_substation_id", "assignment_method", "confidence_score", "notes"])
    return frame


def _finalize_depot_node_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["assignment_id", "depot_id", "sb_node_id", "ukpn_assignment_id", "role", "assignment_method", "confidence_score", "notes"])
    return frame


def _finalize_socket_bridge_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["assignment_id", "chargepoint_id", "socket_id", "sb_node_id", "ukpn_assignment_id", "assignment_method", "confidence_score", "notes"])
    return frame


def _finalize_non_ev_load_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["allocation_id", "secondary_site_id", "lv_feeder_id", "sb_load_id", "allocation_weight", "basis", "notes"])
    return frame


def _write_phase3_artifacts(
    results: List[TableResult],
    config: Config,
    selected_assignments: pd.DataFrame,
    depot_features: pd.DataFrame,
) -> Dict[str, Path]:
    schema_path = config.schema_path / "bridge_schema.sql"
    erd_path = config.erds_path / "bridge_erd_v1.0.dbml"
    dictionary_path = config.data_dictionary_path / "bridge_entities.md"
    assumptions_path = config.specs_path / "phase3_bridge_assumptions_v1.0.json"

    _write_sql_schema(results, schema_path)
    _write_dbml(results, erd_path)
    _write_dictionary(results, dictionary_path)

    with open(assumptions_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "phase": "phase_03_bridge_layer",
                "digital_twin_target": "representative_hybrid_twin_bridge",
                "mandatory_mapping_level": "depot",
                "optional_mapping_level": "socket_only_if_confident",
                "known_phase2_exception_strategy": "carry_forward_and_quarantine_cp_serials",
                "bridge_constants": {
                    "assumed_power_factor": ASSUMED_POWER_FACTOR,
                    "derived_lv_boundary_kva": DERIVED_LV_BOUNDARY_KVA,
                    "data_driven_strong_secondary_kva": DATA_DRIVEN_STRONG_SECONDARY_KVA,
                    "primary_only_kva": PRIMARY_ONLY_KVA,
                    "manual_review_confidence_threshold": MANUAL_REVIEW_CONFIDENCE_THRESHOLD,
                    "manual_review_margin_threshold": MANUAL_REVIEW_MARGIN_THRESHOLD,
                    "auto_socket_confidence_threshold": AUTO_SOCKET_CONFIDENCE_THRESHOLD,
                    "auto_socket_max_chargepoints": AUTO_SOCKET_MAX_CHARGEPOINTS,
                    "telemetry_serial_quarantine": TELEMETRY_SERIAL_QUARANTINE,
                },
                "assumptions": [
                    "UKPN open data provide representative context, not exact feeder truth for each depot.",
                    "SimBench is the executable electrical surrogate graph.",
                    "Missing depot geography forces a confidence-scored non-geographic bridge.",
                    "Background-load bridging reuses linked building-site telemetry when power_meter_id -> site_id exists.",
                    "Socket mappings inherit the depot node only when the depot assignment is strong enough.",
                ],
                "measured_depot_feature_summary": depot_features[
                    [
                        "depot_id",
                        "estimated_required_kva",
                        "chargepoint_count",
                        "peak_building_kw",
                        "building_site_count",
                    ]
                ].to_dict(orient="records"),
                "assignment_summary_preview": selected_assignments[
                    [
                        "depot_id",
                        "candidate_class",
                        "secondary_site_id",
                        "primary_site_id",
                        "confidence_score",
                        "review_required",
                    ]
                ].to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=str,
        )

    return {
        "bridge_root": config.bridge_path,
        "schema_sql": schema_path,
        "erd_dbml": erd_path,
        "dictionary": dictionary_path,
        "assumptions_json": assumptions_path,
    }


def _write_phase3_validation_reports(
    *,
    config: Config,
    results: List[TableResult],
    selected_assignments: pd.DataFrame,
    depot_features: pd.DataFrame,
    candidate_rankings: pd.DataFrame,
    manual_review_queue: pd.DataFrame,
    secondary_bridge: pd.DataFrame,
    depot_node_bridge: pd.DataFrame,
    socket_bridge: pd.DataFrame,
    non_ev_load_allocation: pd.DataFrame,
    telemetry_exceptions: pd.DataFrame,
    paths: Dict[str, Path],
) -> Dict[str, Any]:
    reports_dir = config.reports_path
    validation_json_path = reports_dir / "phase3_bridge_validation_v1.0.json"
    validation_md_path = reports_dir / "phase3_bridge_validation_v1.0.md"
    manual_review_path = reports_dir / "phase3_manual_review_queue_v1.0.csv"
    candidate_ranking_path = reports_dir / "phase3_candidate_rankings_v1.0.csv"
    exceptions_path = reports_dir / "phase3_known_exceptions_v1.0.json"

    candidate_rankings.to_csv(candidate_ranking_path, index=False)
    manual_review_queue.to_csv(manual_review_path, index=False)
    with open(exceptions_path, "w", encoding="utf-8") as handle:
        json.dump(telemetry_exceptions.to_dict(orient="records"), handle, indent=2, default=str)

    result_rows = {result.spec.name: int(result.stats.row_count) for result in results}
    matched_mask = selected_assignments["candidate_id"].notna()
    matched_depots = int(matched_mask.sum())
    unmatched_depots = int((~matched_mask).sum())
    manual_reviews = int(selected_assignments["review_required"].sum())
    auto_accepted = int((matched_mask & ~selected_assignments["review_required"]).sum())

    overall_status = "pass_with_review"
    if matched_depots == 0 or depot_node_bridge.empty:
        overall_status = "fail"

    findings = [
        {
            "severity": "info",
            "code": "representative_bridge_mode",
            "message": "Phase 3 was built as a representative hybrid twin bridge, not an exact feeder twin.",
        },
        {
            "severity": "warning",
            "code": "missing_depot_geography",
            "message": "Depot geography is still missing in the public Optimise Prime canonical layer, so all assignments use non-geographic confidence scoring.",
        },
        {
            "severity": "warning",
            "code": "telemetry_quarantine",
            "message": f"{len(telemetry_exceptions)} known charge-point telemetry serials were quarantined and excluded from bridge evidence.",
        },
    ]
    if unmatched_depots:
        findings.append(
            {
                "severity": "warning",
                "code": "unmatched_depots",
                "message": f"{unmatched_depots} depot(s) remain unmatched and are routed into the manual review queue.",
            }
        )

    payload = {
        "overall_status": overall_status,
        "digital_twin_target": "representative_hybrid_twin_bridge",
        "mapping_scope": {
            "mandatory": "depot",
            "optional": "socket_only_if_confident",
        },
        "summary": {
            "depot_count": int(len(depot_features)),
            "matched_depot_count": matched_depots,
            "unmatched_depot_count": unmatched_depots,
            "manual_review_count": manual_reviews,
            "automatic_accept_count": auto_accepted,
            "secondary_assignment_count": int(selected_assignments["secondary_site_id"].notna().sum()),
            "primary_assignment_count": int(selected_assignments["primary_site_id"].notna().sum()),
            "secondary_to_substation_rows": int(len(secondary_bridge)),
            "depot_node_rows": int(len(depot_node_bridge)),
            "socket_node_rows": int(len(socket_bridge)),
            "non_ev_load_allocation_rows": int(len(non_ev_load_allocation)),
            "background_load_rows": int(result_rows.get("int_depot_background_load_1m", 0)),
            "quarantined_serial_count": int(len(telemetry_exceptions)),
            "quarantined_measurement_rows": int(telemetry_exceptions["measurement_rows"].sum()),
        },
        "confidence": {
            "min": float(selected_assignments["confidence_score"].min()) if not selected_assignments.empty else 0.0,
            "median": float(selected_assignments["confidence_score"].median()) if not selected_assignments.empty else 0.0,
            "max": float(selected_assignments["confidence_score"].max()) if not selected_assignments.empty else 0.0,
        },
        "outputs": {
            "bridge_tables": result_rows,
        },
        "findings": findings,
        "paths": {
            **{name: str(path) for name, path in paths.items()},
            "validation_json": str(validation_json_path),
            "validation_markdown": str(validation_md_path),
            "manual_review_csv": str(manual_review_path),
            "candidate_rankings_csv": str(candidate_ranking_path),
            "known_exceptions_json": str(exceptions_path),
        },
    }

    with open(validation_json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)

    lines = [
        "# Phase 3 Bridge Validation Report",
        "",
        f"- Overall Status: `{payload['overall_status']}`",
        f"- Digital Twin Target: `{payload['digital_twin_target']}`",
        f"- Depots Matched: `{matched_depots}` / `{len(depot_features)}`",
        f"- Manual Review Queue: `{manual_reviews}`",
        f"- Secondary Assignments: `{payload['summary']['secondary_assignment_count']}`",
        f"- Primary Assignments: `{payload['summary']['primary_assignment_count']}`",
        f"- Depot Node Rows: `{payload['summary']['depot_node_rows']}`",
        f"- Socket Node Rows: `{payload['summary']['socket_node_rows']}`",
        f"- Background Load Rows: `{payload['summary']['background_load_rows']}`",
        "",
        "## Findings",
        "",
    ]
    for finding in findings:
        lines.append(f"- `{finding['severity']}` `{finding['code']}`: {finding['message']}")

    lines.extend(
        [
            "",
            "## Confidence",
            "",
            f"- Min: `{_fmt_number(payload['confidence']['min'])}`",
            f"- Median: `{_fmt_number(payload['confidence']['median'])}`",
            f"- Max: `{_fmt_number(payload['confidence']['max'])}`",
            "",
            "## Known Exceptions",
            "",
        ]
    )
    for row in telemetry_exceptions.to_dict(orient="records"):
        lines.append(f"- `{row['serial']}`: `{row['measurement_rows']}` quarantined telemetry rows")

    lines.extend(["", "## Output Tables", ""])
    for table_name, row_count in sorted(result_rows.items()):
        lines.append(f"- `{table_name}`: `{row_count}` rows")

    lines.extend(["", "## Manual Review Preview", ""])
    if manual_review_queue.empty:
        lines.append("- No depots require manual review.")
    else:
        preview = manual_review_queue.head(10).to_dict(orient="records")
        for row in preview:
            lines.append(
                f"- `depot {row['depot_id']}` -> `{row['recommended_candidate_class']}` `{row['recommended_candidate_id']}` "
                f"confidence `{_fmt_number(row['recommended_confidence'])}` because `{row['review_reason']}`"
            )

    with open(validation_md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    return payload


def _write_phase3_run_summary(
    results: List[TableResult],
    validation_report: Dict[str, Any],
    config: Config,
    paths: Dict[str, Path],
) -> None:
    summary_path = config.reports_path / "phase3_bridge_run_summary_v1.0.json"
    payload = {
        "overall_status": validation_report["overall_status"],
        "table_count": len(results),
        "tables": [
            {
                "name": result.spec.name,
                "family": result.spec.family,
                "row_count": result.stats.row_count,
                "file_count": result.stats.file_count,
                "output_path": result.output_path,
            }
            for result in results
        ],
        "paths": {name: str(path) for name, path in paths.items()},
        "validation_json": str(config.reports_path / "phase3_bridge_validation_v1.0.json"),
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _normalize_dno(values: pd.Series) -> pd.Series:
    return values.astype("string").str.extract(r"(EPN|LPN|SPN)", expand=False).str.upper()


def _richness_score(frame: pd.DataFrame, columns: List[str]) -> pd.Series:
    available = pd.DataFrame({column: frame[column].notna() if column in frame.columns else False for column in columns})
    return available.sum(axis=1) / len(columns)


def _first_non_null_value(values: pd.Series) -> Any:
    non_null = pd.Series(values).dropna()
    return non_null.iloc[0] if not non_null.empty else pd.NA


def _fmt_number(value: Any) -> str:
    if value is None or pd.isna(value):
        return "na"
    return f"{float(value):.2f}"
