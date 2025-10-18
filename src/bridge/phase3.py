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
