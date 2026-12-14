"""Tests for rebuilt Phase 2 UKPN observed graph construction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.phase2.ukpn_graph import GRAPH_FAMILY_IDS, run_phase2_ukpn_graph_build


def test_phase2_graph_build_writes_expected_outputs(tmp_path: Path):
    implementation_root, depot_mapping_path, canonical_snapshot_id = _build_minimal_phase1_snapshot(
        tmp_path,
        licence_area="LPN",
        primary_site_id="LPN-SITE-001",
        secondary_site_id="LPN-SS-001",
        secondary_transformer_id="LPN-SS-001-TP1-001",
        depot_candidate_id="LPN-SS-001",
    )

    result = run_phase2_ukpn_graph_build(
        implementation_root=implementation_root,
        canonical_snapshot_id=canonical_snapshot_id,
        graph_snapshot_id="20260101T010000Z",
        depot_mapping_path=depot_mapping_path,
    )

    assert result["counts"]["node_count"] > 0
    assert result["counts"]["edge_count"] > 0
    assert result["counts"]["unresolved_region_count"] == 1

    for path in result["paths"].values():
        assert Path(path).exists()

    nodes_df = pd.read_csv(result["paths"]["nodes_csv"])
    edges_df = pd.read_csv(result["paths"]["edges_csv"])
    unresolved_regions_df = pd.read_csv(result["paths"]["unresolved_regions_csv"])
    qa_df = pd.read_csv(result["paths"]["graph_qa_report_csv"])

    depot_edges = edges_df[edges_df["edge_type"] == "depot_attachment"]
    public_station_edges = edges_df[edges_df["edge_type"] == "public_station_attachment"]

    assert len(nodes_df[nodes_df["node_type"] == "depot_anchor"]) == 1
    assert len(depot_edges) == 1
    assert depot_edges.iloc[0]["to_node_id"] == "ukpn:secondary_site:LPN-SS-001"
    assert len(public_station_edges) == 1
    assert unresolved_regions_df.iloc[0]["depot_count"] == 1
    assert qa_df["status"].eq("pass").all()


def test_phase2_graph_build_resolves_transformer_prefix_fallback(tmp_path: Path):
    implementation_root, depot_mapping_path, canonical_snapshot_id = _build_minimal_phase1_snapshot(
        tmp_path,
        licence_area="SPN",
        primary_site_id="SPN-SITE-001",
        secondary_site_id="SPN-SS-001",
        secondary_transformer_id="SPN-S000000446260-TP1-00T1-001",
        depot_candidate_id="SPN-S000000446260",
    )

    result = run_phase2_ukpn_graph_build(
        implementation_root=implementation_root,
        canonical_snapshot_id=canonical_snapshot_id,
        graph_snapshot_id="20260101T020000Z",
        depot_mapping_path=depot_mapping_path,
    )

    edges_df = pd.read_csv(result["paths"]["edges_csv"])
    membership_df = pd.read_csv(result["paths"]["region_membership_csv"])
    qa_df = pd.read_csv(result["paths"]["graph_qa_report_csv"])

    depot_edge = edges_df[edges_df["edge_type"] == "depot_attachment"].iloc[0]
    depot_attrs = json.loads(depot_edge["attributes_json"])

    assert depot_edge["relation_method"] == "working_truth_transformer_prefix_baseline_v1"
    assert depot_edge["to_node_id"] == "ukpn:secondary_transformer:SPN-S000000446260-TP1-00T1-001"
    assert depot_attrs["resolved_target_node_type"] == "secondary_transformer_prefix"
    assert membership_df["membership_reason"].eq("attached_depot").any()
    assert qa_df["status"].eq("pass").all()


def _build_minimal_phase1_snapshot(
    tmp_path: Path,
    *,
    licence_area: str,
    primary_site_id: str,
    secondary_site_id: str,
    secondary_transformer_id: str,
    depot_candidate_id: str,
) -> tuple[Path, Path, str]:
    implementation_root = tmp_path / "implementation_root"
    canonical_snapshot_id = "20260101T000000Z"
    reports_root = implementation_root / "reports" / f"snapshot={canonical_snapshot_id}"
    canonical_root = implementation_root / "canonical"
    docs_root = implementation_root / "docs" / f"snapshot={canonical_snapshot_id}"
    reports_root.mkdir(parents=True, exist_ok=True)
    docs_root.mkdir(parents=True, exist_ok=True)
    (canonical_root / "latest_snapshot.json").parent.mkdir(parents=True, exist_ok=True)
    (canonical_root / "latest_snapshot.json").write_text(
        json.dumps(
            {
                "canonical_snapshot_id": canonical_snapshot_id,
                "reports_root": str(reports_root),
                "docs_root": str(docs_root),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    table_registry_rows: list[dict[str, str]] = []

    def write_family(family_id: str, frame: pd.DataFrame) -> None:
        source_system = family_id.split(".", 1)[0]
        table_path = canonical_root / source_system / family_id / f"snapshot={canonical_snapshot_id}"
        table_path.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(table_path / "part-00000.parquet", index=False)
        table_registry_rows.append(
            {
                "logical_family_id": family_id,
                "table_path": str(table_path),
            }
        )

    write_family(
        GRAPH_FAMILY_IDS["grid_supply_points"],
        pd.DataFrame(
            [
                {
                    "Geo Point": "51.5000,-0.1000",
                    "grid_supply_point_floc": primary_site_id,
                    "grid_supply_point": f"{licence_area} GSP",
                    "dno": licence_area,
                }
            ]
        ),
    )
    write_family(
        GRAPH_FAMILY_IDS["grid_and_primary_sites"],
        pd.DataFrame(
            [
                {
                    "Spatial Coordinates": "51.5000,-0.1000",
                    "SiteFunctionalLocation": primary_site_id,
                    "SiteName": f"{licence_area} Primary Site",
                    "LicenceArea": licence_area,
                    "SiteVoltage": "132",
                    "SiteType": "Primary",
                    "siteclassification": "primary",
                    "local_authority": "Test Authority",
                    "PostCode": "AB1 2CD",
                    "PowerTransformerCount": "1",
                }
            ]
        ),
    )
    write_family(
        GRAPH_FAMILY_IDS["primary_transformers"],
        pd.DataFrame(
            [
                {
                    "Spatial Coordinates": "51.5001,-0.1001",
                    "Functional Location": f"{primary_site_id}-PT1",
                    "Functional Location Name": f"{licence_area} Primary Transformer",
                    "Licence Area": licence_area,
                    "Operational Voltage (kV)": "132",
                    "ONAN Rating (kVA)": "20000",
                    "Site Functional Location": primary_site_id,
                    "SiteType": "Primary",
                    "Equipment": "Transformer",
                    "Primary Winding Voltage": "132",
                    "Secondary Winding Voltage": "11",
                    "Type": "2W",
                }
            ]
        ),
    )
    write_family(
        GRAPH_FAMILY_IDS["secondary_sites"],
        pd.DataFrame(
            [
                {
                    "functionallocation": secondary_site_id,
                    "substationalias": f"{licence_area} Secondary Site",
                    "DNO": licence_area,
                    "Latitude": "51.5002",
                    "Longitude": "-0.1002",
                    "SubstationVoltage": "11",
                    "onanrating": "1000",
                    "primaryfeederfunctionallocation": primary_site_id,
                    "localauthority": "Test Authority",
                    "postcode": "AB1 2CD",
                    "primaryfeeder": "PF-1",
                    "Utilisation Band": "40-60%",
                    "demand_headroom": "250",
                    "numberoftransformers": "1",
                    "CustomerCount": "25",
                }
            ]
        ),
    )
    write_family(
        GRAPH_FAMILY_IDS["secondary_site_transformers"],
        pd.DataFrame(
            [
                {
                    "geopoint": "51.50025,-0.10025",
                    "Transformer Functional Location": secondary_transformer_id,
                    "DNO": licence_area,
                    "Operating Voltage (kV)": "11",
                    "Onan Rating (kVA)": "1000",
                    "Secondary Site Functional Location": secondary_site_id,
                    "Primary Winding (kV)": "11",
                    "Secondary Winding (V)": "400",
                    "Manufacturer": "Test Manufacturer",
                    "Equipment Class": "Distribution Transformer",
                }
            ]
        ),
    )
    write_family(
        GRAPH_FAMILY_IDS["public_ev_stations"],
        pd.DataFrame(
            [
                {
                    "station_id": "station-1",
                    "name": "Public Station 1",
                    "latitude": 51.5003,
                    "longitude": -0.1003,
                    "rating_value": "150",
                    "operator": "Operator A",
                    "address": "1 Test Street",
                    "rating_text": "150 kW",
                    "total_devices": 2,
                    "location_url": "https://example.com/station-1",
                }
            ]
        ),
    )

    pd.DataFrame(table_registry_rows).to_csv(reports_root / "canonical_table_registry.csv", index=False)

    bridge_root = tmp_path / "bridge"
    bridge_root.mkdir(parents=True, exist_ok=True)
    depot_mapping_path = bridge_root / "depot_to_ukpn_final_v2.csv"
    pd.DataFrame(
        [
            {
                "depot_name": "Alpha Depot",
                "depot_id": 1,
                "power_meter_site_id": 1001,
                "lat": 51.50035,
                "lon": -0.10035,
                "chosen_ukpn_candidate": f"secondary:{depot_candidate_id}",
                "candidate_class": "secondary",
                "candidate_id": depot_candidate_id,
                "candidate_name": depot_candidate_id,
                "candidate_area": licence_area,
                "candidate_geo_text": "51.50025,-0.10025",
                "distance_km": 0.12,
                "candidate_voltage_kv": 11.0,
                "candidate_capacity_kva": 1000.0,
                "upstream_identity_confidence": 0.9,
                "upstream_review_status": "accepted",
                "confidence": 0.95,
                "review_status": "accepted",
                "raw_top_margin": 0.2,
                "local_rank": 1,
                "distance_score": 0.95,
                "region_score": 1.0,
                "voltage_score": 1.0,
                "capacity_score": 1.0,
                "demand_type_score": 1.0,
                "total_penalty": 0.0,
                "notes": "test working truth",
            }
        ]
    ).to_csv(depot_mapping_path, index=False)

    return implementation_root, depot_mapping_path, canonical_snapshot_id
