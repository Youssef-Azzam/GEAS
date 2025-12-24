import json
from collections import defaultdict
from pathlib import Path


LAKE_ROOT = Path("implementation_root/dashboard/phase39_rehearsal_1000")
ROUTE_SOURCE = Path("dashboard/src/components/FinalTwin/Phase39RehearsalExplorer.jsx")
LOADER_SOURCE = Path("dashboard/src/data/loadPhase39Rehearsal.js")


def _read_json(relative_path):
    path = LAKE_ROOT / relative_path
    assert path.exists(), f"Missing dashboard topology visual artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _route_source():
    return ROUTE_SOURCE.read_text(encoding="utf-8")


def _current_selected_topology():
    source_audit = _read_json("topology_visual_source_audit.json")
    candidate_id = source_audit["topology_candidate_id"]
    candidate_index = _read_json("candidate_index.json")
    row = next(candidate for candidate in candidate_index if candidate["topology_candidate_id"] == candidate_id)
    return candidate_id, _read_json(row["topology_path"])


def test_selected_candidate_only_does_not_render_other_candidate_edges():
    candidate_id, topology = _current_selected_topology()
    edge_candidate_ids = {edge.get("topology_candidate_id") for edge in topology["edges"]}

    assert edge_candidate_ids == {candidate_id}
    assert "selectedCandidateOnly: true" in _route_source()
    assert "alternativeCandidates: false" in _route_source()


def test_service_edge_toggle_hides_service_approximations_by_default():
    _, topology = _current_selected_topology()
    service_edges = [edge for edge in topology["edges"] if edge.get("display_layer") == "generated_service_edge"]

    assert service_edges
    assert all(edge.get("hideable_layer") == "service_edges" for edge in service_edges)
    assert all(edge.get("truth_label") == "service/PCC approximation" for edge in service_edges)
    assert "servicePcc: false" in _route_source()
    assert "Show service/PCC approximations" in _route_source()


def test_gis_and_schematic_modes_are_separate_and_labelled():
    source = _route_source()

    assert "useState('gis')" in source
    assert "GIS Map View" in source
    assert "Schematic Topology View" in source
    assert "schematic layout, not geographic geometry." in source
    assert "MapContainer" in source


def test_accidental_duplicate_edges_fail_audit_contract():
    graph_audit = _read_json("topology_graph_validity_audit.json")

    assert graph_audit["acceptance"]["no_accidental_duplicate_edges"] is True
    assert graph_audit["summary"]["accidental_duplicate_count"] == 0
    assert graph_audit["summary"]["candidate_overlay_count"] == 0


def test_coordinate_availability_does_not_pretend_schematic_is_gis():
    geometry_audit = _read_json("topology_geometry_audit.json")
    source = _route_source()

    assert geometry_audit["acceptance"]["dashboard_knows_real_gis_vs_schematic"] is True
    assert "GIS geometry unavailable for this candidate; showing schematic only." in source
    assert "Stored cable polylines unavailable" in source


def test_default_map_readability_layers_do_not_show_everything_at_once():
    source = _route_source()
    visual_quality = _read_json("topology_visual_quality_report.json")

    assert "servicePcc: false" in source
    assert "alternativeCandidates: false" in source
    assert "selectedCandidateOnly: true" in source
    assert visual_quality["acceptance"]["at_least_10_production_areas_visually_clear"] is True
    assert visual_quality["acceptance"]["at_least_5_public_ev_areas_visually_clear"] is True
    assert visual_quality["acceptance"]["no_clear_area_has_candidate_overlay"] is True


def test_every_visible_edge_has_truth_labels_for_tooltip_payload():
    _, topology = _current_selected_topology()
    required_fields = {
        "electrical_edge_id",
        "element_type",
        "topology_candidate_id",
        "candidate_type",
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "geometry_source",
        "length_km",
    }

    for edge in topology["edges"]:
        missing = [field for field in required_fields if edge.get(field) is None]
        assert not missing, f"{edge.get('electrical_edge_id')} missing {missing}"
        assert edge.get("from_vn_kv") is not None or edge.get("vn_kv") is not None


def test_phase39_route_never_silently_loads_phase38_or_final_twin_topology():
    loader_source = LOADER_SOURCE.read_text(encoding="utf-8")
    manifest = _read_json("manifest.json")

    assert "/data/phase39_rehearsal_1000" in loader_source
    assert "final-twin" not in loader_source
    assert "phase3_8" not in loader_source
    assert manifest["topology_source"] == "phase3_9_london_rnm_lite"


def test_reported_duplicate_parallel_groups_are_explained():
    graph_audit = _read_json("topology_graph_validity_audit.json")
    allowed = {
        "legitimate_parallel_cable",
        "legitimate_switch_or_transformer_parallel",
        "service_duplicate",
        "accidental_duplicate",
        "different_candidate_overlay",
        "unknown_review",
    }
    duplicate_classes = defaultdict(int)
    for candidate in graph_audit["candidates"]:
        for group in candidate["duplicates"]["groups"]:
            duplicate_classes[group["classification"]] += 1
            assert group["classification"] in allowed

    assert duplicate_classes["accidental_duplicate"] == 0
    assert duplicate_classes["different_candidate_overlay"] == 0
