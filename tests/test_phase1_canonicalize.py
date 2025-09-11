"""Tests for rebuilt Phase 1 canonicalization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.phase0.inventory import run_external_inventory
from src.phase1.canonicalize import run_lossless_phase1_canonicalization


def test_phase1_canonicalize_writes_lineage_columns(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    implementation_root = tmp_path / "implementation_root"

    source_dir = raw_root / "1- OptimizePrime" / "WS2" / "Table 10 - depots"
    source_dir.mkdir(parents=True)
    (source_dir / "depots_202106.csv").write_text("depot_id,name\n1,Alpha\n2,Beta\n", encoding="utf-8")

    phase0_result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )
    registry_snapshot_dir = Path(phase0_result["paths"]["raw_manifest_csv"]).parent

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=implementation_root,
    )

    table_registry = pd.read_csv(phase1_result["paths"]["canonical_table_registry_csv"])
    sample_path = Path(table_registry.iloc[0]["table_path"])
    sample_part = sorted(sample_path.glob("*.parquet"))[0]
    sample_frame = pd.read_parquet(sample_part)

    assert "dt_raw_file_id" in sample_frame.columns
    assert "dt_raw_row_number" in sample_frame.columns
    assert "dt_row_hash" in sample_frame.columns
    assert list(sample_frame["name"]) == ["Alpha", "Beta"]


def test_phase1_canonicalize_builds_summary_and_dictionary(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    implementation_root = tmp_path / "implementation_root"

    source_dir = raw_root / "5-Dundee"
    source_dir.mkdir(parents=True)
    source_frame = pd.DataFrame({"session_id": [1], "energy_kwh": [10.5]})
    source_frame.to_excel(source_dir / "2024-01-sessions.xlsx", index=False)

    phase0_result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )
    registry_snapshot_dir = Path(phase0_result["paths"]["raw_manifest_csv"]).parent

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=implementation_root,
    )

    summary = json.loads(Path(phase1_result["paths"]["phase1_canonical_summary_json"]).read_text(encoding="utf-8"))
    dictionary_text = Path(phase1_result["paths"]["phase1_canonical_data_dictionary_md"]).read_text(encoding="utf-8")

    assert summary["logical_family_count"] == 1
    assert "dundee.sessions" in dictionary_text


def test_phase1_canonicalize_normalizes_binary_parquet_cells(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    implementation_root = tmp_path / "implementation_root"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    source_frame = pd.DataFrame(
        {
            "name": ["A", "B"],
            "geometry_blob": [b"\x01\x02\x03", b"\xAA\xBB\xCC"],
        }
    )
    source_frame.to_parquet(source_dir / "binary_geometry.parquet", index=False)

    phase0_result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )
    registry_snapshot_dir = Path(phase0_result["paths"]["raw_manifest_csv"]).parent

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=implementation_root,
    )

    table_registry = pd.read_csv(phase1_result["paths"]["canonical_table_registry_csv"])
    sample_path = Path(table_registry.iloc[0]["table_path"])
    sample_part = sorted(sample_path.glob("*.parquet"))[0]
    sample_frame = pd.read_parquet(sample_part)

    assert sample_frame["geometry_blob"].str.startswith("base64:").all()
    assert sample_frame["dt_row_hash"].notna().all()


def test_phase1_canonicalize_handles_non_utf8_geojson(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    implementation_root = tmp_path / "implementation_root"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Caf\xe9 boundary"},
                "geometry": {"type": "Point", "coordinates": [0.0, 0.0]},
            }
        ],
    }
    (source_dir / "latin1_boundary.geojson").write_bytes(json.dumps(payload, ensure_ascii=False).encode("latin1"))

    phase0_result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )
    registry_snapshot_dir = Path(phase0_result["paths"]["raw_manifest_csv"]).parent

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=implementation_root,
    )

    table_registry = pd.read_csv(phase1_result["paths"]["canonical_table_registry_csv"])
    sample_path = Path(table_registry.iloc[0]["table_path"])
    sample_part = sorted(sample_path.glob("*.parquet"))[0]
    sample_frame = pd.read_parquet(sample_part)

    assert sample_frame.loc[0, "name"] == "Caf\xe9 boundary"
    assert sample_frame.loc[0, "geometry_type"] == "Point"


def test_phase1_reclassifies_unreadable_variant_when_family_is_covered(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    implementation_root = tmp_path / "implementation_root"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    pd.DataFrame({"value": [1, 2]}).to_parquet(source_dir / "duplicate_family.parquet", index=False)
    (source_dir / "duplicate_family.geojson").write_text("{this-is-not-valid-json", encoding="utf-8")

    phase0_result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )
    registry_snapshot_dir = Path(phase0_result["paths"]["raw_manifest_csv"]).parent

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=implementation_root,
    )

    quality_report = pd.read_csv(phase1_result["paths"]["canonical_quality_report_csv"])
    unreadable_rows = quality_report[quality_report["status"] == "family_variant_unreadable"]

    assert not unreadable_rows.empty
    assert unreadable_rows.iloc[0]["logical_family_id"].endswith("duplicate_family")
