"""Tests for the rebuilt Phase 0 external inventory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.phase0.inventory import run_external_inventory


def test_phase0_inventory_scans_numbered_folders_and_skips_tooling(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"

    depots_dir = raw_root / "1- OptimizePrime" / "WS2" / "Table 10 - depots"
    depots_dir.mkdir(parents=True)
    (depots_dir / "depots_202106.csv").write_text("depot_id,name\n1,Alpha\n", encoding="utf-8")

    cache_dir = raw_root / "1- OptimizePrime" / ".cache" / "ignored"
    cache_dir.mkdir(parents=True)
    (cache_dir / "cache.csv").write_text("x\n1\n", encoding="utf-8")

    ignored_non_numbered = raw_root / "datasets"
    ignored_non_numbered.mkdir(parents=True)
    (ignored_non_numbered / "outside.csv").write_text("x\n1\n", encoding="utf-8")

    result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )

    raw_manifest = pd.read_csv(result["paths"]["raw_manifest_csv"])
    assert len(raw_manifest) == 1
    assert raw_manifest.iloc[0]["source_system"] == "optimise_prime"
    assert raw_manifest.iloc[0]["rel_path_from_raw_root"].startswith("1- OptimizePrime/")


def test_phase0_inventory_fingerprints_xlsx_and_partitions_dundee(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"
    dundee_dir = raw_root / "5-Dundee"
    dundee_dir.mkdir(parents=True)

    source_frame = pd.DataFrame({"session_id": [1, 2], "energy_kwh": [10.5, 12.0]})
    xlsx_path = dundee_dir / "2024-01-sessions.xlsx"
    source_frame.to_excel(xlsx_path, index=False)

    result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )

    schema_registry = pd.read_csv(result["paths"]["schema_registry_csv"])
    raw_manifest = pd.read_csv(result["paths"]["raw_manifest_csv"])

    assert "XLSX" in set(schema_registry["detected_format"])
    assert raw_manifest.iloc[0]["logical_family_id"] == "dundee.sessions"

    summary = json.loads(Path(result["paths"]["inventory_summary_json"]).read_text(encoding="utf-8"))
    assert summary["counts_by_source"]["dundee"] == 1


def test_phase0_inventory_handles_large_csv_fields(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    huge_geometry = "X" * 300000
    (source_dir / "boundary.csv").write_text(
        f'Geo Point,Geo Shape,NAME\n"1,2","{huge_geometry}",Boundary\n',
        encoding="utf-8",
    )

    result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )

    schema_registry = pd.read_csv(result["paths"]["schema_registry_csv"])
    assert schema_registry.iloc[0]["schema_status"] == "fingerprinted"
    assert int(schema_registry.iloc[0]["row_count"]) == 1


def test_phase0_inventory_reclassifies_broken_variant_when_family_has_valid_sibling(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    (source_dir / "duplicate_family.csv").write_text("id,name\n1,Alpha\n", encoding="utf-8")
    (source_dir / "duplicate_family.geojson").write_text("{not-valid-json", encoding="utf-8")

    result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )

    schema_registry = pd.read_csv(result["paths"]["schema_registry_csv"])
    statuses = set(schema_registry["schema_status"])

    assert "fingerprinted" in statuses
    assert "family_variant_unreadable" in statuses


def test_phase0_inventory_handles_duplicate_csv_headers(tmp_path: Path):
    raw_root = tmp_path / "raw_root"
    registry_root = tmp_path / "implementation_root" / "registry"

    source_dir = raw_root / "3- UKPN" / "Network infrastructure"
    source_dir.mkdir(parents=True)
    (source_dir / "duplicate_headers.csv").write_text(
        "name,name,value\nAlpha,Beta,1\n",
        encoding="utf-8",
    )

    result = run_external_inventory(
        raw_root=raw_root,
        registry_root=registry_root,
        compute_checksums_enabled=False,
    )

    schema_registry = pd.read_csv(result["paths"]["schema_registry_csv"])
    assert schema_registry.iloc[0]["schema_status"] == "fingerprinted"
