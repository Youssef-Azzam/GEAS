from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "implementation_root" / "reports" / "hf_downloads" / "intake_registry"
OUT_CSV = OUT_DIR / "pf_surrogate_source_dataset_inventory.csv"
OUT_JSON = OUT_DIR / "pf_surrogate_source_dataset_inventory.json"
OUT_MD = OUT_DIR / "pf_surrogate_source_dataset_inventory.md"


def first_existing(pattern: str) -> Path | None:
    matches = sorted(PROJECT_ROOT.glob(pattern))
    return matches[0] if matches else None


def latest_snapshot(root: Path) -> Path | None:
    if not root.exists():
        return None
    snapshots = sorted([path for path in root.iterdir() if path.is_dir() and path.name.startswith("snapshot=")])
    return snapshots[-1] if snapshots else None


def size_bytes(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def row(
    dataset: str,
    category: str,
    role: str,
    status: str,
    path: Path | None,
    evidence: str,
    caveat: str,
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "category": category,
        "role": role,
        "status": status,
        "path": str(path) if path else "",
        "exists": bool(path and path.exists()),
        "size_bytes": size_bytes(path),
        "evidence": evidence,
        "caveat": caveat,
    }


def manifest_source_rows() -> list[dict[str, object]]:
    manifest = first_existing("implementation_root/solver/snapshot=*full6700_b50*/run_manifest.json")
    if not manifest:
        return []
    data = json.loads(manifest.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    source_hashes = data.get("source_snapshot_hashes") or {}
    for name, meta in source_hashes.items():
        raw_path = str((meta or {}).get("path") or "")
        local_path = raw_path.replace("/kaggle/working/distributed_kaggle_colab_bundle/", "")
        local = PROJECT_ROOT / local_path if local_path and not local_path.startswith("A:") else Path(local_path)
        rows.append(
            row(
                dataset=name,
                category="active_run_manifest_source",
                role="active_input_to_current_pf_surrogate_v2_generation",
                status="active_used",
                path=local,
                evidence=f"Listed in {manifest.relative_to(PROJECT_ROOT)} source_snapshot_hashes",
                caveat="This is what the completed Kaggle PF run declares as active provenance.",
            )
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = manifest_source_rows()

    ukpn_root = PROJECT_ROOT / "implementation_root" / "canonical" / "ukpn"
    os_root = PROJECT_ROOT / "data" / "processed" / "os" / "london"
    PROJECT_ROOT / "implementation_root" / "canonical" / "simbench"
    dundee_root = PROJECT_ROOT / "implementation_root" / "canonical" / "dundee"
    optimise_root = PROJECT_ROOT / "implementation_root" / "canonical" / "optimise_prime"

    known = [
        (
            "ukpn.network_infrastructure.ukpn_secondary_postcode_area",
            "UKPN/LPN network infrastructure",
            "available_secondary_area_evidence",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_secondary_postcode_area"),
            "Local canonical UKPN directory exists.",
            "Critical for checking whether project-generated secondary containers should be replaced or cross-audited.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_secondary_sites",
            "UKPN/LPN network infrastructure",
            "available_secondary_substation_site_evidence",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_secondary_sites"),
            "Local canonical UKPN directory exists.",
            "Should be used to audit secondary-area clustering and selected-area identifiers.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_secondary_site_transformers",
            "UKPN/LPN network infrastructure",
            "available_secondary_transformer_evidence",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_secondary_site_transformers"),
            "Local canonical UKPN directory exists.",
            "Useful for validating transformer capacity assumptions.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder",
            "UKPN observed/aggregated load",
            "available_lv_feeder_load_calibration",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder"),
            "Local canonical UKPN directory exists.",
            "This is exactly the kind of aggregate load evidence that is not in the active run manifest.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation",
            "UKPN observed/aggregated load",
            "available_secondary_substation_load_calibration",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation"),
            "Local canonical UKPN directory exists.",
            "Should be used for a stronger calibration pass; not currently declared as generation input.",
        ),
        (
            "ukpn.network_usage.ukpn_secondary_site_utilisation",
            "UKPN observed/aggregated load",
            "available_secondary_utilisation_benchmark",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_usage.ukpn_secondary_site_utilisation"),
            "Local canonical UKPN directory exists.",
            "Good benchmark for checking generated base-load and stress levels.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_low_carbon_technologies_secondary",
            "UKPN LCT evidence",
            "available_low_carbon_technology_context",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_low_carbon_technologies_secondary"),
            "Local canonical UKPN directory exists.",
            "Can validate EV/heat-pump penetration context by secondary area.",
        ),
        (
            "ukpn.network_infrastructure.uk_ev_charging_stations",
            "UKPN EV infrastructure",
            "public_ev_station_inventory",
            "active_used",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.uk_ev_charging_stations"),
            "Also listed as public_ev_snapshot in active run manifests.",
            "Active station inventory, but station-to-PCC assignment still needs QA for tiny-lateral overloads.",
        ),
        (
            "ukpn.network_infrastructure.ukpn_standard_profiles_electricity_demand",
            "UKPN demand profiles",
            "available_profile_calibration",
            "available_not_declared_active_in_current_pf_run",
            latest_snapshot(ukpn_root / "ukpn.network_infrastructure.ukpn_standard_profiles_electricity_demand"),
            "Local canonical UKPN directory exists.",
            "May be useful for local demand-shape calibration; current run uses SimBench profile shapes.",
        ),
        (
            "SimBench complete_data_mixed_all_0_sw.loadprofile",
            "Synthetic/benchmark profiles",
            "normalized_temporal_shape_library",
            "active_used_for_profile_shapes",
            first_existing("implementation_root/canonical/simbench/simbench.1_complete_data_mixed_all_0_sw.loadprofile/snapshot=*"),
            "Scenario factory writes profile_registry/profile_library and command used --use-simbench-profiles.",
            "Profile shapes only; not UK observed load magnitudes.",
        ),
        (
            "OS Open UPRN London",
            "OS spatial/building evidence",
            "uprn_and_customer_proxy",
            "active_used",
            os_root / "uprn_london.parquet",
            "Listed in active run manifest.",
            "Used as representative demand/customer evidence, not observed consumption.",
        ),
        (
            "OS buildings London",
            "OS spatial/building evidence",
            "building_footprint_context",
            "active_used",
            os_root / "buildings_london.parquet",
            "Listed in active run manifest.",
            "Supports representative topology/container construction.",
        ),
        (
            "OS roads London",
            "OS spatial/network evidence",
            "road_constrained_cable_routing_context",
            "active_used",
            os_root / "roads_london.parquet",
            "Listed in active run manifest.",
            "Used for representative cable paths, not exact UKPN LV cable truth.",
        ),
        (
            "Dundee EV sessions",
            "EV behavioural evidence",
            "available_ev_session_prior",
            "available_or_indirect_not_manifest_declared",
            latest_snapshot(dundee_root / "dundee.sessions"),
            "Local canonical Dundee sessions exist.",
            "Useful for EV session duration/timing priors; active run manifest does not declare it directly.",
        ),
        (
            "Optimise Prime workstreams",
            "EV/fleet/building demand evidence",
            "available_ev_and_load_calibration_benchmark",
            "available_not_declared_active_in_current_pf_run",
            optimise_root,
            "Local canonical Optimise Prime directories exist.",
            "Useful for calibration/benchmarking; not declared as active generation input for current PF run.",
        ),
    ]

    for item in known:
        rows.append(row(*item))

    df = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "path", "status"], keep="first")
    df.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")

    active_statuses = {"active_used", "active_used_for_profile_shapes"}
    active = df[df["status"].astype(str).isin(active_statuses)]
    available = df[~df.index.isin(active.index)]
    lines = [
        "# PF Surrogate Source Dataset Inventory",
        "",
        "This report separates datasets declared by the completed PF surrogate v2 run manifests from datasets that exist locally but were not declared as active generation inputs.",
        "",
        "## Active Current-Run Inputs",
        "",
        "| Dataset | Role | Path | Caveat |",
        "|---|---|---|---|",
    ]
    for _, item in active.iterrows():
        lines.append(f"| {item['dataset']} | {item['role']} | `{item['path']}` | {item['caveat']} |")
    lines.extend([
        "",
        "## Available But Not Declared Active",
        "",
        "| Dataset | Role | Path | Caveat |",
        "|---|---|---|---|",
    ])
    for _, item in available.iterrows():
        lines.append(f"| {item['dataset']} | {item['role']} | `{item['path']}` | {item['caveat']} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- The current PF surrogate run is representative/synthetic and UKPN/LPN anchored, not exact hidden UKPN LV cable truth.",
        "- UKPN smart-meter, substation, LV-feeder, and utilisation tables exist locally, but the current Kaggle manifests do not declare them as active inputs.",
        "- For stronger thesis defensibility, the next generator patch should calibrate base-load magnitudes and secondary-area selection against those aggregate UKPN load/utilisation datasets.",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
