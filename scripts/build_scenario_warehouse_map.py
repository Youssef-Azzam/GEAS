"""Build scenario-level maps across local manifests and Hugging Face campaign ZIPs."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_BASE_PREFIX = "pylovo_backbone_uprn_simbench"


def now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def snapshot_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("snapshot="):
            return part.split("=", 1)[1]
    return path.parent.name


def normalize_area(value: Any) -> str:
    text = str(value)
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    return text.strip()


def classify_dataset_group(path: Path, snapshot_id: str) -> str:
    text = path.as_posix().lower() + " " + snapshot_id.lower()
    if "v3_physical_empirical_balanced_v2_all48_full4395" in text:
        return "v3_empirical_balanced_v2_all48_full4395"
    if "v3_physical_remaining3446" in text or "remaining3446" in text:
        return "v3_remaining3446_all48"
    if "v3_physical_remaining510" in text or "remaining510" in text:
        return "v3_remaining510_boundary_heavy"
    if "eligible4395_v3b_all48" in text:
        return "v3_eligible4395_v3b_all48_wave176"
    if "eligible4395_v3b_sampled6" in text:
        return "v3_eligible4395_v3b_sampled6_wave176"
    if "fix1" in text or "pf_surrogate_v2" in text or "v2_" in text:
        return "fix1_or_legacy_v2"
    if "/v3/" in text or "v3" in text:
        return "other_v3_local"
    return "other_local"


def infer_worker_id(snapshot_id: str) -> str:
    patterns = [
        r"(eb48(?:on|off)\d{3})",
        r"(eb48rec\d{3})",
        r"(bal48on\d{3})",
        r"(v3_online_\d{3})",
        r"(v3on\d{3})",
        r"(rv3fof\d{3})",
        r"(r39(?:on|off)\d{3})",
        r"(k42w\d{3})",
        r"(worker\d+)",
    ]
    for pat in patterns:
        match = re.search(pat, snapshot_id, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return ""


def list_hf_campaign_files() -> pd.DataFrame:
    from huggingface_hub import HfApi

    api = HfApi()
    rows: list[dict[str, Any]] = []
    prefixes = [
        getattr(item, "path", "")
        for item in api.list_repo_tree(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            path_in_repo=HF_BASE_PREFIX,
            recursive=False,
        )
    ]
    for prefix in prefixes:
        for item in api.list_repo_tree(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            path_in_repo=prefix,
            recursive=True,
        ):
            path = str(getattr(item, "path", "")).replace("\\", "/")
            size = int(getattr(item, "size", None) or 0)
            if not path.lower().endswith(".zip"):
                continue
            rows.append(
                {
                    "hf_campaign_prefix": prefix,
                    "hf_path": path,
                    "hf_zip_name": Path(path).name,
                    "hf_size_bytes": size,
                    "hf_size_mb": round(size / 1024**2, 3),
                    "worker_id": infer_worker_id(path),
                }
            )
    return pd.DataFrame(rows)


def build_hf_lookup(hf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    lookup: dict[str, list[dict[str, Any]]] = {}
    if hf.empty:
        return lookup
    for row in hf.to_dict(orient="records"):
        worker = str(row.get("worker_id") or "")
        if worker:
            lookup.setdefault(worker.lower(), []).append(row)
    return lookup


def has_pf_contract(manifest_path: Path, snapshot_id: str) -> dict[str, bool]:
    parts = list(manifest_path.parts)
    solver_root = None
    topology_roots: list[Path] = []
    if "scenario_factory" in parts:
        idx = parts.index("scenario_factory")
        impl_root = Path(*parts[:idx])
        solver_root = impl_root / "solver" / f"snapshot={snapshot_id}"
        topology_roots = [
            impl_root / "topology" / f"snapshot={snapshot_id}",
            impl_root / "topology" / "phase3_9" / f"snapshot={snapshot_id}",
        ]
    topology_root = next((p for p in topology_roots if p.exists()), topology_roots[0] if topology_roots else Path())
    return {
        "has_labels": bool(solver_root and (solver_root / "labels.parquet").exists()),
        "has_pf_node_labels": bool(solver_root and (solver_root / "pf_node_labels.parquet").exists()),
        "has_pf_edge_labels": bool(solver_root and (solver_root / "pf_edge_labels.parquet").exists()),
        "has_injection_timeseries": bool((manifest_path.parent / "injection_timeseries.parquet").exists()),
        "has_electrical_nodes": bool((topology_root / "electrical_nodes.parquet").exists()),
        "has_electrical_edges": bool((topology_root / "electrical_edges.parquet").exists()),
    }


def scenario_map(hf_lookup: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    manifests = sorted(DATA_ROOT.rglob("scenario_manifest.parquet"))
    for manifest_path in manifests:
        snapshot_id = snapshot_from_path(manifest_path)
        dataset_group = classify_dataset_group(manifest_path, snapshot_id)
        worker_id = infer_worker_id(snapshot_id)
        hf_matches = hf_lookup.get(worker_id.lower(), []) if worker_id else []
        preferred_hf = hf_matches[0] if hf_matches else {}
        files = has_pf_contract(manifest_path, snapshot_id)
        try:
            df = pd.read_parquet(manifest_path)
        except Exception as exc:
            rows.append(
                {
                    "dataset_group": dataset_group,
                    "snapshot_id": snapshot_id,
                    "worker_id": worker_id,
                    "scenario_id": "",
                    "secondary_area_id": "",
                    "area_id_normalized": "",
                    "scenario_family": "",
                    "read_error": repr(exc),
                    "manifest_path": safe_rel(manifest_path),
                    **files,
                }
            )
            continue
        for record in df.to_dict(orient="records"):
            scenario_id = str(record.get("scenario_id", ""))
            area = str(record.get("secondary_area_id", ""))
            rows.append(
                {
                    "dataset_group": dataset_group,
                    "snapshot_id": snapshot_id,
                    "worker_id": worker_id,
                    "scenario_id": scenario_id,
                    "secondary_area_id": area,
                    "area_id_normalized": normalize_area(area),
                    "scenario_family": str(record.get("scenario_family", "")),
                    "scenario_category": str(record.get("scenario_category", "")),
                    "pf_campaign_mode": str(record.get("pf_campaign_mode", "")),
                    "read_error": "",
                    "manifest_path": safe_rel(manifest_path),
                    "hf_campaign_prefix": str(preferred_hf.get("hf_campaign_prefix", "")),
                    "hf_source_zip_path": str(preferred_hf.get("hf_path", "")),
                    "hf_source_zip_name": str(preferred_hf.get("hf_zip_name", "")),
                    "hf_source_available_by_worker_id": bool(hf_matches),
                    **files,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        file_cols = [
            "has_labels",
            "has_pf_node_labels",
            "has_pf_edge_labels",
            "has_injection_timeseries",
            "has_electrical_nodes",
            "has_electrical_edges",
        ]
        out["pf_ready_for_opf"] = out[file_cols].fillna(False).all(axis=1)
        out["training_primary"] = out["dataset_group"].eq("v3_empirical_balanced_v2_all48_full4395")
        out["training_candidate_addon"] = out["dataset_group"].isin(
            [
                "v3_remaining3446_all48",
                "v3_remaining510_boundary_heavy",
                "v3_eligible4395_v3b_all48_wave176",
                "other_v3_local",
            ]
        )
    return out


def summarize(scenarios: pd.DataFrame, hf: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if scenarios.empty:
        return summary
    group_summary = (
        scenarios.groupby("dataset_group")
        .agg(
            scenario_rows=("scenario_id", "count"),
            unique_scenarios=("scenario_id", "nunique"),
            area_count=("area_id_normalized", "nunique"),
            snapshot_count=("snapshot_id", "nunique"),
            pf_ready_rows=("pf_ready_for_opf", "sum"),
        )
        .reset_index()
    )
    primary = scenarios[scenarios["training_primary"]]
    candidate = scenarios[scenarios["training_candidate_addon"]]
    summary.update(
        {
            "scenario_rows_total_local": int(len(scenarios)),
            "unique_scenario_ids_total_local": int(scenarios["scenario_id"].nunique()),
            "local_area_count_total": int(scenarios["area_id_normalized"].nunique()),
            "primary_training_rows": int(len(primary)),
            "primary_training_areas": int(primary["area_id_normalized"].nunique()),
            "candidate_addon_rows": int(len(candidate)),
            "candidate_addon_areas": int(candidate["area_id_normalized"].nunique()),
            "hf_zip_paths": int(len(hf)),
            "hf_unique_zip_names": int(hf["hf_zip_name"].nunique()) if not hf.empty else 0,
            "groups": group_summary.to_dict(orient="records"),
        }
    )
    return summary


def main() -> int:
    out_dir = DATA_ROOT / "_manifests" / f"scenario_warehouse_map_{now_tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    hf = list_hf_campaign_files()
    hf_lookup = build_hf_lookup(hf)
    scenarios = scenario_map(hf_lookup)
    summary = summarize(scenarios, hf)

    hf.to_csv(out_dir / "hf_campaign_zip_inventory.csv", index=False)
    scenarios.to_csv(out_dir / "local_scenario_level_warehouse_map.csv", index=False)

    if not scenarios.empty:
        scenarios[scenarios["training_primary"]].to_csv(out_dir / "training_primary_scenarios.csv", index=False)
        scenarios[scenarios["training_candidate_addon"]].to_csv(out_dir / "training_candidate_addon_scenarios.csv", index=False)
        scenarios[~scenarios["pf_ready_for_opf"]].to_csv(out_dir / "local_scenarios_not_pf_ready_for_opf.csv", index=False)

        area_summary = (
            scenarios.groupby(["area_id_normalized", "dataset_group"])
            .agg(
                scenario_rows=("scenario_id", "count"),
                scenario_families=("scenario_family", "nunique"),
                snapshots=("snapshot_id", "nunique"),
                pf_ready_rows=("pf_ready_for_opf", "sum"),
            )
            .reset_index()
            .sort_values(["area_id_normalized", "dataset_group"])
        )
        area_summary.to_csv(out_dir / "area_dataset_coverage_summary.csv", index=False)

        primary_keys = set(
            zip(
                scenarios.loc[scenarios["training_primary"], "area_id_normalized"],
                scenarios.loc[scenarios["training_primary"], "scenario_family"],
            )
        )
        addon = scenarios[scenarios["training_candidate_addon"]].copy()
        addon["area_family_exists_in_primary"] = [
            (area, family) in primary_keys
            for area, family in zip(addon["area_id_normalized"], addon["scenario_family"])
        ]
        addon[~addon["area_family_exists_in_primary"]].to_csv(
            out_dir / "candidate_scenarios_not_in_primary_by_area_family.csv",
            index=False,
        )

    (out_dir / "scenario_warehouse_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Scenario Warehouse Map",
        "",
        f"Generated: `{summary.get('generated_at_utc')}`",
        "",
        f"- Local scenario rows: `{summary.get('scenario_rows_total_local', 0)}`",
        f"- Primary training scenario rows: `{summary.get('primary_training_rows', 0)}`",
        f"- Candidate add-on scenario rows: `{summary.get('candidate_addon_rows', 0)}`",
        f"- HF ZIP paths: `{summary.get('hf_zip_paths', 0)}`",
        f"- HF unique ZIP names: `{summary.get('hf_unique_zip_names', 0)}`",
        "",
        "Exact scenario-level rows for remote-only ZIPs require downloading/extracting those ZIPs; HF currently exposes ZIP files, not standalone scenario manifests.",
    ]
    (out_dir / "scenario_warehouse_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), **summary}, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
