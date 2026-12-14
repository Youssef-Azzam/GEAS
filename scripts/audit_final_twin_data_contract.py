from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - optional outside docker
    pq = None


ROOT = Path(__file__).resolve().parents[1]
DOC_ROOT = ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild"
OUT_ROOT = ROOT / "data" / "project_intelligence"
NOW = datetime.now(timezone.utc).isoformat(timespec="seconds")
SAMPLE_ROWS = int(os.environ.get("FINAL_TWIN_AUDIT_SAMPLE_ROWS", "5000"))


DOCS_TO_SYNTHESIZE = [
    "52_Final_Twin_Dashboard_Complete_QA_Report.md",
    "53_EV_Station_Grid_Feature_Coverage_Report.md",
    "52_Grid_Digital_Twin_Data_Inventory_Dashboard_Readiness.md",
    "FINAL_TWIN_ROLE_DASHBOARD_REDESIGN_PLAN.md",
    "FINAL_TWIN_ROLE_DASHBOARD_IMPLEMENTATION_REPORT.md",
    "FINAL_TWIN_PROMPT3_PRECHECK.md",
    "FINAL_TWIN_DATA_API_SESSION_MAPPING.md",
    "FINAL_TWIN_ROLE_DASHBOARD_VISUAL_QA_REPORT.md",
    "FINAL_TWIN_ROLE_DASHBOARD_QA_REPORT.md",
]

EV_RL_DOC_NAMES = [
    "EV_SIDE_RL_MASTER_CURRICULUM_AND_CODE_READING_MANUAL.md",
    "EV_SIDE_RL_GRID_ADVISORY_LAB_WALKTHROUGH.md",
    "EV_SIDE_RL_FULL_PROJECT_PORTABLE_CONTEXT_RUNBOOK.md",
    "feeder_rl_agent_onboarding_and_results.md",
    "EV_SIDE_FEEDER_RL_TRAINING_AND_SCALING_WALKTHROUGH.md",
]


INVENTORY_ROOTS = [
    ROOT / "dashboard" / "public" / "data" / "final-twin-v3",
    ROOT / "dashboard" / "dist" / "data" / "final-twin-v3",
    ROOT / "dashboard" / "public" / "data" / "final-twin-v3-empirical-balanced",
    ROOT / "dashboard" / "dist" / "data" / "final-twin-v3-empirical-balanced",
    ROOT / "archive" / "dashboard_data",
    ROOT / "data" / "digital_twin_outputs",
    ROOT / "outputs" / "evside_feeder_rl",
    ROOT / "outputs" / "evside_portable_context_exports",
    ROOT / "outputs" / "grid_advisory_replay",
    ROOT / "outputs" / "advisory",
    ROOT / "implementation_root" / "advisory_service",
    ROOT / "src" / "grid_advisory",
]

EV_SIDE_DOC_ROOT = ROOT / "EV-side" / "ev-smart-charging-MARL" / "ev-smart-charging-MARL" / "docs"

SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".tmp",
    "_tmp",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

TABLE_EXTENSIONS = {".csv", ".json", ".jsonl", ".parquet", ".gz"}
MAX_INVENTORY_ROWS = int(os.environ.get("FINAL_TWIN_AUDIT_MAX_INVENTORY_ROWS", "90000"))
MAX_FILES_PER_DIRECTORY = int(os.environ.get("FINAL_TWIN_AUDIT_MAX_FILES_PER_DIRECTORY", "250"))
SAMPLE_REGIONS = {
    "phase3_9_secondary_area_LPN-S000000006001",
    "phase3_9_secondary_area_LPN-S000000006004",
    "phase3_9_secondary_area_LPN-S000000006016",
    "phase3_9_secondary_area_LPN-S000000006019",
    "phase3_9_secondary_area_LPN-S000000006020",
}


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except Exception:
        try:
            return path.resolve().relative_to(ROOT.resolve()).as_posix()
        except Exception:
            return str(path)


def source_id(path: Path) -> str:
    return "src_" + hashlib.sha1(rel(path).encode("utf-8", errors="ignore")).hexdigest()[:12]


def read_text(path: Path, max_chars: int = 250_000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    return text[:max_chars]


def read_json_any(path: Path) -> Any:
    opener = gzip.open if path.name.endswith(".gz") else open
    mode = "rt"
    with opener(path, mode, encoding="utf-8", errors="replace") as fh:
        return json.load(fh)


def normalize_json_to_df(obj: Any) -> pd.DataFrame:
    if isinstance(obj, list):
        return pd.json_normalize(obj)
    if isinstance(obj, dict):
        list_items = [(k, v) for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if list_items:
            key, value = max(list_items, key=lambda item: len(item[1]))
            df = pd.json_normalize(value)
            df.insert(0, "_json_parent_key", key)
            return df
        flat = {}
        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                flat[key] = json.dumps(value, ensure_ascii=False)[:5000]
            else:
                flat[key] = value
        return pd.DataFrame([flat])
    return pd.DataFrame({"value": [obj]})


def load_table_sample(path: Path) -> tuple[pd.DataFrame, int | None, str]:
    ext = path.suffix.lower()
    name = path.name.lower()
    if name.endswith(".json.gz"):
        obj = read_json_any(path)
        df = normalize_json_to_df(obj)
        return df.head(SAMPLE_ROWS), len(df), "json.gz"
    if ext == ".json":
        obj = read_json_any(path)
        df = normalize_json_to_df(obj)
        return df.head(SAMPLE_ROWS), len(df), "json"
    if ext == ".jsonl":
        df = pd.read_json(path, lines=True, nrows=SAMPLE_ROWS)
        return df, None, "jsonl_sample"
    if ext == ".csv":
        df = pd.read_csv(path, nrows=SAMPLE_ROWS, low_memory=False)
        row_count = None
        try:
            with path.open("rb") as fh:
                row_count = max(sum(1 for _ in fh) - 1, 0)
        except Exception:
            pass
        return df, row_count, "csv_sample" if row_count and row_count > SAMPLE_ROWS else "csv"
    if ext == ".parquet":
        if pq is None:
            raise RuntimeError("pyarrow is not available for parquet profiling")
        pf = pq.ParquetFile(path)
        row_count = pf.metadata.num_rows if pf.metadata else None
        frames = []
        remaining = SAMPLE_ROWS
        for i in range(pf.num_row_groups):
            if remaining <= 0:
                break
            table = pf.read_row_group(i)
            part = table.to_pandas()
            frames.append(part.head(remaining))
            remaining -= len(frames[-1])
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return df, row_count, "parquet_sample" if row_count and row_count > SAMPLE_ROWS else "parquet"
    raise ValueError(f"Unsupported table extension: {path.name}")


def infer_generation(path: Path) -> str:
    p = rel(path).lower()
    if "ev-side" in p or "evside" in p:
        return "evside"
    if "advisory" in p or "grid_advisory" in p:
        return "advisory"
    if "empirical-balanced" in p or "empirical_balanced" in p or "balanced_plus_older" in p:
        return "v3_empirical_balanced"
    if "final-twin-v3" in p or "/v3/" in p or "\\v3\\" in str(path).lower():
        return "v3_physical"
    if "v3" in p:
        return "v3_old"
    if "surrogate_v2" in p or "_v2" in p or "v2_" in p:
        return "v2"
    if "v1" in p:
        return "v1"
    return "unknown"


def infer_category(path: Path, is_dir: bool = False) -> str:
    p = rel(path).lower()
    n = path.name.lower()
    if "final-twin-v3" in p or "dashboard_data/final-twin" in p:
        if "scenario-load" in p:
            return "scenario_loads"
        if "asset" in n:
            return "station_asset_table"
        if "node" in n:
            return "topology_nodes"
        if "edge" in n or "cable" in n:
            return "topology_edges"
        if "transformer" in n:
            return "transformer_links"
        if "scenario" in n or "manifest" in n or "summary" in n or "region_index" in n:
            return "static_dashboard_bundle"
        return "static_dashboard_bundle"
    if "dundee" in p or "session" in n:
        if "library" in n or "normalized" in n:
            return "station_session_normalized"
        return "station_session_raw"
    if "injection" in n or "timeseries" in n or "time_series" in n:
        return "injection_timeseries"
    if "pf" in n and ("label" in n or "node" in n or "edge" in n):
        return "pf_label_table"
    if "opf" in p or "opf" in n:
        return "opf_overlay" if "overlay" in n or "post_pf" in n else "opf_label_table"
    if "station" in n and ("metadata" in n or "canonical" in p):
        return "canonical_station_metadata"
    if "manifest" in n or "scenario_index" in n or "scenario" in n:
        return "scenario_manifest"
    if "advisory" in p and ("fixture" in n or "demo" in n):
        return "advisory_fixture"
    if "advisory" in p and "model" in n and "manifest" in n:
        return "advisory_model_manifest"
    if "schema" in n or "contract" in n or "api" in n:
        return "api_contract"
    if "evside" in p or "ev-side" in p or "rl" in p:
        return "evside_rl_context"
    if n.endswith(".md") or "report" in n or "qa" in n:
        return "qa_report"
    return "unknown"


def infer_entity_type(path: Path, columns: list[str] | None = None) -> str:
    p = rel(path).lower()
    n = path.name.lower()
    cols = set(c.lower() for c in (columns or []))
    if {"station_id", "asset_id"} & cols or "assets" in n:
        return "EVStation"
    if "nodes" in n or "bus" in n or "node_id" in cols:
        return "GridNode"
    if "edges" in n or "cables" in n or "edge_id" in cols:
        return "GridEdge"
    if "transformer" in n:
        return "Transformer"
    if "scenario_index" in n or "scenarios" in n or "scenario_id" in cols:
        return "ScenarioSummary"
    if "session" in n:
        return "StationSession"
    if "injection" in n or "time_index" in cols:
        return "StationTrace48"
    if "advisory" in p:
        return "AdvisoryResult"
    if "manifest" in n or "summary" in n:
        return "AreaSummary"
    return "unknown"


def dashboard_relevance(path: Path, category: str) -> str:
    if category in {
        "static_dashboard_bundle",
        "support_api_source",
        "pf_label_table",
        "pf_timeseries",
        "scenario_manifest",
        "scenario_loads",
        "injection_timeseries",
        "station_asset_table",
        "canonical_station_metadata",
        "advisory_fixture",
        "advisory_model_manifest",
        "evside_rl_context",
        "station_session_normalized",
        "station_session_raw",
        "opf_label_table",
        "opf_overlay",
    }:
        return "high"
    if category in {"qa_report", "api_contract"}:
        return "medium"
    return "low"


def role_relevance(category: str) -> str:
    mapping = {
        "static_dashboard_bundle": "grid_operator;ev_operator;admin",
        "support_api_source": "grid_operator;ev_operator;admin",
        "pf_label_table": "grid_operator;admin",
        "pf_timeseries": "grid_operator;ev_operator;admin",
        "scenario_loads": "grid_operator;ev_operator;admin",
        "injection_timeseries": "ev_operator;grid_operator;admin",
        "station_asset_table": "ev_operator;grid_operator;admin",
        "canonical_station_metadata": "ev_operator;admin",
        "station_session_raw": "admin;researcher_future",
        "station_session_normalized": "ev_operator;admin;researcher_future",
        "advisory_fixture": "ev_operator;admin",
        "advisory_model_manifest": "admin;researcher_future",
        "evside_rl_context": "ev_operator;researcher_future;admin",
        "opf_label_table": "grid_operator;admin;researcher_future",
        "opf_overlay": "grid_operator;admin;researcher_future",
        "api_contract": "admin;researcher_future",
        "qa_report": "admin;researcher_future",
    }
    return mapping.get(category, "admin")


def should_profile_file(path: Path, category: str) -> tuple[bool, str]:
    n = path.name.lower()
    ext = path.suffix.lower()
    if n.endswith(".json.gz"):
        ext = ".gz"
    if ext not in TABLE_EXTENSIONS:
        return False, "not a table-like file"
    if path.stat().st_size > 250_000_000:
        return False, "large table inventoried only; sample manually if needed"
    if category in {
        "static_dashboard_bundle",
        "station_asset_table",
        "topology_nodes",
        "topology_edges",
        "transformer_links",
        "scenario_manifest",
        "scenario_loads",
        "injection_timeseries",
        "station_session_normalized",
        "station_session_raw",
        "canonical_station_metadata",
        "pf_label_table",
        "pf_timeseries",
        "opf_label_table",
        "opf_overlay",
        "advisory_fixture",
        "advisory_model_manifest",
        "api_contract",
        "evside_rl_context",
        "qa_report",
    }:
        return True, ""
    return False, "category is low dashboard relevance"


def walk_inventory() -> list[dict[str, Any]]:
    roots = [p for p in INVENTORY_ROOTS if p.exists()]
    if EV_SIDE_DOC_ROOT.exists():
        roots.append(EV_SIDE_DOC_ROOT)
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in roots:
        if is_dashboard_bundle_root(root):
            rows.extend(inventory_dashboard_bundle(root))
            continue
        if root == ROOT / "data" / "digital_twin_outputs":
            rows.extend(inventory_digital_twin_outputs(root))
            continue
        for cur, dirs, files in os.walk(root):
            cur_path = Path(cur)
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            original_dir_count = len(dirs)
            dirs[:] = [d for d in dirs if should_descend(root, cur_path / d)]
            skipped_dir_count = original_dir_count - len(dirs)
            if cur_path in seen:
                continue
            seen.add(cur_path)
            category = infer_category(cur_path, is_dir=True)
            try:
                st = cur_path.stat()
                rows.append(inventory_row(cur_path, True, st, category))
            except Exception:
                pass
            if skipped_dir_count:
                rows.append(skipped_directory_row(cur_path, skipped_dir_count, "repeated/generated child folders skipped by bounded audit"))
            relevant_files = [f for f in files if relevant_file_for_inventory(root, cur_path / f)]
            skipped_count = max(len(files) - len(relevant_files), 0)
            if skipped_count:
                rows.append(skipped_directory_row(cur_path, skipped_count, "non-dashboard or repeated shard files skipped by bounded audit"))
            for file_name in relevant_files[:MAX_FILES_PER_DIRECTORY]:
                path = cur_path / file_name
                if path in seen:
                    continue
                seen.add(path)
                try:
                    st = path.stat()
                except Exception:
                    continue
                category = infer_category(path)
                rows.append(inventory_row(path, False, st, category))
            if len(relevant_files) > MAX_FILES_PER_DIRECTORY:
                rows.append(skipped_directory_row(cur_path, len(relevant_files) - MAX_FILES_PER_DIRECTORY, "directory file cap reached; representative files inventoried"))
            if len(rows) >= MAX_INVENTORY_ROWS:
                rows.append(skipped_directory_row(root, 0, "global inventory row cap reached"))
                return rows
    return rows


def inventory_digital_twin_outputs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    rows.append(inventory_row(root, True, root.stat(), infer_category(root, is_dir=True)))
    try:
        children = list(root.iterdir())
    except Exception:
        children = []
    for child in children:
        try:
            rows.append(inventory_row(child, child.is_dir(), child.stat(), infer_category(child, is_dir=child.is_dir())))
        except Exception:
            continue

    targeted = [
        (root / "reports", 1, 300),
        (root / "training_datasets", 5, 700),
        (root / "hf_downloads" / "intake_registry", 3, 700),
        (root / "hf_downloads", 1, 250),
        (root / "opf_ac_ev_kaggle_outputs", 4, 500),
        (root / "opf_proxy_canary", 3, 300),
        (root / "opf_shift_canary", 3, 300),
        (root / "surrogate_outputs", 3, 300),
        (root / "v3", 3, 300),
        (root / "_manifests", 3, 300),
    ]
    for path, max_depth, max_files in targeted:
        rows.extend(limited_inventory_walk(path, max_depth=max_depth, max_files=max_files))

    canonical = root / "canonical"
    if canonical.exists():
        rows.append(inventory_row(canonical, True, canonical.stat(), infer_category(canonical, is_dir=True)))
        for child_name in ["dundee", "optimise_prime", "ukpn", "open_charge_map", "nrel", "acn"]:
            child = canonical / child_name
            if child.exists():
                rows.extend(limited_inventory_walk(child, max_depth=4, max_files=180))
        rows.append(skipped_directory_row(canonical, 0, "canonical raw source folders summarized; repeated raw shards not fully traversed"))
    return dedupe_inventory_rows(rows)


def limited_inventory_walk(root: Path, max_depth: int, max_files: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    root_parts = len(root.parts)
    file_count = 0
    for cur, dirs, files in os.walk(root):
        cur_path = Path(cur)
        depth = len(cur_path.parts) - root_parts
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if depth >= max_depth:
            skipped = len(dirs)
            dirs[:] = []
            if skipped:
                rows.append(skipped_directory_row(cur_path, skipped, "max depth reached"))
        try:
            rows.append(inventory_row(cur_path, True, cur_path.stat(), infer_category(cur_path, is_dir=True)))
        except Exception:
            pass
        relevant = [f for f in files if relevant_file_for_inventory(root, cur_path / f)]
        if len(relevant) < len(files):
            rows.append(skipped_directory_row(cur_path, len(files) - len(relevant), "non-dashboard files skipped"))
        for f in relevant:
            if file_count >= max_files:
                rows.append(skipped_directory_row(cur_path, len(relevant), "targeted file cap reached"))
                return rows
            path = cur_path / f
            try:
                rows.append(inventory_row(path, False, path.stat(), infer_category(path)))
                file_count += 1
            except Exception:
                continue
    return rows


def dedupe_inventory_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for row in rows:
        key = (row.get("relative_path"), row.get("file_or_folder"), row.get("reason_if_skipped"))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def is_dashboard_bundle_root(path: Path) -> bool:
    p = rel(path).lower()
    return (
        "dashboard/public/data/final-twin" in p
        or "dashboard/dist/data/final-twin" in p
        or "archive/dashboard_data" in p
    )


def inventory_dashboard_bundle(bundle: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        rows.append(inventory_row(bundle, True, bundle.stat(), infer_category(bundle, is_dir=True)))
    except Exception:
        return rows
    top_files = ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"]
    for name in top_files:
        path = bundle / name
        if path.exists():
            rows.append(inventory_row(path, False, path.stat(), infer_category(path)))
    regions_root = bundle / "regions"
    if regions_root.exists():
        rows.append(inventory_row(regions_root, True, regions_root.stat(), infer_category(regions_root, is_dir=True)))
        region_count = estimate_region_count(bundle)
        skipped = max(region_count - len(SAMPLE_REGIONS), 0) if region_count else 0
        rows.append(skipped_directory_row(regions_root, skipped, "dashboard region folders represented by bundle index; sample regions inventoried explicitly"))
        for region in sorted(SAMPLE_REGIONS):
            rdir = regions_root / region
            if not rdir.exists():
                continue
            rows.append(inventory_row(rdir, True, rdir.stat(), infer_category(rdir, is_dir=True)))
            for name in [
                "area-detail.json.gz",
                "assets.json",
                "assets.json.gz",
                "cables.json",
                "cables.json.gz",
                "edges.json",
                "edges.json.gz",
                "gnn.json",
                "gnn.json.gz",
                "loads.json",
                "loads.json.gz",
                "nodes.json",
                "nodes.json.gz",
                "scenarios.json",
                "scenarios.json.gz",
                "transformers.json",
                "transformers.json.gz",
                "validation.json",
                "validation.json.gz",
            ]:
                path = rdir / name
                if path.exists():
                    rows.append(inventory_row(path, False, path.stat(), infer_category(path)))
            sdir = rdir / "scenario-loads"
            if sdir.exists():
                rows.append(inventory_row(sdir, True, sdir.stat(), infer_category(sdir, is_dir=True)))
                readme = sdir / "README.json"
                if readme.exists():
                    rows.append(inventory_row(readme, False, readme.stat(), infer_category(readme)))
    return rows


def estimate_region_count(bundle: Path) -> int:
    path = bundle / "region_index.json"
    if not path.exists():
        return 0
    try:
        obj = read_json_any(path)
        return len(obj) if isinstance(obj, list) else 0
    except Exception:
        return 0


def should_descend(root: Path, path: Path) -> bool:
    rel_path = rel(path).lower()
    root_rel = rel(root).lower()
    depth = len(Path(rel_path).parts) - len(Path(root_rel).parts)
    name = path.name.lower()
    if name in SKIP_DIRS:
        return False
    if "dashboard/public/data/final-twin" in rel_path or "dashboard/dist/data/final-twin" in rel_path or "archive/dashboard_data" in rel_path:
        parts = Path(rel_path).parts
        if "regions" in parts:
            idx = parts.index("regions")
            if len(parts) > idx + 1 and parts[idx + 1] not in SAMPLE_REGIONS:
                return False
        return depth <= 4
    if "implementation_root/advisory_service" in rel_path or "src/grid_advisory" in rel_path:
        return depth <= 5
    if "outputs/evside" in rel_path or "outputs/grid_advisory" in rel_path or "outputs/advisory" in rel_path:
        return depth <= 5
    if "ev-side/" in rel_path:
        return depth <= 2
    if "data/digital_twin_outputs" in rel_path:
        if "canonical/dundee" in rel_path and depth > 5:
            return False
        if "surrogate_outputs" in rel_path and depth > 5:
            return False
        if "training_datasets" in rel_path and depth > 7:
            return False
        if "hf_downloads" in rel_path and depth > 6:
            return False
        if "opf" in rel_path and depth > 7:
            return False
        return depth <= 6
    return depth <= 4


def relevant_file_for_inventory(root: Path, path: Path) -> bool:
    rel_path = rel(path).lower()
    ext = ".json.gz" if path.name.lower().endswith(".json.gz") else path.suffix.lower()
    if "dashboard/public/data/final-twin" in rel_path or "dashboard/dist/data/final-twin" in rel_path or "archive/dashboard_data" in rel_path:
        return ext in TABLE_EXTENSIONS
    if "implementation_root/advisory_service" in rel_path or "src/grid_advisory" in rel_path:
        return ext in {".py", ".json", ".md", ".ini"}
    if "ev-side/" in rel_path:
        return ext in {".md", ".json", ".csv", ".parquet"}
    keywords = [
        "dashboard",
        "scenario",
        "session",
        "station",
        "asset",
        "metadata",
        "injection",
        "pf_",
        "opf",
        "label",
        "manifest",
        "coverage",
        "advisory",
        "evside",
        "rl",
        "balanced",
    ]
    return ext in TABLE_EXTENSIONS or any(k in rel_path for k in keywords)


def skipped_directory_row(path: Path, count: int, reason: str) -> dict[str, Any]:
    return {
        "source_id": source_id(path) + "_skipped",
        "path": str(path),
        "relative_path": rel(path),
        "file_or_folder": "folder_skip_note",
        "extension": "",
        "size_bytes": "",
        "modified_time": "",
        "inferred_data_generation": infer_generation(path),
        "source_category": infer_category(path, is_dir=True),
        "dashboard_relevance": "medium",
        "role_relevance": "admin;researcher_future",
        "likely_entity_type": "unknown",
        "should_profile": False,
        "reason_if_skipped": f"{reason}; skipped_count={count}",
        "risk_notes": "Bounded audit did not recursively profile every repeated raw shard.",
    }


def inventory_row(path: Path, is_dir: bool, st: os.stat_result, category: str) -> dict[str, Any]:
    should, reason = (False, "folder") if is_dir else should_profile_file(path, category)
    ext = "" if is_dir else (".json.gz" if path.name.lower().endswith(".json.gz") else path.suffix.lower())
    risk_notes = []
    generation = infer_generation(path)
    if generation in {"v1", "v2"}:
        risk_notes.append("historical/non-final generation; do not use as dashboard truth")
    if category == "station_session_raw":
        risk_notes.append("raw observed sessions are not joined to station/scenario/time_index")
    if "empirical-balanced" in rel(path).lower() or "empirical_balanced" in rel(path).lower():
        risk_notes.append("empirical-balanced is training/diversity source; local solved PF payload may be incomplete")
    if category in {"opf_label_table", "opf_overlay"}:
        risk_notes.append("OPF artifacts require validation before final dashboard evidence")
    return {
        "source_id": source_id(path),
        "path": str(path),
        "relative_path": rel(path),
        "file_or_folder": "folder" if is_dir else "file",
        "extension": ext,
        "size_bytes": 0 if is_dir else st.st_size,
        "modified_time": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "inferred_data_generation": generation,
        "source_category": category,
        "dashboard_relevance": dashboard_relevance(path, category),
        "role_relevance": role_relevance(category),
        "likely_entity_type": infer_entity_type(path),
        "should_profile": should,
        "reason_if_skipped": reason,
        "risk_notes": "; ".join(risk_notes),
    }
