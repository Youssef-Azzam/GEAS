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


def pick_profile_files(inventory: list[dict[str, Any]]) -> list[Path]:
    file_rows = [r for r in inventory if r["file_or_folder"] == "file" and r["should_profile"]]
    picks: list[Path] = []

    def add_if_exists(rel_path: str) -> None:
        path = ROOT / rel_path
        if path.exists() and path not in picks:
            picks.append(path)

    for base in [
        "dashboard/public/data/final-twin-v3",
        "dashboard/public/data/final-twin-v3-empirical-balanced",
        "dashboard/dist/data/final-twin-v3",
        "dashboard/dist/data/final-twin-v3-empirical-balanced",
        "archive/dashboard_data/final-twin-v3_20260523T000047Z",
    ]:
        for name in ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"]:
            add_if_exists(f"{base}/{name}")

    demo_regions = [
        "phase3_9_secondary_area_LPN-S000000006019",
        "phase3_9_secondary_area_LPN-S000000006016",
        "phase3_9_secondary_area_LPN-S000000006001",
    ]
    table_names = [
        "assets.json",
        "assets.json.gz",
        "nodes.json",
        "nodes.json.gz",
        "edges.json",
        "edges.json.gz",
        "cables.json",
        "cables.json.gz",
        "transformers.json",
        "transformers.json.gz",
        "loads.json",
        "loads.json.gz",
        "scenarios.json",
        "scenarios.json.gz",
        "validation.json",
        "validation.json.gz",
        "area-detail.json.gz",
        "scenario-loads/README.json",
    ]
    for bundle in ["dashboard/public/data/final-twin-v3", "dashboard/public/data/final-twin-v3-empirical-balanced"]:
        for region in demo_regions:
            for name in table_names:
                add_if_exists(f"{bundle}/regions/{region}/{name}")

    keywords = [
        "ev_session_library.parquet",
        "station_session",
        "session",
        "canonical",
        "station",
        "injection",
        "pf_node",
        "pf_edge",
        "pf_labels",
        "opf_ac",
        "opf_shift",
        "latest_balanced_training_dataset.json",
        "active_model_manifest.json",
        "manifest",
        "coverage",
    ]
    max_by_keyword = defaultdict(int)
    for row in sorted(file_rows, key=lambda r: (r["size_bytes"], r["relative_path"])):
        r = row["relative_path"].lower()
        path = ROOT / row["relative_path"]
        if not path.exists():
            path = Path(row["path"])
        if path in picks:
            continue
        for keyword in keywords:
            if keyword in r and max_by_keyword[keyword] < 10:
                if row["size_bytes"] <= 250_000_000:
                    picks.append(path)
                    max_by_keyword[keyword] += 1
                break
        if len(picks) >= 160:
            break
    return picks


def semantic_type_for_column(col: str) -> str:
    c = col.lower()
    if c.endswith("_id") or c in {"id", "station_id", "scenario_id", "asset_id"}:
        return "id"
    if "name" in c or "label" in c or "address" in c:
        return "display_name"
    if c in {"latitude", "longitude", "x", "y"} or "geometry" in c:
        return "geography" if c != "geometry" else "geometry"
    if any(k in c for k in ["bus", "node", "edge", "cable", "topology", "transformer"]):
        return "grid_topology"
    if any(k in c for k in ["kv", "kva", "ohm", "rating", "max_i", "capacity"]):
        return "electrical_rating"
    if any(k in c for k in ["v_min", "v_max", "voltage", "loading", "pf_converged", "headroom"]):
        return "electrical_result"
    if any(k in c for k in ["p_kw", "q_kvar", "base", "load", "injection"]):
        return "load_input"
    if any(k in c for k in ["connector", "charger", "ev_capacity", "assigned_kw"]):
        return "ev_capacity"
    if "session" in c:
        return "ev_session"
    if any(k in c for k in ["scenario", "suite", "family", "tier", "class"]):
        return "scenario_metadata"
    if any(k in c for k in ["model", "prediction", "score", "uq", "ood"]):
        return "model_output"
    if any(k in c for k in ["verdict", "allowed", "recommend", "audit", "reason_code"]):
        return "advisory_output"
    if any(k in c for k in ["source", "truth", "provenance", "worker", "shard"]):
        return "provenance"
    if any(k in c for k in ["qa", "valid", "error", "warning"]):
        return "QA"
    if any(k in c for k in ["raw", "debug", "json"]):
        return "raw_debug"
    return "unknown"


def label_for_column(col: str) -> str:
    labels = {
        "p_kw": "Active power",
        "q_kvar": "Reactive power",
        "p_ev_kw": "EV load",
        "p_base_kw": "Base load",
        "total_kw": "Total load",
        "v_min_pu": "Minimum voltage",
        "v_max_pu": "Maximum voltage",
        "max_loading_percent": "Maximum loading",
        "max_line_loading_percent": "Line loading",
        "max_trafo_loading_percent": "Transformer loading",
        "station_id": "Station ID",
        "scenario_id": "Scenario",
        "secondary_area_id": "Area",
        "asset_pcc_synthetic_bus_id": "PCC bus",
        "p_ev_capacity_kw": "EV capacity",
        "assigned_kw": "Assigned station kW",
    }
    return labels.get(col, col.replace("_", " ").strip().title())


def unit_for_column(col: str) -> str:
    c = col.lower()
    if c.endswith("_kw") or c in {"p_kw", "p_ev_kw", "total_kw"}:
        return "kW"
    if c.endswith("_kvar") or c == "q_kvar":
        return "kvar"
    if c.endswith("_kva"):
        return "kVA"
    if c.endswith("_kv") or c == "vn_kv":
        return "kV"
    if c.endswith("_pu") or "voltage" in c:
        return "p.u."
    if "percent" in c or c.endswith("_rate"):
        return "%"
    if "longitude" in c or "latitude" in c:
        return "deg"
    if "time_index" in c or c.endswith("_step"):
        return "step"
    return ""


def role_visibility_for_column(col: str, sem: str) -> str:
    c = col.lower()
    if sem in {"raw_debug"} or c in {"geometry", "raw_sources", "connectors_json"}:
        return "admin"
    if sem in {"electrical_result", "grid_topology", "electrical_rating"}:
        return "grid_operator;admin;ev_operator_advanced"
    if sem in {"ev_capacity", "ev_session", "load_input", "advisory_output"}:
        return "ev_operator;grid_operator;admin"
    if sem in {"id", "provenance"}:
        return "admin;default_if_shortened"
    return "grid_operator;ev_operator;admin"


def missing_policy_for_column(col: str, sem: str) -> str:
    c = col.lower()
    if "session" in c:
        return "show partial/missing chip; do not fabricate rows"
    if sem in {"electrical_result"}:
        return "show unavailable when solved PF payload is absent"
    if sem in {"raw_debug"}:
        return "hide outside Admin"
    return "hide if unimportant; explain if panel-critical"


def zero_policy_for_column(col: str) -> str:
    c = col.lower()
    if c == "p_base_kw":
        return "zero is valid for EV-only node; label as not modeled premises base load"
    if c in {"p_kw", "q_kvar", "p_ev_kw", "active_session_count"}:
        return "zero is valid at inactive time steps"
    if "loading" in c or "voltage" in c:
        return "zero suspicious unless explicitly not modeled"
    return "zero allowed when domain permits"


def profile_tables(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    registry: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    for path in paths:
        table_id = "tbl_" + hashlib.sha1(rel(path).encode()).hexdigest()[:12]
        try:
            df, row_count, mode = load_table_sample(path)
            cols = list(df.columns)
            entity = infer_entity_type(path, cols)
            cat = infer_category(path)
            gen = infer_generation(path)
            registry.append({
                "table_id": table_id,
                "path": str(path),
                "relative_path": rel(path),
                "row_count": row_count if row_count is not None else len(df),
                "sample_row_count": len(df),
                "column_count": len(cols),
                "file_size": path.stat().st_size,
                "entity_type": entity,
                "generation_version": gen,
                "primary_keys_guess": guess_primary_keys(cols),
                "foreign_keys_guess": guess_foreign_keys(cols),
                "has_geometry": bool({"geometry", "latitude", "longitude"} & set(c.lower() for c in cols)),
                "has_time_index": any(c.lower() == "time_index" for c in cols),
                "has_scenario_id": any(c.lower() == "scenario_id" for c in cols),
                "has_secondary_area_id": any(c.lower() in {"secondary_area_id", "area_id", "region_key"} for c in cols),
                "has_station_id": any(c.lower() == "station_id" for c in cols),
                "has_asset_id": any(c.lower() == "asset_id" for c in cols),
                "has_electrical_node_id": any("electrical_node_id" == c.lower() for c in cols),
                "has_pcc_bus": any("pcc" in c.lower() and "bus" in c.lower() for c in cols),
                "has_pf_labels": any(c.lower() in {"v_min_pu", "v_max_pu", "max_loading_percent", "pf_converged"} for c in cols),
                "has_session_ids": any("session_ids" in c.lower() for c in cols),
                "has_ev_load_trace": any(c.lower() in {"p_ev_kw", "p_ev_capacity_kw", "assigned_kw"} or ("ev" in c.lower() and "kw" in c.lower()) for c in cols),
                "has_base_load": any("base" in c.lower() and ("kw" in c.lower() or "kvar" in c.lower()) for c in cols),
                "has_total_load": any("total" in c.lower() and "kw" in c.lower() for c in cols),
                "has_voltage": any("voltage" in c.lower() or c.lower().startswith("v_") for c in cols),
                "has_loading": any("loading" in c.lower() for c in cols),
                "dashboard_usable_now": dashboard_usable_now(cat, cols, gen),
                "notes": f"profile_mode={mode}; sampled={len(df)} rows; category={cat}",
            })
            columns.extend(profile_columns(table_id, df))
        except Exception as exc:
            registry.append({
                "table_id": table_id,
                "path": str(path),
                "relative_path": rel(path),
                "row_count": "",
                "sample_row_count": 0,
                "column_count": 0,
                "file_size": path.stat().st_size if path.exists() else "",
                "entity_type": infer_entity_type(path),
                "generation_version": infer_generation(path),
                "primary_keys_guess": "",
                "foreign_keys_guess": "",
                "has_geometry": False,
                "has_time_index": False,
                "has_scenario_id": False,
                "has_secondary_area_id": False,
                "has_station_id": False,
                "has_asset_id": False,
                "has_electrical_node_id": False,
                "has_pcc_bus": False,
                "has_pf_labels": False,
                "has_session_ids": False,
                "has_ev_load_trace": False,
                "has_base_load": False,
                "has_total_load": False,
                "has_voltage": False,
                "has_loading": False,
                "dashboard_usable_now": "unknown",
                "notes": f"profile_error={type(exc).__name__}: {exc}",
            })
    return registry, columns


def guess_primary_keys(cols: list[str]) -> str:
    priority = ["station_id", "asset_id", "scenario_id", "electrical_node_id", "electrical_edge_id", "synthetic_bus_id"]
    return ";".join([c for c in priority if c in cols])


def guess_foreign_keys(cols: list[str]) -> str:
    keys = [c for c in cols if c.endswith("_id") or "bus_id" in c or c in {"region_key", "secondary_area_id", "scenario_id"}]
    return ";".join(keys[:20])


def dashboard_usable_now(category: str, cols: list[str], gen: str) -> str:
    if gen in {"v1", "v2"}:
        return "no"
    if category in {"station_session_raw"}:
        return "admin_only_raw"
    if category in {"station_session_normalized"}:
        return "partial" if not {"station_id", "scenario_id", "time_index"} <= set(cols) else "yes"
    if category in {"opf_label_table", "opf_overlay"}:
        return "partial_pending_validation"
    if gen == "v3_empirical_balanced":
        return "partial_training_context_not_default_truth"
    return "yes"


def profile_columns(table_id: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    total = len(df)
    for col in df.columns:
        s = df[col]
        non_null = int(s.notna().sum())
        null_count = int(total - non_null)
        sem = semantic_type_for_column(str(col))
        numeric = pd.to_numeric(s, errors="coerce")
        finite = numeric[~numeric.isna()]
        is_num = len(finite) > 0 and len(finite) >= max(1, non_null * 0.5)
        finite_num = finite.astype(float) if is_num else finite
        zero_count = int((finite_num == 0).sum()) if is_num else int((s.astype(str).str.strip() == "0").sum()) if total else 0
        examples = [safe_scalar(v) for v in s.dropna().head(5).tolist()]
        try:
            unique_count = int(s.nunique(dropna=True)) if total else 0
        except TypeError:
            unique_count = int(s.dropna().map(lambda value: json.dumps(value, default=str, sort_keys=True) if isinstance(value, (dict, list, tuple)) else str(value)).nunique()) if total else 0
        row = {
            "table_id": table_id,
            "column_name": col,
            "dtype": str(s.dtype),
            "non_null_count": non_null,
            "null_count": null_count,
            "null_rate": round(null_count / total, 6) if total else "",
            "zero_count": zero_count,
            "zero_rate": round(zero_count / total, 6) if total else "",
            "unique_count": unique_count,
            "example_values": json.dumps(examples, ensure_ascii=False)[:1000],
            "min": safe_number(finite_num.min()) if is_num and len(finite_num) else "",
            "max": safe_number(finite_num.max()) if is_num and len(finite_num) else "",
            "mean": safe_number(finite_num.mean()) if is_num and len(finite_num) else "",
            "p05": safe_number(finite_num.quantile(0.05)) if is_num and len(finite_num) else "",
            "p50": safe_number(finite_num.quantile(0.5)) if is_num and len(finite_num) else "",
            "p95": safe_number(finite_num.quantile(0.95)) if is_num and len(finite_num) else "",
            "semantic_type": sem,
            "dashboard_label_candidate": label_for_column(str(col)),
            "unit_candidate": unit_for_column(str(col)),
            "role_visibility_candidate": role_visibility_for_column(str(col), sem),
            "show_by_default_candidate": show_by_default(str(col), sem),
            "missing_policy_candidate": missing_policy_for_column(str(col), sem),
            "zero_policy_candidate": zero_policy_for_column(str(col)),
            "quality_notes": quality_notes(str(col), total, null_count, zero_count, sem),
        }
        out.append(row)
    return out


def safe_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)[:160]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    text = str(value)
    return text[:160] if len(text) > 160 else value


def safe_number(value: Any) -> Any:
    try:
        if pd.isna(value):
            return ""
        return round(float(value), 6)
    except Exception:
        return ""


def show_by_default(col: str, sem: str) -> bool:
    c = col.lower()
    if sem in {"raw_debug", "provenance", "id"}:
        return c in {"station_id", "scenario_id"}  # shortened only
    if c in {"geometry", "connectors_json", "session_ids_json"}:
        return False
    return sem in {"display_name", "geography", "electrical_result", "load_input", "ev_capacity", "advisory_output", "scenario_metadata"}


def quality_notes(col: str, total: int, null_count: int, zero_count: int, sem: str) -> str:
    notes = []
    if total and null_count / total > 0.5:
        notes.append("high null rate")
    if total and zero_count / total > 0.95 and col.lower() not in {"p_base_kw", "q_base_kvar"}:
        notes.append("mostly zero; verify semantic zero")
    if sem == "id":
        notes.append("shorten in UI; full value copyable")
    if col.lower() == "p_base_kw":
        notes.append("zero can be valid for public EV-only node")
    return "; ".join(notes)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_bundle_counts(bundle: Path) -> dict[str, Any]:
    counts = {"exists": bundle.exists(), "path": rel(bundle)}
    for name in ["summary.json", "manifest.json", "region_index.json", "scenario_index.json"]:
        path = bundle / name
        if not path.exists():
            counts[name] = "missing"
            continue
        try:
            obj = read_json_any(path)
            if isinstance(obj, list):
                counts[name] = len(obj)
                if name == "scenario_index.json":
                    classes = Counter(str(r.get("primary_class") or r.get("overall_tier") or "unknown") for r in obj if isinstance(r, dict))
                    counts["scenario_classes"] = dict(classes)
                if name == "region_index.json":
                    counts["region_count"] = len(obj)
            elif isinstance(obj, dict):
                counts[name] = obj
        except Exception as exc:
            counts[name] = f"error: {exc}"
    return counts


def find_ev_docs() -> list[dict[str, Any]]:
    rows = []
    search_roots = [ROOT / "docs", EV_SIDE_DOC_ROOT, ROOT / "outputs"]
    for name in EV_RL_DOC_NAMES:
        found = []
        for root in search_roots:
            if not root.exists():
                continue
            for path in root.rglob(name):
                found.append(path)
                break
        rows.append({
            "name": name,
            "status": "available" if found else "missing",
            "paths": "; ".join(rel(p) for p in found[:3]),
        })
    return rows


def doc_synthesis_md(facts: dict[str, Any], ev_docs: list[dict[str, Any]]) -> str:
    rows = []
    for name in DOCS_TO_SYNTHESIZE:
        path = DOC_ROOT / name
        text = read_text(path)
        status = "available" if path.exists() else "missing"
        proved = []
        did_not = []
        if "session ledger" in text.lower() or "session-level" in text.lower():
            proved.append("station-session truth boundary is discussed")
        if "opf" in text.lower():
            proved.append("OPF availability/validation caveats are discussed")
        if "build" in text.lower():
            proved.append("build/runtime state is documented")
        if "screenshot" in text.lower():
            proved.append("visual evidence exists or is referenced")
        if "fixture" in text.lower() or "advisory" in text.lower():
            proved.append("advisory fixture/live distinction is addressed")
        if status == "available":
            did_not.append("does not provide a complete column-level contract or role-field matrix")
            did_not.append("does not prove full observed station-session join")
        rows.append((name, status, "; ".join(proved) or "project context only", "; ".join(did_not) or "n/a"))

    table = "\n".join(f"| `{a}` | {b} | {c} | {d} |" for a, b, c, d in rows)
    ev_table = "\n".join(f"| `{r['name']}` | {r['status']} | `{r['paths']}` |" for r in ev_docs)
    return f"""
# Final Twin Existing Data Docs Synthesis

Generated: {NOW}

## Bottom Line

Previous reports prove that `/final-twin` has a usable role shell and a V3 physical dashboard bundle, but they do not prove a complete dashboard data contract. The repeated contradiction is that UI panels can look product-ready while the underlying source is sometimes static topology, fixture advisory output, sparse `session_ids_json`, or a station/PCC replay fallback rather than solved PF or observed station-session truth.

## Prior Report Synthesis

| Report | Status | What it already proved | What it did not prove |
|---|---|---|---|
{table}

## EV-side/RL Context Docs

| Document | Status | Paths |
|---|---|---|
{ev_table}

## Available Sources

- V3 physical dashboard bundle exists at `dashboard/public/data/final-twin-v3` and is the correct default static bundle for `/final-twin`.
- V3 physical `dashboard/dist/data/final-twin-v3` exists and mirrors the production build output.
- V3 empirical-balanced bundle exists at `dashboard/public/data/final-twin-v3-empirical-balanced`; it is valuable for training/diversity, not automatically solved dashboard truth.
- Support API code exists in `scripts/serve_pf_surrogate_dashboard.py` and owns PF replay/object/detail endpoints.
- Advisory runtime exists under `implementation_root/advisory_service` and owns proposal evaluation, policy gates, fixtures, model manifests, and audit behavior.
- EV-side RL docs are available under `EV-side/.../docs` and support the explanation that EV-side chooses stations while DigitalTwin supplies grid risk.

## Partial Sources

- Station/PCC traces are partial because they depend on selected area/scenario PF support payloads and may fall back to area EV replay.
- `session_ids_json` is sparse scenario evidence and not a normalized station session ledger.
- OPF artifacts exist in several folders, but previous reports require validated overlays before dashboard use.
- Advisory examples can run as fixtures or mock model responses; they are not measured operational approvals.

## Missing Sources

- A complete normalized station-session timeline keyed by station, connector, scenario, and 48-step `time_index` is not present.
- A live EV-side RL recommendation API is not connected to `/final-twin`.
- A station-specific persisted advisory result/audit link for arbitrary clicked stations is not proven.

## Contradictions Found

- Some screenshots can show static topology while labels imply PF/PCC detail; the source mode must be explicit on each chart.
- The EV station Sessions tab may show PCC/area trace fallback, which is valid as scenario evidence but not as real charging-session replay.
- Empirical-balanced bundle names can be mistaken for solved PF dashboard payloads; the audit keeps it separate from V3 physical dashboard truth.
- Long synthetic IDs are needed for joins, but should stay shortened in normal role views and copyable only when needed.
"""


def version_lineage_rows() -> list[dict[str, Any]]:
    return [
        {
            "version": "v1",
            "paths": "historical project folders if present",
            "exists_status": "unknown/legacy",
            "dashboard_use": "ignore",
            "training_use": "none",
            "solved_pf_backed": "no",
            "static_topology_only": "unknown",
            "allowed_for_demo": "no",
            "allowed_for_final_evidence": "no",
            "notes": "Trial/failure lineage only.",
        },
        {
            "version": "v2",
            "paths": "paths containing pf_surrogate_v2 or surrogate_v2",
            "exists_status": "present in lineage/path names",
            "dashboard_use": "do not use as final truth",
            "training_use": "dropped as final training source",
            "solved_pf_backed": "partial historical",
            "static_topology_only": "varies",
            "allowed_for_demo": "no",
            "allowed_for_final_evidence": "no",
            "notes": "Started around scale 42 and is not detailed enough for final surrogate/dashboard claims.",
        },
        {
            "version": "v3_physical_dashboard",
            "paths": "dashboard/public/data/final-twin-v3; dashboard/dist/data/final-twin-v3; archive/dashboard_data/final-twin-v3_20260523T000047Z",
            "exists_status": "available",
            "dashboard_use": "default static bundle plus support API PF payloads",
            "training_use": "older solved PF evidence where available",
            "solved_pf_backed": "yes at scenario index level; detail payloads depend on support API/local files",
            "static_topology_only": "some regions/panels can fall back to static topology",
            "allowed_for_demo": "yes",
            "allowed_for_final_evidence": "yes with source/status chips",
            "notes": "Best default for /final-twin because it has the dashboard-ready shape.",
        },
        {
            "version": "v3_empirical_balanced",
            "paths": "dashboard/public/data/final-twin-v3-empirical-balanced; data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3",
            "exists_status": "available",
            "dashboard_use": "secondary/training context, not default solved truth",
            "training_use": "preferred for scenario class balance/diversity",
            "solved_pf_backed": "not guaranteed locally for every dashboard payload",
            "static_topology_only": "can be static/worker input locally",
            "allowed_for_demo": "only when labeled as empirical-balanced/demo/training context",
            "allowed_for_final_evidence": "yes for training distribution evidence, not station PF replay unless solved payload exists",
            "notes": "Do not collapse into V3 physical dashboard readiness.",
        },
        {
            "version": "evside",
            "paths": "EV-side/...; outputs/evside_feeder_rl; outputs/evside_portable_context_exports",
            "exists_status": "available/partial",
            "dashboard_use": "context panel only until live API is connected",
            "training_use": "EV recommendation/RL evidence",
            "solved_pf_backed": "no; DigitalTwin supplies grid truth",
            "static_topology_only": "not applicable",
            "allowed_for_demo": "yes as offline/portable context",
            "allowed_for_final_evidence": "yes for RL role boundary, not grid voltage predictions",
            "notes": "RL chooses station/action; it does not solve power flow.",
        },
        {
            "version": "advisory_runtime",
            "paths": "implementation_root/advisory_service; outputs/advisory",
            "exists_status": "available",
            "dashboard_use": "advisory evaluate/counter-offer/status source",
            "training_use": "runtime contract/policy evidence",
            "solved_pf_backed": "uses model/snapshot/gates; not a substitute for support PF payloads",
            "static_topology_only": "not applicable",
            "allowed_for_demo": "yes with fixture/mock labels",
            "allowed_for_final_evidence": "yes when source is live/audited; fixtures must be labeled",
            "notes": "Separate from /final-twin support API.",
        },
    ]


def version_lineage_md(rows: list[dict[str, Any]]) -> str:
    body = "\n".join(
        f"| {r['version']} | `{r['paths']}` | {r['dashboard_use']} | {r['training_use']} | {r['solved_pf_backed']} | {r['allowed_for_final_evidence']} |"
        for r in rows
    )
    return f"""
# Final Twin Data Version Lineage

Generated: {NOW}

## Bottom Line

`/final-twin` should default to the V3 physical dashboard bundle and support API PF payloads. V3 empirical-balanced is important for training diversity, but it must not be treated as identical to solved V3 physical dashboard truth unless the specific solved PF payload exists.

| Version | Paths | Dashboard use | Training use | Solved PF-backed | Final evidence |
|---|---|---|---|---|---|
{body}

## Rules

- Ignore V1 for dashboard truth.
- Treat V2 as historical lineage only unless a report explicitly cites it as historical comparison.
- Use V3 physical dashboard bundle for normal operator demos.
- Use empirical-balanced for training/scenario diversity panels only when labeled.
- Do not use canary OPF folders as final evidence until validated overlays are discovered and mapped.
- Do not use EV-side RL outputs as voltage/PF truth; use them only for station recommendation context.
"""


def binding_matrix_rows() -> list[dict[str, Any]]:
    rows = []

    def add(role: str, workspace: str, panel: str, label: str, raw: str, source: str, endpoint: str, gen: str, status: str, fallback: str, rec: str, unit: str = "", notes: str = ""):
        rows.append({
            "route": "/final-twin",
            "role": role,
            "workspace": workspace,
            "panel_name": panel,
            "UI field label": label,
            "raw field name": raw,
            "source table/file": source,
            "source endpoint": endpoint,
            "source generation version": gen,
            "required_or_optional": "required" if status in {"good", "wrong_source"} else "optional",
            "current_status": status,
            "current_fallback": fallback,
            "recommended_source": rec,
            "recommended_label": label,
            "recommended_unit": unit,
            "recommended_formatter": formatter_for(raw),
            "recommended_missing_behavior": missing_policy_for_column(raw, semantic_type_for_column(raw)),
            "recommended_zero_behavior": zero_policy_for_column(raw),
            "should_show_to_grid_operator": role in {"Grid Operator", "Admin"} or "grid" in notes,
            "should_show_to_ev_operator": role in {"EV Operator", "Admin"} or "ev" in notes,
            "should_show_to_admin": True,
            "should_show_to_researcher_future": "research" in notes or status in {"ambiguous", "partial"},
            "notes": notes,
        })

    for role in ["Grid Operator", "Admin"]:
        add(role, "Overview", "Scenario summary", "Scenario class", "primary_class", "scenario_index.json", "", "v3_physical", "good", "", "dashboard/public/data/final-twin-v3/scenario_index.json")
        add(role, "Overview", "Voltage KPIs", "Minimum voltage", "v_min_pu", "scenario_index.json or support PF labels", "/api/pf-surrogate/areas/{region}/scenario-loads/{scenario}", "v3_physical/support_api", "partial", "show unavailable when payload absent", "support API solved PF labels", "p.u.")
        add(role, "Overview", "Loading KPIs", "Maximum loading", "max_loading_percent", "scenario_index.json or support PF labels", "/api/pf-surrogate/areas/{region}/scenario-loads/{scenario}", "v3_physical/support_api", "partial", "show static topology mode", "support API solved PF labels", "%")
        add(role, "Charts", "Scenario global injected load", "p_kw", "injection_timeseries", "/api/pf-surrogate/areas/{region}/scenario-loads/{scenario}", "support_api/v3_physical", "partial", "empty-state if injection rows missing", "support API injection_timeseries", "kW")
        add(role, "Charts", "Line loading timeline", "loading_percent", "pf_edge rows", "/api/pf-surrogate/areas/{region}/scenario-loads/{scenario}/pf_edges", "support_api/v3_physical", "partial", "hide chart if no finite values", "support API PF edge rows", "%")
        add(role, "Charts", "Transformer loading timeline", "max_trafo_loading_percent", "scenario PF labels", "/api/pf-surrogate/areas/{region}/scenario-loads/{scenario}", "support_api/v3_physical", "partial", "use scenario summary if detailed rows missing", "support API PF labels", "%")

    for role in ["EV Operator", "Admin"]:
        add(role, "Station", "Station summary", "Station ID", "station_id", "assets.json + canonical station metadata", "", "v3_physical/canonical", "good", "shortened station ID", "asset row joined to canonical metadata", "", "ev")
        add(role, "Station", "Connector capacity", "EV capacity", "p_ev_capacity_kw", "assets.json", "", "v3_physical", "good", "", "placed station asset row", "kW", "ev")
        add(role, "Station", "Premises base load", "Base load", "p_base_kw", "assets.json/nodes.json", "", "v3_physical", "good", "EV-only zero explanation", "asset/node row", "kW", "ev")
        add(role, "Sessions", "Session source", "session_ids_json", "injection_timeseries/session rows", "/api/pf-surrogate/areas/{region}/stations/{station}/trace", "support_api/v3_physical", "partial", "scenario IDs only; no per-car rows", "station_session_timeline.parquet when generated", "", "ev research")
        add(role, "Sessions", "48-step station/PCC trace", "p_ev_kw", "station trace endpoint", "/api/pf-surrogate/areas/{region}/stations/{station}/trace", "support_api/v3_physical", "partial", "PCC/area fallback with chip", "station ledger first, station/PCC trace second", "kW", "ev")
        add(role, "Network Placement", "PCC bus", "asset_pcc_synthetic_bus_id", "assets.json", "", "v3_physical", "partial", "shorten and provide copy action", "asset row with compact display ID", "", "ev")
        add(role, "Network Placement", "Electrical node", "electrical_node_id", "assets.json/nodes.json", "", "v3_physical", "partial", "hide n/a unless Admin", "asset row joined to node row", "", "ev")
        add(role, "Advisory", "Verdict", "verdict", "advisory API/fixtures", "/v1/proposals/evaluate", "advisory", "fixture_only", "label fixture/mock/unavailable", "live advisory response with audit id", "", "ev")
        add(role, "Advisory", "Allowed kW", "allowed_kw", "advisory API/fixtures", "/v1/proposals/evaluate", "advisory", "fixture_only", "label source", "live advisory response", "kW", "ev")
        add(role, "RL Context", "Recommendation status", "rl_context_status", "EV-side docs/outputs", "", "evside", "partial", "offline/portable pending live integration", "future EV-side API", "", "ev research")

    add("Admin", "Command Center", "Service health", "Support API health", "support_api_health", "support API", "/api/check-status?id=health", "support_api", "good", "", "support API health endpoint")
    add("Admin", "Command Center", "Service health", "Advisory API health", "advisory_api_health", "advisory API", "/health", "advisory", "good", "", "advisory /health")
    add("Admin", "Command Center", "Overlay status", "OPF overlay status", "opf_controls_enabled", "support API", "/api/pf-surrogate/opf/status", "support_api/opf", "partial", "disabled until overlays validated", "validated OPF overlay registry")
    add("Admin", "Raw", "Raw records", "Raw records", "raw_records", "support API object detail", "/api/pf-surrogate/areas/{region}/objects/{type}/{id}", "support_api", "good", "admin-only", "server role-filtered raw records")
    add("Admin", "API Tester", "Predefined advisory request", "SAFE fixture", "demo_fixture", "advisoryResponseFixtures.js", "/v1/proposals/evaluate", "advisory", "fixture_only", "fixture chip", "fixture or live request clearly labeled")
    return rows
