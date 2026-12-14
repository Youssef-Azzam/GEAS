from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

PROJECT_IGNORES = {".git", "__pycache__", ".ipynb_checkpoints", "node_modules", "dist", "build", "tmp", "temp"}
TEXT_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".css",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".yml",
    ".yaml",
    ".csv",
    ".tsv",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".env",
    ".sh",
    ".ps1",
    ".bat",
    ".sql",
    ".dbml",
    ".html",
    ".htm",
    ".xml",
    ".ipynb",
    ".log",
    ".rst",
    ".adoc",
}
BINARY_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".parquet",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".pkl",
    ".joblib",
    ".h5",
}
CATEGORY_BY_EXT = {
    ".md": "markdown_doc",
    ".tex": "latex_doc",
    ".py": "python_code",
    ".js": "javascript_code",
    ".mjs": "javascript_code",
    ".cjs": "javascript_code",
    ".ts": "typescript_code",
    ".tsx": "react_component",
    ".jsx": "react_component",
    ".css": "css_style",
    ".json": "json",
    ".jsonl": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".csv": "csv",
    ".parquet": "parquet",
    ".ipynb": "notebook",
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".sh": "shell_script",
    ".ps1": "shell_script",
    ".bat": "shell_script",
    ".log": "log",
    ".pt": "checkpoint",
    ".pth": "checkpoint",
    ".ckpt": "checkpoint",
    ".onnx": "model_artifact",
    ".pkl": "model_artifact",
    ".joblib": "model_artifact",
    ".h5": "model_artifact",
}
COMPONENT_RULES = {
    "Dashboard": ["dashboard", "ui", "frontend"],
    "Support API": ["api", "service", "server", "fastapi", "flask", "route"],
    "Advisory API": ["advisory"],
    "Scenario Factory": ["scenario_factory", "scenario-factory", "scenarios"],
    "PF Labeling": ["pf_label", "pf_shift", "pf_proxy"],
    "OPF Labeling": ["opf", "opf_ac_ev", "opf_shift", "opf_proxy"],
    "Surrogate Models": ["surrogate", "model", "training", "inference"],
    "Temporal GNN": ["gnn", "graph", "temporal"],
    "Data Lake": ["canonical", "raw", "lake", "inventory"],
    "Docker Runtime": ["docker", "compose", "container"],
    "Documentation": ["docs", "readme", "guide", "report"],
    "EV-side RL": ["rl", "reinforcement", "ev-side"],
    "Tests": ["test", "pytest", "unittest"],
    "Reports": ["report", "audit", "summary", "validation"],
}
TOPIC_RULES = {
    "AC power flow": ["power flow", "pandapower", "opf", "ac"],
    "OPF": ["opf", "optimal power flow"],
    "surrogate modeling": ["surrogate", "approximation", "regression"],
    "temporal GNN": ["gnn", "graph neural", "temporal"],
    "dashboard": ["dashboard", "ui", "frontend"],
    "advisory API": ["advisory", "api"],
    "station sessions": ["session", "station"],
    "data contract": ["schema", "contract", "registry", "manifest"],
    "Docker": ["docker", "compose", "container"],
    "QA": ["test", "validation", "qa"],
    "Obsidian graph": ["obsidian", "graph", "backlink"],
    "model evaluation": ["evaluation", "metrics", "score"],
}
IMPORT_RE = [
    re.compile(r"^\s*import\s+([\w\.]+)", re.M),
    re.compile(r"^\s*from\s+([\w\.]+)\s+import\s+", re.M),
    re.compile(r"^\s*require\(['\"]([^'\"]+)['\"]\)", re.M),
]
FUNC_RE = [
    re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M),
    re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:\(]", re.M),
    re.compile(r"^\s*(?:function|const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M),
]
LINK_RE = [
    re.compile(r"\[\[([^\]]+)\]\]"),
    re.compile(r"\(([^)]+\.(?:md|py|js|ts|tsx|jsx|json|csv|parquet|ipynb|pdf))\)"),
]
ENTITY_RE = [
    re.compile(r"\b[A-Z][A-Za-z0-9_\-]{2,}\b"),
    re.compile(r"\b[a-z][a-z0-9_]+(?:\.[a-z0-9_]+)+\b"),
]
SMALL_TEXT_LIMIT = 20
LARGE_TEXT_LIMIT = 250_000
HUGE_BINARY_LIMIT = 5 * 1024 * 1024
PROCESSING_TIMEOUT_MINUTES = 180


@dataclass
class FileRecord:
    file_id: str
    absolute_path: str
    relative_path: str
    filename: str
    extension: str
    directory: str
    size_bytes: int
    modified_time: str
    created_time: str
    sha256: str
    is_empty: bool
    is_binary_guess: bool
    is_text_guess: bool
    mime_type: str
    line_count: int
    estimated_token_count: int
    file_category: str
    component_guess: str
    should_process: bool
    skip_reason: str
    processing_priority: int
    processing_status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an Obsidian-readable project graph vault.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=Path("docs") / "obsidian" / "project_graph_vault")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--process-batch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild-graph", action="store_true")
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--include-pattern", action="append", default=[])
    parser.add_argument("--exclude-pattern", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    data_root = (project_root / "data" / "project_graph").resolve()
    ensure_scaffold(output_root, data_root)

    inventory_path = data_root / "file_inventory.csv"
    backlog_path = data_root / "file_processing_backlog.csv"
    summaries_path = data_root / "file_summaries.csv"
    nodes_path = data_root / "graph_nodes.csv"
    edges_path = data_root / "graph_edges.csv"
    entities_path = data_root / "entities.csv"
    topics_path = data_root / "topics.csv"
    components_path = data_root / "components.csv"
    run_log_path = data_root / "run_log.csv"
    error_log_path = data_root / "error_log.csv"
    checkpoint_path = data_root / "checkpoint.json"
    progress_path = data_root / "progress_summary.json"

    checkpoint = load_json(checkpoint_path, {
        "last_scan_time": None,
        "last_run_time": None,
        "last_batch_id": None,
        "resume_cursor": 0,
        "files_processed_total": 0,
    })

    inventory = inventory_project(project_root, output_root, args.include_pattern, args.exclude_pattern, args.max_files)
    write_csv(inventory, inventory_path, list(inventory.columns))
    backlog = build_backlog(inventory, backlog_path, checkpoint_path, args.resume)

    if args.inventory_only:
        write_status_notes(output_root, project_root, inventory, backlog, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), checkpoint, progress_path)
        return 0

    if args.rebuild_graph:
        nodes, edges, entities, topics, components = rebuild_graph_from_existing(summaries_path, inventory)
        write_csv(nodes, nodes_path, list(nodes.columns))
        write_csv(edges, edges_path, list(edges.columns))
        write_csv(entities, entities_path, list(entities.columns))
        write_csv(topics, topics_path, list(topics.columns))
        write_csv(components, components_path, list(components.columns))
        write_status_notes(output_root, project_root, inventory, backlog, pd.read_csv(summaries_path) if summaries_path.exists() and summaries_path.stat().st_size else pd.DataFrame(), nodes, edges, entities, topics, components, pd.DataFrame(), checkpoint, progress_path)
        return 0

    if args.process_batch:
        result = process_batch(project_root, output_root, inventory, backlog, summaries_path, nodes_path, edges_path, entities_path, topics_path, components_path, run_log_path, error_log_path, checkpoint, args.batch_size, args.resume, args.dry_run)
        checkpoint.update(result["checkpoint_updates"])
        checkpoint["last_run_time"] = datetime.now(timezone.utc).isoformat()
        checkpoint_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        write_status_notes(output_root, project_root, inventory, result["backlog"], result["summaries"], result["nodes"], result["edges"], result["entities"], result["topics"], result["components"], result["run_log"], checkpoint, progress_path)
        write_report(output_root, inventory, result["backlog"], result["summaries"], result["nodes"], result["edges"], result["entities"], result["topics"], result["components"], result["run_log"], checkpoint)
        return 0

    write_status_notes(output_root, project_root, inventory, backlog, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), checkpoint, progress_path)
    return 0


def ensure_scaffold(output_root: Path, data_root: Path) -> None:
    for path in [output_root, output_root / "files", output_root / "entities", output_root / "topics", output_root / "components", output_root / "mocs", data_root]:
        path.mkdir(parents=True, exist_ok=True)
    for rel in [
        "00_MOC_Project_Index.md",
        "01_File_Index.md",
        "02_Entity_Index.md",
        "03_Topic_Index.md",
        "04_Component_Index.md",
        "05_Backlog_Status.md",
        "06_Unprocessed_Files.md",
        "07_Large_Or_Binary_Files.md",
        "08_Broken_Or_Unreadable_Files.md",
        "09_Generated_Graph_Explanation.md",
        "mocs/MOC_Dashboard.md",
        "mocs/MOC_Data_Lake.md",
        "mocs/MOC_Models.md",
        "mocs/MOC_API_Runtime.md",
        "mocs/MOC_Docker.md",
        "mocs/MOC_Documentation.md",
        "mocs/MOC_Unprocessed.md",
    ]:
        path = output_root / rel
        if not path.exists():
            path.write_text(f"# {path.stem.replace('_', ' ')}\n", encoding="utf-8")
    for rel in [
        "file_inventory.csv",
        "file_processing_backlog.csv",
        "file_summaries.csv",
        "graph_nodes.csv",
        "graph_edges.csv",
        "entities.csv",
        "topics.csv",
        "components.csv",
        "run_log.csv",
        "error_log.csv",
        "checkpoint.json",
        "progress_summary.json",
    ]:
        path = data_root / rel
        if not path.exists():
            if path.suffix == ".json":
                path.write_text(json.dumps({}, indent=2), encoding="utf-8")
            else:
                path.write_text("", encoding="utf-8")


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def safe_iso(ts: float | None) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()


def stable_file_id(relative_path: str) -> str:
    return hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:16]


def hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
    except Exception:
        return ""
    return hasher.hexdigest()


def guess_binary(path: Path, extension: str) -> bool:
    if extension in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as handle:
            sample = handle.read(4096)
        if not sample:
            return False
        if b"\x00" in sample:
            return True
        printable = sum(1 for byte in sample if 9 <= byte <= 13 or 32 <= byte <= 126)
        return printable / max(len(sample), 1) < 0.75
    except Exception:
        return True


def count_lines(path: Path) -> int:
    try:
        total = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                total += chunk.count(b"\n")
        return total + 1 if path.stat().st_size else 0
    except Exception:
        return 0


def classify_file(path: Path, extension: str) -> str:
    name = path.name.lower()
    if name == "dockerfile":
        return "docker_file"
    if extension in CATEGORY_BY_EXT:
        return CATEGORY_BY_EXT[extension]
    if not extension and path.stat().st_size < SMALL_TEXT_LIMIT:
        return "unknown_text"
    if extension in {".txt", ".rst", ".adoc"}:
        return "unknown_text"
    return "binary_or_unsupported"


def guess_component(relative_path: str) -> str:
    text = relative_path.lower()
    for component, keywords in COMPONENT_RULES.items():
        if any(keyword in text for keyword in keywords):
            return component
    if text.startswith("docs/"):
        return "Documentation"
    if text.startswith("data/"):
        return "Data Lake"
    return "Unknown"


def decide_processing(size_bytes: int, is_empty: bool, is_binary_guess: bool, category: str) -> tuple[bool, str, int, str]:
    if is_empty:
        return False, "empty", 99, "skipped"
    if is_binary_guess and category not in {"pdf", "image", "checkpoint", "model_artifact", "parquet"}:
        return False, "binary_or_unsupported", 95, "skipped"
    if size_bytes > HUGE_BINARY_LIMIT and category in {"pdf", "image", "checkpoint", "model_artifact", "parquet"}:
        return False, "needs_large_file_strategy", 80, "needs_large_file_strategy"
    if size_bytes < SMALL_TEXT_LIMIT:
        return True, "tiny_text", 10, "pending"
    if size_bytes > LARGE_TEXT_LIMIT:
        return True, "large_text_sampled", 60, "pending"
    if category in {"markdown_doc", "python_code", "javascript_code", "typescript_code", "react_component", "css_style", "json", "yaml", "csv", "shell_script", "docker_file", "unknown_text", "log", "notebook", "latex_doc"}:
        return True, "", 20, "pending"
    return False, f"skip_{category}", 90, "skipped"


def inventory_project(project_root: Path, output_root: Path, include_patterns: list[str], exclude_patterns: list[str], max_files: int | None) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    include_regexes = [re.compile(p, re.I) for p in include_patterns] if include_patterns else []
    exclude_regexes = [re.compile(p, re.I) for p in exclude_patterns] if exclude_patterns else []
    seen = 0
    for file_path in iter_files(project_root, output_root):
        rel = str(file_path.relative_to(project_root)).replace("\\", "/")
        if include_regexes and not any(pattern.search(rel) for pattern in include_regexes):
            continue
        if any(pattern.search(rel) for pattern in exclude_regexes):
            continue
        seen += 1
        if max_files is not None and seen > max_files:
            break
        records.append(scan_file(project_root, file_path))
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame = frame.sort_values(["processing_priority", "relative_path"], ascending=[True, True]).reset_index(drop=True)
    return frame


def iter_files(project_root: Path, output_root: Path) -> Iterable[Path]:
    for root, dirs, files in os.walk(project_root):
        root_path = Path(root)
        dirs[:] = [d for d in dirs if d.lower() not in PROJECT_IGNORES]
        for filename in files:
            file_path = root_path / filename
            if output_root in file_path.parents:
                continue
            yield file_path


def scan_file(project_root: Path, path: Path) -> dict[str, Any]:
    stat = path.stat()
    rel = str(path.relative_to(project_root)).replace("\\", "/")
    ext = path.suffix.lower()
    is_empty = stat.st_size == 0
    is_binary_guess = guess_binary(path, ext)
    is_text_guess = not is_binary_guess
    category = classify_file(path, ext)
    component = guess_component(rel)
    should_process, skip_reason, priority, status = decide_processing(stat.st_size, is_empty, is_binary_guess, category)
    record = FileRecord(
        file_id=stable_file_id(rel),
        absolute_path=str(path.resolve()),
        relative_path=rel,
        filename=path.name,
        extension=ext,
        directory=str(path.parent.relative_to(project_root)).replace("\\", "/"),
        size_bytes=int(stat.st_size),
        modified_time=safe_iso(getattr(stat, "st_mtime", None)),
        created_time=safe_iso(getattr(stat, "st_ctime", None)),
        sha256=hash_file(path),
        is_empty=is_empty,
        is_binary_guess=is_binary_guess,
        is_text_guess=is_text_guess,
        mime_type=mimetypes.guess_type(path.name)[0] or "",
        line_count=count_lines(path) if is_text_guess and not is_empty else 0,
        estimated_token_count=estimate_tokens(stat.st_size),
        file_category=category,
        component_guess=component,
        should_process=should_process,
        skip_reason=skip_reason,
        processing_priority=priority,
        processing_status=status,
    )
    return asdict(record)


def estimate_tokens(size_bytes: int) -> int:
    return 0 if size_bytes <= 0 else max(int(size_bytes / 4), 1)


def write_csv(frame: pd.DataFrame, path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame is None or frame.empty:
        pd.DataFrame(columns=columns).to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    else:
        frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def build_backlog(inventory: pd.DataFrame, backlog_path: Path, checkpoint_path: Path, resume: bool) -> pd.DataFrame:
    backlog = inventory[["file_id", "relative_path", "sha256", "size_bytes", "file_category", "processing_priority", "processing_status", "should_process", "skip_reason"]].copy()
    backlog = backlog.rename(columns={"file_category": "category", "processing_priority": "priority", "processing_status": "status"})
    backlog["attempt_count"] = 0
    backlog["last_attempt_time"] = ""
    backlog["processed_time"] = ""
    backlog["output_note_path"] = ""
    backlog["summary_status"] = ""
    backlog["entity_status"] = ""
    backlog["link_status"] = ""
    backlog["error_message"] = ""
    backlog["resume_batch_id"] = ""

    if backlog_path.exists() and backlog_path.stat().st_size > 0:
        existing = pd.read_csv(backlog_path)
        if not existing.empty:
            merge_keys = ["file_id", "relative_path", "sha256", "size_bytes", "category", "priority"]
            merged = existing.merge(backlog, on=merge_keys, how="outer", suffixes=("_old", ""))
            for column in backlog.columns:
                if column not in merged.columns:
                    merged[column] = ""
            backlog = merged[backlog.columns]

    if resume and checkpoint_path.exists() and backlog_path.exists():
        checkpoint = load_json(checkpoint_path, {})
        stale_cutoff = datetime.now(timezone.utc) - timedelta(minutes=PROCESSING_TIMEOUT_MINUTES)
        if "last_attempt_time" in backlog.columns:
            attempt_times = pd.to_datetime(backlog["last_attempt_time"], errors="coerce", utc=True)
            stale_mask = (backlog["status"] == "processing") & attempt_times.lt(stale_cutoff)
            backlog.loc[stale_mask, "status"] = "pending"
            backlog.loc[stale_mask, "error_message"] = "stale_processing_recovered"
        resume_cursor = int(checkpoint.get("resume_cursor") or 0)
        if resume_cursor and len(backlog) > resume_cursor:
            backlog.loc[backlog.index < resume_cursor, "status"] = backlog.loc[backlog.index < resume_cursor, "status"].replace({"processing": "processed"})

    backlog = backlog.sort_values(["priority", "relative_path"], ascending=[True, True]).reset_index(drop=True)
    write_csv(backlog, backlog_path, list(backlog.columns))
    return backlog


def process_batch(project_root: Path, output_root: Path, inventory: pd.DataFrame, backlog: pd.DataFrame, summaries_path: Path, nodes_path: Path, edges_path: Path, entities_path: Path, topics_path: Path, components_path: Path, run_log_path: Path, error_log_path: Path, checkpoint: dict[str, Any], batch_size: int, resume: bool, dry_run: bool) -> dict[str, Any]:
    work = backlog.copy()
    if resume:
        work = work[work["status"].isin(["pending", "failed", "needs_manual_review", "needs_large_file_strategy", "changed_since_processed"])]
    else:
        work = work[work["should_process"].astype(bool)]
    if work.empty:
        return {
            "checkpoint_updates": {"resume_cursor": int(checkpoint.get("resume_cursor") or 0)},
            "backlog": backlog,
            "summaries": pd.DataFrame(),
            "nodes": pd.DataFrame(),
            "edges": pd.DataFrame(),
            "entities": pd.DataFrame(),
            "topics": pd.DataFrame(),
            "components": pd.DataFrame(),
            "run_log": pd.DataFrame(),
            "error_log": pd.DataFrame(),
        }

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    selected = work.head(batch_size)
    summary_rows: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    entity_rows: list[dict[str, Any]] = []
    topic_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    for idx, backlog_row in selected.iterrows():
        backlog.loc[idx, "status"] = "processing"
        backlog.loc[idx, "attempt_count"] = int(backlog.loc[idx, "attempt_count"] or 0) + 1
        backlog.loc[idx, "last_attempt_time"] = datetime.now(timezone.utc).isoformat()
        try:
            inv_row = inventory[inventory["file_id"] == backlog_row["file_id"]].iloc[0]
            summary = summarize_file(project_root, output_root, inv_row, batch_id, dry_run=dry_run)
            summary_rows.append(summary["summary_row"])
            node_rows.append(summary["node_row"])
            edge_rows.extend(summary["edge_rows"])
            entity_rows.extend(summary["entity_rows"])
            topic_rows.extend(summary["topic_rows"])
            component_rows.extend(summary["component_rows"])
            backlog.loc[idx, ["status", "processed_time", "output_note_path", "summary_status", "entity_status", "link_status", "resume_batch_id"]] = ["processed", datetime.now(timezone.utc).isoformat(), summary["note_path"], "done", "done", "done", batch_id]
            run_rows.append({"batch_id": batch_id, "file_id": inv_row["file_id"], "relative_path": inv_row["relative_path"], "status": "processed", "note_path": summary["note_path"], "timestamp": datetime.now(timezone.utc).isoformat()})
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            backlog.loc[idx, "status"] = "failed"
            backlog.loc[idx, "error_message"] = message
            error_rows.append({"batch_id": batch_id, "file_id": backlog_row["file_id"], "relative_path": backlog_row["relative_path"], "error_message": message, "timestamp": datetime.now(timezone.utc).isoformat()})
            run_rows.append({"batch_id": batch_id, "file_id": backlog_row["file_id"], "relative_path": backlog_row["relative_path"], "status": "failed", "note_path": "", "timestamp": datetime.now(timezone.utc).isoformat()})

    summaries = pd.DataFrame(summary_rows)
    nodes = pd.DataFrame(node_rows)
    edges = pd.DataFrame(edge_rows)
    entities = pd.DataFrame(entity_rows)
    topics = pd.DataFrame(topic_rows)
    components = pd.DataFrame(component_rows)
    run_log = pd.DataFrame(run_rows)
    error_log = pd.DataFrame(error_rows)

    if not dry_run:
        append_csv(summaries, summaries_path)
        append_csv(nodes, nodes_path)
        append_csv(edges, edges_path)
        append_csv(entities, entities_path)
        append_csv(topics, topics_path)
        append_csv(components, components_path)
        append_csv(run_log, run_log_path)
        append_csv(error_log, error_log_path)

    return {
        "checkpoint_updates": {
            "last_batch_id": batch_id,
            "resume_cursor": int(selected.index.max()) + 1 if not selected.empty else int(checkpoint.get("resume_cursor") or 0),
            "files_processed_total": int(checkpoint.get("files_processed_total") or 0) + int((backlog.loc[selected.index, "status"] == "processed").sum()),
        },
        "backlog": backlog,
        "summaries": summaries,
        "nodes": nodes,
        "edges": edges,
        "entities": entities,
        "topics": topics,
        "components": components,
        "run_log": run_log,
        "error_log": error_log,
    }


def summarize_file(project_root: Path, output_root: Path, row: pd.Series, batch_id: str, dry_run: bool) -> dict[str, Any]:
    path = Path(row["absolute_path"])
    content, sample_meta = read_content_for_summary(path, int(row["size_bytes"]), row["file_category"])
    facts = extract_facts(content, row)
    note_path = create_obsidian_note(output_root, row, facts, sample_meta, dry_run=dry_run)
    node_id = f"file::{row['file_id']}"
    node_row = {
        "node_id": node_id,
        "node_type": "file",
        "label": row["filename"],
        "relative_path": row["relative_path"],
        "file_id": row["file_id"],
        "component": row["component_guess"],
        "category": row["file_category"],
        "note_path": note_path,
        "created_by": "build_obsidian_project_graph.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_row = {
        "file_id": row["file_id"],
        "relative_path": row["relative_path"],
        "note_path": note_path,
        "summary": facts["one_sentence"],
        "category": row["file_category"],
        "component": row["component_guess"],
        "sampled": sample_meta.get("strategy", "full"),
        "batch_id": batch_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    entity_rows, topic_rows = build_entity_topic_rows(row, facts)
    component_rows = build_component_rows(row, facts)
    edge_rows = build_edge_rows(row, facts, node_id)
    return {
        "summary_row": summary_row,
        "node_row": node_row,
        "edge_rows": edge_rows,
        "entity_rows": entity_rows,
        "topic_rows": topic_rows,
        "component_rows": component_rows,
        "note_path": note_path,
    }


def read_content_for_summary(path: Path, size_bytes: int, category: str) -> tuple[str, dict[str, Any]]:
    sample = {"strategy": "full", "head": 0, "middle": 0, "tail": 0}
    if category in {"pdf", "image", "checkpoint", "model_artifact", "parquet"}:
        return "", {"strategy": "metadata_only", **sample}
    try:
        if size_bytes <= LARGE_TEXT_LIMIT:
            return path.read_text(encoding="utf-8", errors="replace"), sample
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if not lines:
            return text, sample
        head = lines[:80]
        middle = lines[len(lines) // 2: len(lines) // 2 + 40]
        tail = lines[-80:]
        sample = {"strategy": "head_middle_tail", "head": len(head), "middle": len(middle), "tail": len(tail)}
        return "\n".join([*head, "", "[...sampled middle omitted...]"] + middle + ["[...sampled tail omitted...]"] + tail), sample
    except Exception:
        return "", {"strategy": "unreadable", **sample}


def extract_facts(content: str, row: pd.Series) -> dict[str, Any]:
    text = content or ""
    lower = text.lower()
    headings = [line.strip("# ") for line in text.splitlines() if line.startswith("#")][:12]
    imports = unique_matches(IMPORT_RE, text)
    funcs = unique_matches(FUNC_RE, text)
    links = unique_matches(LINK_RE, text)
    urls = sorted(set(re.findall(r"https?://[^\s\)\]]+", text)))
    todos = sorted(set(re.findall(r"TODO[:\- ]+([^\n]+)", text, re.I)))
    config_keys = sorted(set(re.findall(r"^\s*([A-Z0-9_]+)\s*[:=]", text, re.M)))
    datasets = sorted(set(re.findall(r"\b(?:csv|parquet|json|yaml|yml|xlsx|ipynb|dbml|sql)\b", lower)))
    entities = infer_entities(text, row)
    topics = infer_topics(text, row)
    relationships = infer_relationships(imports, links, funcs)
    one_sentence = build_one_sentence_summary(row, headings, funcs, imports, topics)
    detailed = build_detailed_summary(row, headings, imports, funcs, links, urls, todos, config_keys, datasets, topics, entities)
    return {
        "headings": headings,
        "imports": imports,
        "functions": funcs,
        "links": links,
        "urls": urls,
        "todos": todos,
        "config_keys": config_keys,
        "datasets": datasets,
        "entities": entities,
        "topics": topics,
        "relationships": relationships,
        "one_sentence": one_sentence,
        "detailed": detailed,
    }


def unique_matches(patterns: list[re.Pattern[str]], text: str) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        found.extend(pattern.findall(text))
    return sorted({str(item).strip() for item in found if str(item).strip()})


def infer_entities(text: str, row: pd.Series) -> list[str]:
    candidates: set[str] = {Path(row["filename"]).stem}
    for pattern in ENTITY_RE:
        for match in pattern.findall(text):
            value = match if isinstance(match, str) else match[0]
            value = str(value).strip()
            if 2 < len(value) < 80:
                candidates.add(value)
    return sorted(candidates)[:25]


def infer_topics(text: str, row: pd.Series) -> list[str]:
    haystack = f"{row['relative_path']} {row['filename']} {text}".lower()
    return sorted({topic for topic, keywords in TOPIC_RULES.items() if any(keyword in haystack for keyword in keywords)})[:20]


def infer_relationships(imports: list[str], links: list[str], funcs: list[str]) -> list[dict[str, Any]]:
    rels: list[dict[str, Any]] = []
    for link in links:
        rels.append({"target": link, "edge_type": "references", "direct_or_inferred": "direct", "confidence": 0.95, "evidence": "markdown link or bracket reference"})
    for item in imports:
        rels.append({"target": item, "edge_type": "depends_on", "direct_or_inferred": "direct", "confidence": 0.9, "evidence": "import statement"})
    for func in funcs[:8]:
        rels.append({"target": func, "edge_type": "implements", "direct_or_inferred": "direct", "confidence": 0.8, "evidence": "declared symbol"})
    return rels


def build_one_sentence_summary(row: pd.Series, headings: list[str], funcs: list[str], imports: list[str], topics: list[str]) -> str:
    focus = topics[0] if topics else row["file_category"]
    subject = headings[0] if headings else row["filename"]
    details = []
    if funcs:
        details.append(f"defines {funcs[0]}")
    if imports:
        details.append(f"uses {imports[0]}")
    tail = f" and {'; '.join(details)}" if details else ""
    return f"{subject} appears to document or implement {focus}{tail}."


def build_detailed_summary(row: pd.Series, headings: list[str], imports: list[str], funcs: list[str], links: list[str], urls: list[str], todos: list[str], config_keys: list[str], datasets: list[str], topics: list[str], entities: list[str]) -> str:
    parts = [f"File category: {row['file_category']}.", f"Component guess: {row['component_guess']}."]
    if headings:
        parts.append(f"Headings: {', '.join(headings[:6])}.")
    if funcs:
        parts.append(f"Symbols: {', '.join(funcs[:8])}.")
    if imports:
        parts.append(f"Imports: {', '.join(imports[:8])}.")
    if links:
        parts.append(f"Links: {', '.join(links[:8])}.")
    if urls:
        parts.append(f"URLs: {', '.join(urls[:8])}.")
    if todos:
        parts.append(f"TODOs: {', '.join(todos[:5])}.")
    if config_keys:
        parts.append(f"Config keys: {', '.join(config_keys[:8])}.")
    if datasets:
        parts.append(f"Dataset/schema terms: {', '.join(datasets[:8])}.")
    if entities:
        parts.append(f"Candidate entities: {', '.join(entities[:8])}.")
    if topics:
        parts.append(f"Topics: {', '.join(topics[:8])}.")
    return " ".join(parts)


def safe_note_filename(relative_path: str) -> str:
    safe = relative_path.replace("/", "__").replace("\\", "__")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", safe)
    return f"{safe}.md"


def create_obsidian_note(output_root: Path, row: pd.Series, facts: dict[str, Any], sample_meta: dict[str, Any], dry_run: bool) -> str:
    note_path = output_root / "files" / safe_note_filename(row["relative_path"])
    note_path.parent.mkdir(parents=True, exist_ok=True)
    frontmatter = {
        "file_id": row["file_id"],
        "source_path": row["absolute_path"],
        "relative_path": row["relative_path"],
        "sha256": row["sha256"],
        "category": row["file_category"],
        "component": row["component_guess"],
        "size_bytes": int(row["size_bytes"]),
        "modified_time": row["modified_time"],
        "processed_time": datetime.now(timezone.utc).isoformat(),
        "status": "processed" if row["should_process"] else row["processing_status"],
        "confidence": 0.74 if row["should_process"] else 0.35,
        "tags": sorted({row["file_category"], row["component_guess"], *facts["topics"]}),
    }
    body = [
        "---",
        *yaml_lines(frontmatter),
        "---",
        "",
        "# File Summary",
        "",
        "## Source",
        "",
        f"- Original path: {row['absolute_path']}",
        f"- Category: {row['file_category']}",
        f"- Component: {row['component_guess']}",
        "- Processing status: processed" if row["should_process"] else f"- Processing status: {row['processing_status']}",
        f"- Sampling strategy: {sample_meta.get('strategy', 'full')}",
        "",
        "## One-Sentence Summary",
        "",
        facts["one_sentence"],
        "",
        "## Detailed Summary",
        "",
        facts["detailed"],
        "",
        "## Important Contents",
        "",
        f"- Key functions/classes/sections: {', '.join(facts['functions'][:10]) if facts['functions'] else 'None detected'}",
        f"- Important variables/configs: {', '.join(facts['config_keys'][:10]) if facts['config_keys'] else 'None detected'}",
        f"- Important paths: {', '.join(facts['links'][:10]) if facts['links'] else 'None detected'}",
        f"- Important outputs: {', '.join(facts['datasets'][:10]) if facts['datasets'] else 'None detected'}",
        "",
        "## Relationships",
        "",
        "### Direct links found",
    ]
    direct_links = [rel["target"] for rel in facts["relationships"] if rel["direct_or_inferred"] == "direct"]
    inferred_links = [rel for rel in facts["relationships"] if rel["direct_or_inferred"] == "inferred"]
    if direct_links:
        for item in direct_links[:15]:
            body.append(f"- {normalize_obsidian_link(item)}")
    else:
        body.append("- None detected")
    body.extend(["", "### Inferred links"])
    if inferred_links:
        for rel in inferred_links[:15]:
            body.append(f"- {normalize_obsidian_link(rel['target'])} — {rel['evidence']}, confidence {rel['confidence']}")
    else:
        body.append("- None detected")
    body.extend(["", "## Entities"])
    if facts["entities"]:
        body.extend([f"- [[{entity}]]" for entity in facts["entities"][:20]])
    else:
        body.append("- None detected")
    body.extend(["", "## Topics"])
    if facts["topics"]:
        body.extend([f"- [[{topic}]]" for topic in facts["topics"][:20]])
    else:
        body.append("- None detected")
    body.extend([
        "",
        "## Implementation Notes",
        "",
        f"This file fits into the project as a {row['file_category']} artifact within the {row['component_guess']} area.",
    ])
    if not row["should_process"]:
        body.extend(["", "## Manual Review Needed", "", f"Skip reason: {row['skip_reason']}."])
    if not dry_run:
        note_path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return str(note_path)


def yaml_lines(data: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}: [{', '.join(json.dumps(item, ensure_ascii=True) for item in value)}]")
        elif isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        elif isinstance(value, (int, float)):
            lines.append(f"{key}: {value}")
        elif value is None:
            lines.append(f"{key}: null")
        else:
            lines.append(f"{key}: {json.dumps(value, ensure_ascii=True)}")
    return lines


def build_entity_topic_rows(row: pd.Series, facts: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entity_rows: list[dict[str, Any]] = []
    topic_rows: list[dict[str, Any]] = []
    for entity in facts["entities"][:40]:
        entity_rows.append({
            "entity_id": hashlib.sha1(entity.encode("utf-8")).hexdigest()[:16],
            "entity_name": entity,
            "entity_type": guess_entity_type(entity, row),
            "aliases": "",
            "source_files": row["relative_path"],
            "tags": row["file_category"],
            "note_path": str((Path("entities") / safe_note_filename(entity)).as_posix()),
        })
    for topic in facts["topics"][:40]:
        topic_rows.append({
            "topic_id": hashlib.sha1(topic.encode("utf-8")).hexdigest()[:16],
            "topic_name": topic,
            "topic_type": "topic",
            "aliases": "",
            "source_files": row["relative_path"],
            "tags": row["component_guess"],
            "note_path": str((Path("topics") / safe_note_filename(topic)).as_posix()),
        })
    return entity_rows, topic_rows


def build_component_rows(row: pd.Series, facts: dict[str, Any]) -> list[dict[str, Any]]:
    component = row["component_guess"]
    return [{
        "component_id": hashlib.sha1(component.encode("utf-8")).hexdigest()[:16],
        "component_name": component,
        "purpose": f"Heuristic grouping for {component} artifacts.",
        "key_files": row["relative_path"],
        "generated_files": "",
        "dependencies": ", ".join(facts["imports"][:5]),
        "upstream_components": "",
        "downstream_components": "",
        "open_issues": "",
        "note_path": str((Path("components") / safe_note_filename(component)).as_posix()),
    }]


def guess_entity_type(value: str, row: pd.Series) -> str:
    lowered = value.lower()
    if value.endswith(".ipynb") or "notebook" in lowered:
        return "notebook"
    if any(token in lowered for token in ["model", "checkpoint", "surrogate"]):
        return "model"
    if any(token in lowered for token in ["api", "service", "dashboard", "script", "module"]):
        return "module"
    return row["file_category"]


def build_edge_rows(row: pd.Series, facts: dict[str, Any], node_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel in facts["relationships"]:
        edge_id = hashlib.sha1(f"{row['file_id']}::{rel['edge_type']}::{rel['target']}".encode("utf-8")).hexdigest()[:24]
        rows.append({
            "edge_id": edge_id,
            "source_node_id": node_id,
            "target_node_id": f"ref::{hashlib.sha1(rel['target'].encode('utf-8')).hexdigest()[:16]}",
            "source_path": row["relative_path"],
            "target_path": rel["target"],
            "edge_type": rel["edge_type"],
            "evidence": rel["evidence"],
            "confidence": rel["confidence"],
            "direct_or_inferred": rel["direct_or_inferred"],
            "created_by": "build_obsidian_project_graph.py",
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
    return rows


def append_csv(frame: pd.DataFrame, path: Path) -> None:
    if frame is None or frame.empty:
        if not path.exists():
            path.write_text("", encoding="utf-8")
        return
    existing = pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()
    combined = pd.concat([existing, frame], ignore_index=True) if not existing.empty else frame
    combined = combined.drop_duplicates()
    combined.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def normalize_obsidian_link(value: str) -> str:
    value = str(value).strip().strip("[]")
    if value.startswith("http"):
        return value
    if "/" in value or "\\" in value:
        return f"[[{safe_note_filename(value)}]]"
    return f"[[{value}]]"


def rebuild_graph_from_existing(summaries_path: Path, inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = pd.read_csv(summaries_path) if summaries_path.exists() and summaries_path.stat().st_size > 0 else pd.DataFrame()
    nodes = []
    edges = []
    entities = []
    topics = []
    components = []
    if summaries.empty:
        return tuple(pd.DataFrame(columns=cols) for cols in [
            ["node_id", "node_type", "label", "relative_path", "file_id", "component", "category", "note_path", "created_by", "created_at"],
            ["edge_id", "source_node_id", "target_node_id", "source_path", "target_path", "edge_type", "evidence", "confidence", "direct_or_inferred", "created_by", "created_at"],
            ["entity_id", "entity_name", "entity_type", "aliases", "source_files", "tags", "note_path"],
            ["topic_id", "topic_name", "topic_type", "aliases", "source_files", "tags", "note_path"],
            ["component_id", "component_name", "purpose", "key_files", "generated_files", "dependencies", "upstream_components", "downstream_components", "open_issues", "note_path"],
        ])
    inventory_index = inventory.set_index("file_id") if not inventory.empty else pd.DataFrame()
    for _, summary in summaries.iterrows():
        if not not inventory.empty and summary["file_id"] not in inventory_index.index:
            continue
        row = inventory_index.loc[summary["file_id"]]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        node_id = f"file::{row['file_id']}"
        nodes.append({"node_id": node_id, "node_type": "file", "label": row["filename"], "relative_path": row["relative_path"], "file_id": row["file_id"], "component": row["component_guess"], "category": row["file_category"], "note_path": summary.get("note_path", ""), "created_by": "build_obsidian_project_graph.py", "created_at": datetime.now(timezone.utc).isoformat()})
        facts = {"entities": [summary.get("summary", row["filename"])[:40]], "topics": [summary.get("category", row["file_category"])], "imports": []}
        e_rows, t_rows = build_entity_topic_rows(row, facts)
        entities.extend(e_rows)
        topics.extend(t_rows)
        components.extend(build_component_rows(row, facts))
    return pd.DataFrame(nodes), pd.DataFrame(edges), pd.DataFrame(entities), pd.DataFrame(topics), pd.DataFrame(components)


def write_status_notes(output_root: Path, project_root: Path, inventory: pd.DataFrame, backlog: pd.DataFrame, summaries: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame, entities: pd.DataFrame, topics: pd.DataFrame, components: pd.DataFrame, run_log: pd.DataFrame, checkpoint: dict[str, Any], progress_path: Path) -> None:
    counts = summarize_counts(inventory, backlog)
    write_markdown(output_root / "00_MOC_Project_Index.md", project_index_markdown(counts, checkpoint))
    write_markdown(output_root / "01_File_Index.md", table_markdown("File Index", inventory, ["relative_path", "file_category", "component_guess", "processing_status"]))
    write_markdown(output_root / "02_Entity_Index.md", table_markdown("Entity Index", entities, ["entity_name", "entity_type", "source_files"]))
    write_markdown(output_root / "03_Topic_Index.md", table_markdown("Topic Index", topics, ["topic_name", "topic_type", "source_files"]))
    write_markdown(output_root / "04_Component_Index.md", table_markdown("Component Index", components, ["component_name", "purpose", "key_files"]))
    write_markdown(output_root / "05_Backlog_Status.md", backlog_status_markdown(counts, checkpoint))
    write_markdown(output_root / "06_Unprocessed_Files.md", table_markdown("Unprocessed Files", backlog[backlog["status"].isin(["pending", "failed", "needs_manual_review", "needs_large_file_strategy"])] if not backlog.empty else pd.DataFrame(), ["relative_path", "status", "skip_reason"]))
    write_markdown(output_root / "07_Large_Or_Binary_Files.md", table_markdown("Large Or Binary Files", backlog[backlog["status"].isin(["needs_large_file_strategy", "skipped"]) ] if not backlog.empty else pd.DataFrame(), ["relative_path", "status", "error_message"]))
    write_markdown(output_root / "08_Broken_Or_Unreadable_Files.md", table_markdown("Broken Or Unreadable Files", backlog[backlog["status"].isin(["failed", "needs_manual_review"]) ] if not backlog.empty else pd.DataFrame(), ["relative_path", "status", "error_message"]))
    write_markdown(output_root / "09_Generated_Graph_Explanation.md", graph_explanation_markdown(project_root, checkpoint))
    write_markdown(output_root / "mocs/MOC_Dashboard.md", moc_markdown("Dashboard", inventory, ["dashboard"]))
    write_markdown(output_root / "mocs/MOC_Data_Lake.md", moc_markdown("Data Lake", inventory, ["data", "canonical", "raw"]))
    write_markdown(output_root / "mocs/MOC_Models.md", moc_markdown("Models", inventory, ["surrogate", "model", "checkpoint"]))
    write_markdown(output_root / "mocs/MOC_API_Runtime.md", moc_markdown("API Runtime", inventory, ["api", "service", "fastapi"]))
    write_markdown(output_root / "mocs/MOC_Docker.md", moc_markdown("Docker", inventory, ["docker", "container"]))
    write_markdown(output_root / "mocs/MOC_Documentation.md", moc_markdown("Documentation", inventory, ["docs", "readme", "report"]))
    write_markdown(output_root / "mocs/MOC_Unprocessed.md", moc_markdown("Unprocessed", backlog if not backlog.empty else inventory, ["pending", "failed", "needs_manual_review"]))
    progress = {
        "total_files": int(len(inventory)),
        "pending": int((backlog["status"] == "pending").sum()) if not backlog.empty else 0,
        "processing": int((backlog["status"] == "processing").sum()) if not backlog.empty else 0,
        "processed": int((backlog["status"] == "processed").sum()) if not backlog.empty else 0,
        "skipped": int((backlog["status"] == "skipped").sum()) if not backlog.empty else 0,
        "failed": int((backlog["status"] == "failed").sum()) if not backlog.empty else 0,
        "duplicates": int((backlog["status"] == "duplicate").sum()) if not backlog.empty else 0,
        "last_batch_id": checkpoint.get("last_batch_id"),
        "last_run_time": checkpoint.get("last_run_time"),
        "next_recommended_batch": next_batch_recommendation(backlog),
    }
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def table_markdown(title: str, frame: pd.DataFrame, columns: list[str]) -> str:
    lines = [f"# {title}", ""]
    if frame is None or frame.empty:
        lines.append("No rows.")
        return "\n".join(lines)
    visible = frame.copy()
    for column in columns:
        if column not in visible.columns:
            visible[column] = ""
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * len(columns))
    for _, row in visible.head(500).iterrows():
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def project_index_markdown(counts: dict[str, int], checkpoint: dict[str, Any]) -> str:
    return "\n".join([
        "# Project Graph Index",
        "",
        f"- Total files: {counts.get('total_files', 0)}",
        f"- Processed: {counts.get('processed', 0)}",
        f"- Pending: {counts.get('pending', 0)}",
        f"- Failed: {counts.get('failed', 0)}",
        f"- Last batch: {checkpoint.get('last_batch_id')}",
        f"- Last run: {checkpoint.get('last_run_time')}",
    ])


def backlog_status_markdown(counts: dict[str, int], checkpoint: dict[str, Any]) -> str:
    return "\n".join([
        "# Backlog Status",
        "",
        f"- Total files: {counts.get('total_files', 0)}",
        f"- Pending: {counts.get('pending', 0)}",
        f"- Processing: {counts.get('processing', 0)}",
        f"- Processed: {counts.get('processed', 0)}",
        f"- Skipped: {counts.get('skipped', 0)}",
        f"- Failed: {counts.get('failed', 0)}",
        f"- Duplicates: {counts.get('duplicates', 0)}",
        f"- Empty: {counts.get('empty', 0)}",
        f"- Needs manual review: {counts.get('needs_manual_review', 0)}",
        f"- Last batch ID: {checkpoint.get('last_batch_id')}",
        f"- Last run time: {checkpoint.get('last_run_time')}",
        f"- Next recommended batch: {checkpoint.get('resume_cursor')}",
    ])


def graph_explanation_markdown(project_root: Path, checkpoint: dict[str, Any]) -> str:
    return "\n".join([
        "# Generated Graph Explanation",
        "",
        "This vault is produced by a resumable local pipeline that inventories files, writes notes for processed files, and persists backlog state in CSV and JSON files.",
        "",
        f"- Project root: {project_root}",
        f"- Last batch ID: {checkpoint.get('last_batch_id')}",
        "- Resume by rerunning with `--resume`.",
        "- Rebuild graph metadata with `--rebuild-graph`.",
        "- The original source files are never modified.",
    ])


def moc_markdown(title: str, frame: pd.DataFrame, keywords: list[str]) -> str:
    if frame is None or frame.empty:
        filtered = pd.DataFrame()
    else:
        lowered_keywords = [keyword.lower() for keyword in keywords]
        mask: list[bool] = []
        for _, row in frame.iterrows():
            haystack = " ".join(str(value).lower() for value in row.values)
            mask.append(any(keyword in haystack for keyword in lowered_keywords))
        filtered = frame[pd.Series(mask, index=frame.index)]
    lines = [f"# MOC {title}", "", "## Overview", "", f"This map highlights files related to {title.lower()}."]
    lines.extend(["", "## Most Important Files", ""])
    if filtered.empty:
        lines.append("- None detected yet")
    else:
        for _, row in filtered.head(50).iterrows():
            lines.append(f"- [[{safe_note_filename(row.get('relative_path', row.get('topic_name', title)))}]]")
    lines.extend(["", "## Next Files To Inspect", "", "- Pending files in the backlog", "", "## Unresolved Questions", "", "- Which files are high-priority but still pending?", "- Which inferred relationships should be validated manually?"])
    return "\n".join(lines)


def next_batch_recommendation(backlog: pd.DataFrame) -> str:
    if backlog is None or backlog.empty:
        return "--inventory-only"
    pending = backlog[backlog["status"].isin(["pending", "failed", "needs_manual_review", "needs_large_file_strategy"])]
    if pending.empty:
        return "--rebuild-graph"
    small = pending[pending["size_bytes"] < 50_000]
    if not small.empty:
        return "--process-batch --batch-size 100"
    medium = pending[(pending["size_bytes"] >= 50_000) & (pending["size_bytes"] < LARGE_TEXT_LIMIT)]
    if not medium.empty:
        return "--process-batch --batch-size 10"
    return "--process-batch --batch-size 1"


def write_report(output_root: Path, inventory: pd.DataFrame, backlog: pd.DataFrame, summaries: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame, entities: pd.DataFrame, topics: pd.DataFrame, components: pd.DataFrame, run_log: pd.DataFrame, checkpoint: dict[str, Any]) -> None:
    report = [
        "# Project Graph Build Report",
        "",
        f"- Total files inventoried: {len(inventory)}",
        f"- Total files processed: {int((backlog['status'] == 'processed').sum()) if not backlog.empty else 0}",
        f"- Total skipped: {int((backlog['status'] == 'skipped').sum()) if not backlog.empty else 0}",
        f"- Total failed: {int((backlog['status'] == 'failed').sum()) if not backlog.empty else 0}",
        f"- Total duplicates: {int((backlog['status'] == 'duplicate').sum()) if not backlog.empty else 0}",
        f"- Total notes generated: {len(summaries)}",
        f"- Total entities: {len(entities)}",
        f"- Total topics: {len(topics)}",
        f"- Total graph edges: {len(edges)}",
        f"- Most connected files: {most_connected(edges)}",
        f"- Most connected topics: {most_connected_topics(topics)}",
        f"- Unprocessed backlog: {int((backlog['status'].isin(['pending', 'failed', 'needs_manual_review', 'needs_large_file_strategy'])).sum()) if not backlog.empty else 0}",
        f"- Next recommended run command: python scripts/build_obsidian_project_graph.py --project-root . --output-root docs/obsidian/project_graph_vault {next_batch_recommendation(backlog)} --resume",
        "",
        "## Known Limitations",
        "",
        "- Relationship inference is heuristic unless a direct import/link/reference is found.",
        "- PDFs are metadata-only unless text is readily extractable.",
        "- Large files are sampled rather than fully ingested.",
    ]
    write_markdown(output_root / "PROJECT_GRAPH_BUILD_REPORT.md", "\n".join(report))


def most_connected(edges: pd.DataFrame) -> str:
    if edges is None or edges.empty:
        return "n/a"
    counts = Counter(edges["source_path"].astype(str).tolist() + edges["target_path"].astype(str).tolist())
    return ", ".join(f"{path} ({count})" for path, count in counts.most_common(5))


def most_connected_topics(topics: pd.DataFrame) -> str:
    if topics is None or topics.empty:
        return "n/a"
    counts = Counter(topics["topic_name"].astype(str).tolist())
    return ", ".join(f"{topic} ({count})" for topic, count in counts.most_common(5))


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def summarize_counts(inventory: pd.DataFrame, backlog: pd.DataFrame) -> dict[str, int]:
    counts = {"total_files": int(len(inventory)), "pending": 0, "processing": 0, "processed": 0, "skipped": 0, "failed": 0, "duplicates": 0, "empty": 0, "needs_manual_review": 0}
    if backlog is None or backlog.empty:
        return counts
    for key in ["pending", "processing", "processed", "skipped", "failed", "duplicate", "needs_manual_review"]:
        counts[key if key != "duplicate" else "duplicates"] = int((backlog["status"] == key).sum())
    counts["empty"] = int((backlog["skip_reason"] == "empty").sum()) if "skip_reason" in backlog.columns else 0
    return counts


def write_csv_rowwise(path: Path, frame: pd.DataFrame) -> None:
    if frame is None or frame.empty:
        return
    append_csv(frame, path)


if __name__ == "__main__":
    raise SystemExit(main())
