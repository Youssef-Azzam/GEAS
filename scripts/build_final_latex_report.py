"""Build the final Grid EV Advisory technical LaTeX report package.

The generator is intentionally evidence-safe:
- measured rows are pulled from local JSON/CSV/parquet artifacts when present;
- future values are explicitly labeled as projected_final or acceptance_target;
- generated traceability files record the source behind each major table/claim.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "docs" / "latex" / "grid_ev_advisory_final_technical_report"
SECTIONS = OUT_ROOT / "sections"
TABLES = OUT_ROOT / "tables"
GENERATED = OUT_ROOT / "generated"
EXCERPTS = GENERATED / "excerpts"
FIG_PLANTUML = OUT_ROOT / "figures" / "plantuml"
FIG_MERMAID = OUT_ROOT / "figures" / "mermaid"
FIG_RENDERED = OUT_ROOT / "figures" / "rendered"


STATUS_VALUES = {
    "measured",
    "measured_smoke",
    "measured_canary",
    "interrupted_partial",
    "projected_final",
    "acceptance_target",
    "implemented",
    "implemented_with_caveat",
    "provisional",
    "failed_rejected",
    "planned",
    "unknown_not_proven",
}


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def sha256_file(path: Path) -> str:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def redact_sensitive(text: str) -> str:
    """Redact local paths and tokens before writing report-visible outputs."""
    project_variants = {
        str(PROJECT_ROOT),
        str(PROJECT_ROOT).replace("\\", "/"),
        PROJECT_ROOT.as_posix(),
    }
    for variant in project_variants:
        if variant:
            text = text.replace(variant, "<PROJECT_ROOT>")
    text = re.sub(r"hf_[A-Za-z0-9]{12,}", "<HF_TOKEN_REDACTED>", text)
    text = re.sub(r"[A-Za-z]:\\Users\\[^\\\s,;\"']+", "<USER_HOME>", text)
    text = re.sub(
        r"[A-Za-z]:\\coding\\Projects\\USSEE\\Implementations\\DigitalTwin\.2\.0",
        "<PROJECT_ROOT>",
        text,
    )
    text = re.sub(r"[A-Za-z]:\\[^\s,;\"']{20,}", "<LOCAL_PATH>", text)
    return text


def sanitize_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, list):
        return [sanitize_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize_obj(v) for k, v in value.items()}
    return value


def listing_safe(text: str) -> str:
    text = (
        text.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2026", "...")
    )
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def tex_escape(value: Any) -> str:
    text = redact_sensitive("" if value is None else str(value))
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
    }
    escaped = "".join(replacements.get(ch, ch) for ch in text)
    escaped = escaped.replace(r"\_", r"\_\allowbreak{}")
    escaped = escaped.replace("/", r"/\allowbreak{}")
    escaped = escaped.replace(r"\textbackslash{}", r"\textbackslash{}\allowbreak{}")
    escaped = escaped.replace("-", r"-\allowbreak{}")
    return escaped


def fmt(value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return ""
    try:
        number = float(value)
    except Exception:
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.1f}"
    return f"{number:.{digits}f}"


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except Exception:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def fmt_pct(numerator: Any, denominator: Any, digits: int = 1) -> str:
    n = safe_float(numerator)
    d = safe_float(denominator)
    if n is None or d in (None, 0):
        return ""
    return f"{100.0 * n / d:.{digits}f}%"


def compact_counts(counts: Any, max_items: int = 5) -> str:
    if not isinstance(counts, dict) or not counts:
        return ""
    items = sorted(counts.items(), key=lambda kv: (-safe_float(kv[1]) if safe_float(kv[1]) is not None else 0, str(kv[0])))
    rendered = [f"{k}: {v}" for k, v in items[:max_items]]
    if len(items) > max_items:
        rendered.append(f"+{len(items) - max_items} more")
    return "; ".join(rendered)


def parse_source_value(value: Any, trace: list[dict[str, Any]], label: str, source: Path, status: str = "measured") -> Any:
    if source.exists():
        trace.append({"claim_or_table": label, "source_path": rel(source), "status": status})
    return value


def table_tex(
    caption: str,
    label: str,
    columns: list[tuple[str, str]],
    rows: list[dict[str, Any]],
    widths: list[str] | None = None,
    font_size: str = r"\scriptsize",
) -> str:
    if font_size == r"\scriptsize" and len(columns) >= 9:
        font_size = r"\tiny"
    widths = widths or [f"{0.92 / max(1, len(columns)):.3f}\\linewidth"] * len(columns)
    colspec = "@{}" + "".join([f">{{\\raggedright\\arraybackslash}}p{{{w}}}" for w in widths]) + "@{}"
    lines = [
        r"\begingroup",
        r"\setlength{\tabcolsep}{2pt}",
        font_size,
        rf"\begin{{longtable}}{{{colspec}}}",
        rf"\caption{{{tex_escape(caption)}}}\label{{{label}}}\\",
        r"\toprule",
        " & ".join(r"\textbf{" + tex_escape(title) + "}" for _, title in columns) + r"\\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(r"\textbf{" + tex_escape(title) + "}" for _, title in columns) + r"\\",
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        lines.append(" & ".join(tex_escape(row.get(key, "")) for key, _ in columns) + r"\\")
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", r"\endgroup"])
    return "\n".join(lines) + "\n"


def git_snapshot() -> tuple[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        state = "dirty workspace" if dirty else "clean workspace"
        return commit or "local uncommitted workspace", state
    except Exception:
        return "local uncommitted workspace", "git unavailable"


def latest_matching(pattern: str) -> Path | None:
    paths = list(PROJECT_ROOT.glob(pattern))
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def short_run_name(value: str) -> str:
    text = str(value)
    for prefix in [
        "temporal_pf_opf_full_",
        "temporal_pf_opf_smoke_",
        "pf_opf_surrogate_",
        "opf_ac_ev_",
    ]:
        text = text.replace(prefix, "")
    return text


def status_ok(status: str) -> str:
    if status not in STATUS_VALUES:
        raise ValueError(f"Unknown metric status: {status}")
    return status


def collect_dataset_analysis(trace: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Collect processed data-lake and balancing evidence."""
    report_path = PROJECT_ROOT / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/20260603T_strict_primary_20942/balanced_dataset_report.json"
    eda_path = PROJECT_ROOT / "data/digital_twin_outputs/surrogate_outputs/pf_opf_v2/eda_runs/empirical_balanced_smoke_20260531T170327Z/empirical_balanced_readiness_summary.json"
    report = read_json(report_path)
    eda = read_json(eda_path)

    trace.extend(
        [
            {"claim_or_table": "processed_balanced_dataset_report", "source_path": rel(report_path), "status": "measured"},
            {"claim_or_table": "processed_empirical_eda_readiness", "source_path": rel(eda_path), "status": "measured_smoke"},
        ]
    )

    quality_rows = [
        {
            "metric": "Discovered empirical roots",
            "raw_empirical": eda.get("discovered_roots", ""),
            "clean_or_balanced": eda.get("eligible_empirical_roots", ""),
            "interpretation": "Root discovery worked; roughly half of discovered roots met the empirical/all48 eligibility criteria.",
            "status": "measured_smoke",
        },
        {
            "metric": "PF label rows",
            "raw_empirical": eda.get("raw_label_rows", ""),
            "clean_or_balanced": eda.get("clean_label_rows", ""),
            "interpretation": "Cleaning removed infeasible/non-regression rows before class balancing.",
            "status": "measured_smoke",
        },
        {
            "metric": "Clean areas",
            "raw_empirical": "",
            "clean_or_balanced": eda.get("area_count_clean", ""),
            "interpretation": "Area coverage is broad enough for area-held-out splits, but split leakage checks remain mandatory.",
            "status": "measured_smoke",
        },
        {
            "metric": "Temporal-ready roots",
            "raw_empirical": "",
            "clean_or_balanced": eda.get("temporal_ready_root_count", ""),
            "interpretation": "These roots expose the required all48 PF files for Notebook 36 sequence construction.",
            "status": "measured_smoke",
        },
        {
            "metric": "OPF proxy-ready roots",
            "raw_empirical": "",
            "clean_or_balanced": eda.get("opf_proxy_ready_root_count", ""),
            "interpretation": "Proxy availability is lower than PF availability; final OPF overlays are generated separately.",
            "status": "measured_smoke",
        },
        {
            "metric": "Accepted temporal sequences",
            "raw_empirical": "",
            "clean_or_balanced": report.get("temporal_sequences", ""),
            "interpretation": "The strict balanced manifest is the training-facing temporal dataset.",
            "status": "measured",
        },
        {
            "metric": "Classification manifest rows",
            "raw_empirical": "",
            "clean_or_balanced": report.get("classification_manifest_rows", ""),
            "interpretation": "Classification-only rows preserve status evidence that is not safe for regression labels.",
            "status": "measured",
        },
    ]

    classes = ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]
    raw_counts = eda.get("raw_primary_class_counts", {})
    clean_counts = eda.get("clean_primary_class_counts", {})
    static_counts = report.get("static_bucket_counts", {})
    temporal_counts = report.get("temporal_bucket_counts", {})
    raw_total = sum(safe_float(v) or 0 for v in raw_counts.values())
    clean_total = sum(safe_float(v) or 0 for v in clean_counts.values())
    static_total = sum(safe_float(v) or 0 for v in static_counts.values())
    temporal_total = sum(safe_float(v) or 0 for v in temporal_counts.values())
    class_rows: list[dict[str, Any]] = []
    for cls in classes:
        class_rows.append(
            {
                "class": cls,
                "raw_empirical": raw_counts.get(cls, 0),
                "raw_pct": fmt_pct(raw_counts.get(cls, 0), raw_total),
                "clean_empirical": clean_counts.get(cls, 0),
                "clean_pct": fmt_pct(clean_counts.get(cls, 0), clean_total),
                "static_balanced": static_counts.get(cls, 0),
                "static_pct": fmt_pct(static_counts.get(cls, 0), static_total),
                "temporal_balanced": temporal_counts.get(cls, 0),
                "temporal_pct": fmt_pct(temporal_counts.get(cls, 0), temporal_total),
                "interpretation": (
                    "Excluded from regression but retained as status evidence"
                    if cls == "INFEASIBLE"
                    else "Balanced target class for static/temporal training"
                ),
                "status": "measured",
            }
        )

    subclass_counts = report.get("temporal_subclass_counts", {})
    subclass_total = sum(safe_float(v) or 0 for v in subclass_counts.values())
    subclass_rows = [
        {
            "subclass": subclass,
            "sequence_count": count,
            "share": fmt_pct(count, subclass_total),
            "interpretation": (
                "Fully represented as the available SAFE subclass in the current temporal manifest"
                if subclass.startswith("SAFE")
                else "Scarce subclass retained rather than down-sampled away"
            ),
            "status": "measured",
        }
        for subclass, count in sorted(subclass_counts.items(), key=lambda kv: (-safe_float(kv[1]) if safe_float(kv[1]) is not None else 0, kv[0]))
    ]

    selection_rows: list[dict[str, Any]] = []
    for cls, values in report.get("selection_report", {}).items():
        target = values.get("target", "")
        selection_rows.append(
            {
                "class": cls,
                "target": target,
                "older_v3_selected": values.get("old_selected", ""),
                "recovery_selected": values.get("recovery_selected", ""),
                "cached_old": values.get("old_cached_selected", ""),
                "uncached_old": values.get("old_uncached_selected", ""),
                "target_met": "yes"
                if (safe_float(values.get("old_selected", 0)) or 0) + (safe_float(values.get("recovery_selected", 0)) or 0)
                == (safe_float(target) or -1)
                else "review",
                "interpretation": (
                    "NEAR required recovery sequences; this is the dataset bottleneck."
                    if cls == "NEAR"
                    else "Met from existing cached V3 pool."
                ),
            }
        )

    cache = report.get("cache_reuse_preview", {})
    recovery = report.get("recovery_near_precache_report", {})
    cache_rows = [
        {
            "metric": "Selected temporal sequences",
            "value": cache.get("selected_sequences", report.get("temporal_sequences", "")),
            "interpretation": "Total 48-step examples selected for Notebook 36.",
        },
        {
            "metric": "Cache hits",
            "value": cache.get("cache_hit_sequences", ""),
            "interpretation": "Sequences already present in the reusable temporal cache.",
        },
        {
            "metric": "Missing cache sequences",
            "value": cache.get("missing_sequences", ""),
            "interpretation": "Zero means Notebook 36 should reuse cache rather than rebuild the full lake.",
        },
        {
            "metric": "Expected timesteps per sequence",
            "value": cache.get("expected_steps", 48),
            "interpretation": "The all48 contract requires time_index 0..47 for every temporal sequence.",
        },
        {
            "metric": "Recovery NEAR requested",
            "value": recovery.get("requested_recovery_sequences", ""),
            "interpretation": "Additional NEAR examples added to make primary balance exact.",
        },
        {
            "metric": "Recovery workers processed",
            "value": recovery.get("workers_processed", ""),
            "interpretation": "Distributed recovery precache breadth.",
        },
        {
            "metric": "Recovery sequences cached",
            "value": recovery.get("cached_recovery_sequences", ""),
            "interpretation": "All requested recovery NEAR sequences were cached.",
        },
    ]

    recovery_rows = []
    for item in recovery.get("worker_reports", []):
        recovery_rows.append(
            {
                "worker_id": item.get("worker_id", ""),
                "requested": item.get("requested_sequences", ""),
                "cached": item.get("cached_sequences", ""),
                "skipped": item.get("cache_report", {}).get("skipped_sequence_count", ""),
                "expected_steps": item.get("cache_report", {}).get("expected_steps", ""),
                "status": "measured",
            }
        )

    return {
        "data_quality": quality_rows,
        "class_balance": class_rows,
        "subclass_distribution": subclass_rows,
        "source_selection": selection_rows,
        "cache_reuse": cache_rows,
        "recovery_worker_summary": recovery_rows,
    }


def collect_manifest_distributions(trace: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Build processed ledgers from the accepted balanced manifests."""
    base = PROJECT_ROOT / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/20260603T_strict_primary_20942"
    temporal_path = base / "balanced_temporal_sequence_manifest.parquet"
    static_path = base / "balanced_static_graph_manifest.parquet"
    root_path = base / "temporal_root_manifest.parquet"
    out = {
        "scenario_family_distribution": [],
        "split_class_distribution": [],
        "source_group_distribution": [],
        "root_coverage_ledger": [],
        "area_coverage_ledger": [],
        "static_schema_distribution": [],
    }
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return out

    if temporal_path.exists():
        df = pd.read_parquet(temporal_path)
        trace.append({"claim_or_table": "temporal_manifest_processed_distributions", "source_path": rel(temporal_path), "status": "measured"})
        family = (
            df.groupby("scenario_family")
            .agg(
                sequences=("sequence_id", "count"),
                areas=("secondary_area_id", "nunique"),
                roots=("root_id", "nunique"),
                safe=("worst_primary_class", lambda s: int((s == "SAFE").sum())),
                near=("worst_primary_class", lambda s: int((s == "NEAR").sum())),
                violation=("worst_primary_class", lambda s: int((s == "VIOLATION").sum())),
                mean_stress=("max_stress_score", "mean"),
                max_stress=("max_stress_score", "max"),
            )
            .reset_index()
            .sort_values(["sequences", "scenario_family"], ascending=[False, True])
        )
        total = len(df)
        for _, r in family.iterrows():
            out["scenario_family_distribution"].append(
                {
                    "family": r["scenario_family"],
                    "sequences": int(r["sequences"]),
                    "share": fmt_pct(r["sequences"], total),
                    "areas": int(r["areas"]),
                    "roots": int(r["roots"]),
                    "safe": int(r["safe"]),
                    "near": int(r["near"]),
                    "violation": int(r["violation"]),
                    "mean_stress": fmt(r["mean_stress"]),
                    "max_stress": fmt(r["max_stress"]),
                    "status": "measured",
                }
            )

        split = (
            df.groupby(["split", "worst_primary_class"])
            .size()
            .reset_index(name="sequences")
            .sort_values(["split", "worst_primary_class"])
        )
        for _, r in split.iterrows():
            denom = len(df[df["split"] == r["split"]])
            out["split_class_distribution"].append(
                {
                    "split": r["split"],
                    "class": r["worst_primary_class"],
                    "sequences": int(r["sequences"]),
                    "within_split_share": fmt_pct(r["sequences"], denom),
                    "status": "measured",
                }
            )

        source = (
            df.groupby(["source_group", "worst_primary_class"])
            .agg(sequences=("sequence_id", "count"), areas=("secondary_area_id", "nunique"), roots=("root_id", "nunique"))
            .reset_index()
            .sort_values(["source_group", "worst_primary_class"])
        )
        for _, r in source.iterrows():
            out["source_group_distribution"].append(
                {
                    "source_group": r["source_group"],
                    "class": r["worst_primary_class"],
                    "sequences": int(r["sequences"]),
                    "areas": int(r["areas"]),
                    "roots": int(r["roots"]),
                    "status": "measured",
                }
            )

        root = (
            df.groupby(["root_id", "source_group"])
            .agg(
                sequences=("sequence_id", "count"),
                areas=("secondary_area_id", "nunique"),
                safe=("worst_primary_class", lambda s: int((s == "SAFE").sum())),
                near=("worst_primary_class", lambda s: int((s == "NEAR").sum())),
                violation=("worst_primary_class", lambda s: int((s == "VIOLATION").sum())),
                families=("scenario_family", "nunique"),
                split_count=("split", "nunique"),
            )
            .reset_index()
            .sort_values(["sequences", "root_id"], ascending=[False, True])
        )
        for _, r in root.iterrows():
            out["root_coverage_ledger"].append(
                {
                    "root_id": r["root_id"],
                    "source_group": r["source_group"],
                    "sequences": int(r["sequences"]),
                    "areas": int(r["areas"]),
                    "safe": int(r["safe"]),
                    "near": int(r["near"]),
                    "violation": int(r["violation"]),
                    "families": int(r["families"]),
                    "split_count": int(r["split_count"]),
                    "status": "measured",
                }
            )

        area = (
            df.groupby("secondary_area_id")
            .agg(
                sequences=("sequence_id", "count"),
                roots=("root_id", "nunique"),
                safe=("worst_primary_class", lambda s: int((s == "SAFE").sum())),
                near=("worst_primary_class", lambda s: int((s == "NEAR").sum())),
                violation=("worst_primary_class", lambda s: int((s == "VIOLATION").sum())),
                families=("scenario_family", "nunique"),
                splits=("split", "nunique"),
                source_groups=("source_group", "nunique"),
                mean_stress=("max_stress_score", "mean"),
                max_stress=("max_stress_score", "max"),
            )
            .reset_index()
            .sort_values(["sequences", "secondary_area_id"], ascending=[False, True])
        )
        for _, r in area.iterrows():
            out["area_coverage_ledger"].append(
                {
                    "area_id": str(r["secondary_area_id"]).split(":")[-1],
                    "sequences": int(r["sequences"]),
                    "roots": int(r["roots"]),
                    "safe": int(r["safe"]),
                    "near": int(r["near"]),
                    "violation": int(r["violation"]),
                    "families": int(r["families"]),
                    "splits": int(r["splits"]),
                    "source_groups": int(r["source_groups"]),
                    "mean_stress": fmt(r["mean_stress"]),
                    "max_stress": fmt(r["max_stress"]),
                    "status": "measured",
                }
            )

    if static_path.exists():
        sdf = pd.read_parquet(static_path)
        trace.append({"claim_or_table": "static_manifest_processed_schema_distribution", "source_path": rel(static_path), "status": "measured"})
        if {"source_group", "split", "primary_class"}.issubset(sdf.columns):
            grouped = (
                sdf.groupby(["source_group", "split", "primary_class"])
                .agg(graphs=("graph_id", "count"), areas=("secondary_area_id", "nunique"), families=("scenario_family", "nunique"))
                .reset_index()
                .sort_values(["source_group", "split", "primary_class"])
            )
            for _, r in grouped.iterrows():
                out["static_schema_distribution"].append(
                    {
                        "source_group": r["source_group"],
                        "split": r["split"],
                        "class": r["primary_class"],
                        "graphs": int(r["graphs"]),
                        "areas": int(r["areas"]),
                        "families": int(r["families"]),
                        "status": "measured",
                    }
                )

    if root_path.exists():
        trace.append({"claim_or_table": "temporal_root_manifest_root_count", "source_path": rel(root_path), "status": "measured"})
    return out


def collect_model_metrics(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    temporal_runs = sorted(
        (PROJECT_ROOT / "data" / "digital_twin_outputs" / "surrogate_outputs" / "temporal_pf_opf" / "runs").glob(
            "*/temporal_all_model_metrics.csv"
        ),
        key=lambda p: p.stat().st_mtime,
    )
    seen: set[tuple[str, str]] = set()
    for csv_path in temporal_runs:
        run_name = csv_path.parent.name
        for row in read_csv(csv_path):
            model = row.get("model_name", "unknown")
            key = (run_name, model)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "model_name": model,
                    "data_version": "v3_empirical_balanced_plus_older_v3",
                    "split": "area-held-out test/capped evaluation",
                    "voltage_mae": fmt(row.get("graph_v_min_pu_mae")),
                    "line_mae": fmt(row.get("graph_max_line_loading_percent_mae")),
                    "trafo_mae": fmt(row.get("graph_max_trafo_loading_percent_mae")),
                    "macro_f1": fmt(row.get("macro_f1")),
                    "near_f1": fmt(row.get("near_f1")),
                    "violation_recall": fmt(row.get("violation_recall")),
                    "false_safe_rate": fmt(row.get("false_safe_rate")),
                    "status": status_ok("measured"),
                    "source": rel(csv_path),
                    "run": short_run_name(run_name),
                }
            )
        trace.append(
            {
                "claim_or_table": "model_comparison_temporal",
                "source_path": rel(csv_path),
                "status": "measured",
            }
        )

    static_csv = PROJECT_ROOT / "data/digital_twin_outputs/surrogate_outputs/pf_opf_v2/runs/pf_opf_surrogate_v3_empirical_balanced_smoke_20260531T170933Z/pyg_smoke_metrics.csv"
    for row in read_csv(static_csv):
        rows.append(
            {
                "model_name": "Notebook30 static " + row.get("model_name", "GraphMLPBaseline"),
                "data_version": row.get("dataset_mode", "v3 empirical balanced smoke"),
                "split": "static smoke test",
                "voltage_mae": fmt(row.get("graph_v_min_pu_mae")),
                "line_mae": fmt(row.get("graph_max_line_loading_percent_mae")),
                "trafo_mae": fmt(row.get("graph_max_trafo_loading_percent_mae")),
                "macro_f1": fmt(row.get("macro_f1")),
                "near_f1": fmt(row.get("near_f1")),
                "violation_recall": fmt(row.get("violation_recall")),
                "false_safe_rate": fmt(row.get("false_safe_rate")),
                "status": status_ok("measured_smoke"),
                "source": rel(static_csv),
                "run": short_run_name("pf_opf_surrogate_v3_empirical_balanced_smoke_20260531T170933Z"),
            }
        )
    if static_csv.exists():
        trace.append({"claim_or_table": "model_comparison_static_smoke", "source_path": rel(static_csv), "status": "measured_smoke"})

    rows.append(
        {
            "model_name": "Accepted temporal ensemble target",
            "data_version": "final promoted balanced V3 + OPF overlay",
            "split": "area-held-out final test",
            "voltage_mae": "<=0.0060",
            "line_mae": "<=5.0000",
            "trafo_mae": "<=8.0000",
            "macro_f1": ">=0.9000",
            "near_f1": ">=0.9000",
            "violation_recall": ">=0.9900",
            "false_safe_rate": "<=0.0100",
            "status": status_ok("acceptance_target"),
            "source": "project acceptance policy",
            "run": "future promotion gate",
        }
    )
    trace.append({"claim_or_table": "accepted_temporal_ensemble_target", "source_path": "project acceptance policy", "status": "acceptance_target"})
    return rows


def collect_temporal_history(trace: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect per-epoch temporal training evidence and summarized interpretation rows."""
    history_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return history_rows, summary_rows

    for path in sorted((PROJECT_ROOT / "data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/runs").glob("*/*_history.csv")):
        model = path.name.replace("_history.csv", "")
        run = path.parent.name
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df.empty:
            continue
        status = "measured" if len(df) >= 30 else "interrupted_partial"
        trace.append({"claim_or_table": f"temporal_history_{run}_{model}", "source_path": rel(path), "status": status})
        for _, r in df.iterrows():
            history_rows.append(
                {
                    "run": short_run_name(run),
                    "model": model,
                    "epoch": int(r.get("epoch", 0)),
                    "train_loss": fmt(r.get("train_loss")),
                    "v_mae": fmt(r.get("graph_v_min_pu_mae")),
                    "line_mae": fmt(r.get("graph_max_line_loading_percent_mae")),
                    "trafo_mae": fmt(r.get("graph_max_trafo_loading_percent_mae")),
                    "macro_f1": fmt(r.get("macro_f1")),
                    "violation_recall": fmt(r.get("violation_recall")),
                    "false_safe": fmt(r.get("false_safe_rate")),
                    "status": status,
                }
            )
        metric_df = df.copy()
        for col in ["false_safe_rate", "violation_recall", "macro_f1", "graph_v_min_pu_mae", "graph_max_line_loading_percent_mae"]:
            if col not in metric_df.columns:
                metric_df[col] = float("nan")
        metric_df["_score"] = (
            metric_df["false_safe_rate"].fillna(9.0) * 10.0
            - metric_df["violation_recall"].fillna(0.0)
            - metric_df["macro_f1"].fillna(0.0)
            + metric_df["graph_v_min_pu_mae"].fillna(9.0)
        )
        best = metric_df.sort_values(["_score", "graph_max_line_loading_percent_mae"], na_position="last").iloc[0]
        final = metric_df.sort_values("epoch").iloc[-1]
        summary_rows.append(
            {
                "run": short_run_name(run),
                "model": model,
                "epochs_recorded": len(df),
                "best_epoch": int(best.get("epoch", 0)),
                "best_false_safe": fmt(best.get("false_safe_rate")),
                "best_violation_recall": fmt(best.get("violation_recall")),
                "best_macro_f1": fmt(best.get("macro_f1")),
                "final_v_mae": fmt(final.get("graph_v_min_pu_mae")),
                "final_line_mae": fmt(final.get("graph_max_line_loading_percent_mae")),
                "final_false_safe": fmt(final.get("false_safe_rate")),
                "interpretation": (
                    "Complete 30-epoch run; useful for comparative ranking but still gated by false-safe risk."
                    if len(df) >= 30
                    else "Interrupted/partial run; useful only as diagnostic evidence."
                ),
                "status": status,
            }
        )
    return history_rows, summary_rows


def collect_model_ranking(model_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    measured = [r for r in model_rows if r.get("status") in {"measured", "measured_smoke"}]
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in measured:
        false_safe = safe_float(row.get("false_safe_rate"))
        violation = safe_float(row.get("violation_recall"))
        macro = safe_float(row.get("macro_f1"))
        line = safe_float(row.get("line_mae"))
        if false_safe is None or violation is None or macro is None:
            score = 999.0
        else:
            score = 10.0 * false_safe - violation - macro + 0.001 * (line or 0)
        scored.append((score, row))
    out: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(sorted(scored, key=lambda item: item[0]), start=1):
        fs = safe_float(row.get("false_safe_rate")) or 0.0
        vr = safe_float(row.get("violation_recall")) or 0.0
        out.append(
            {
                "rank": rank,
                "model": row.get("model_name", ""),
                "run": row.get("run", ""),
                "false_safe": row.get("false_safe_rate", ""),
                "violation_recall": row.get("violation_recall", ""),
                "macro_f1": row.get("macro_f1", ""),
                "line_mae": row.get("line_mae", ""),
                "interpretation": (
                    "Best measured safety trade-off in current artifacts"
                    if rank == 1
                    else "Unsafe approval baseline due false-safe risk"
                    if fs >= 0.95
                    else "Research-useful but still below final deployment target"
                    if fs > 0.01 or vr < 0.99
                    else "Meets final safety gate"
                ),
                "status": row.get("status", ""),
            }
        )
    return out


def collect_opf_rows(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = PROJECT_ROOT / "data/digital_twin_outputs/_canary/opf_ac_ev_socp_trafo_guard_filtered_100"
    schedule = base / "opf_ac_schedule_labels.parquet"
    rows: list[dict[str, Any]] = []
    if schedule.exists():
        try:
            import pandas as pd  # type: ignore

            df = pd.read_parquet(schedule)
            selected = []
            for status in ["solved", "post_pf_infeasible", "relaxation_failed_validation"]:
                sub = df[df["solver_status_detail"].astype(str) == status]
                if not sub.empty:
                    selected.append(sub.head(2))
            if selected:
                out = pd.concat(selected, ignore_index=True).head(8)
            else:
                out = df.head(8)
            for _, row in out.iterrows():
                rows.append(
                    {
                        "case_id": str(row.get("scenario_family", ""))[:34],
                        "pre_class": row.get("pre_control_primary_class_canonical", ""),
                        "post_class": row.get("post_control_primary_class_canonical", ""),
                        "pre_feasible": "yes" if row.get("pre_control_primary_class_canonical", "") == "SAFE" else "no/caution",
                        "post_feasible": "yes" if bool(row.get("valid_for_regression", False)) else "no",
                        "served_kwh": fmt(row.get("total_served_ev_kwh"), 2),
                        "unserved_kwh": fmt(row.get("total_unserved_ev_kwh"), 4),
                        "solver_status": row.get("solver_status_detail", ""),
                        "valid_training": bool(row.get("valid_for_regression", False)),
                        "status": status_ok("measured_canary"),
                    }
                )
            trace.append({"claim_or_table": "opf_repair_table", "source_path": rel(schedule), "status": "measured_canary"})
        except Exception as exc:
            rows.append(
                {
                    "case_id": "opf_canary_reader",
                    "pre_class": "not available",
                    "post_class": "not available",
                    "pre_feasible": "not available",
                    "post_feasible": "not available",
                    "served_kwh": "",
                    "unserved_kwh": "",
                    "solver_status": f"parquet read failed: {exc}",
                    "valid_training": "",
                    "status": status_ok("interrupted_partial"),
                }
            )
    if not rows:
        report = read_json(base / "opf_ac_report.json")
        rows.append(
            {
                "case_id": "aggregate_canary",
                "pre_class": "mixed",
                "post_class": json.dumps(report.get("post_class_distribution", {})),
                "pre_feasible": "mixed",
                "post_feasible": f"{report.get('valid_for_regression_count', 0)}/{report.get('row_count', 0)}",
                "served_kwh": "",
                "unserved_kwh": "",
                "solver_status": json.dumps(report.get("status_distribution", {})),
                "valid_training": "",
                "status": status_ok("measured_canary"),
            }
        )
        trace.append({"claim_or_table": "opf_repair_table_aggregate", "source_path": rel(base / "opf_ac_report.json"), "status": "measured_canary"})
    rows.append(
        {
            "case_id": "final_full_fleet_acceptance",
            "pre_class": "SAFE/NEAR/VIOLATION",
            "post_class": "SAFE or justified rejection",
            "pre_feasible": "mixed",
            "post_feasible": ">=50% training-valid labels",
            "served_kwh": "reported",
            "unserved_kwh": "reported",
            "solver_status": "solved or explicit rejection taxonomy",
            "valid_training": "contract-gated",
            "status": status_ok("acceptance_target"),
        }
    )
    return rows


def collect_artifact_ledger() -> list[dict[str, Any]]:
    patterns = [
        "docs/obsidian/smart_grid_ev_load_integration_rebuild/*.md",
        "notebooks/2*.ipynb",
        "notebooks/3*.ipynb",
        "data/digital_twin_outputs/training_datasets/**/*.json",
        "data/digital_twin_outputs/training_datasets/**/*.csv",
        "data/digital_twin_outputs/surrogate_outputs/**/*.json",
        "data/digital_twin_outputs/surrogate_outputs/**/*.csv",
        "data/digital_twin_outputs/surrogate_outputs/**/*.md",
        "data/digital_twin_outputs/_canary/**/*.json",
        "data/digital_twin_outputs/_canary/**/*.csv",
        "data/digital_twin_outputs/_canary/**/*.md",
        "implementation_root/advisory_service/*.py",
        "tests/test_advisory_service_*.py",
    ]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(PROJECT_ROOT.glob(pattern))
    unique = sorted(set(files), key=lambda p: (str(p.parent), p.name))
    rows: list[dict[str, Any]] = []
    for p in unique[:350]:
        if not p.is_file():
            continue
        kind = "doc"
        if "surrogate_outputs" in p.as_posix():
            kind = "model_artifact"
        elif "training_datasets" in p.as_posix():
            kind = "dataset_manifest"
        elif "_canary" in p.as_posix():
            kind = "opf_or_smoke_artifact"
        elif "advisory_service" in p.as_posix():
            kind = "runtime_code"
        elif "tests" in p.as_posix():
            kind = "test_code"
        rows.append(
            {
                "path": rel(p),
                "kind": kind,
                "kb": f"{p.stat().st_size / 1024:.1f}",
                "modified": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "sha256_12": sha256_file(p)[:12],
            }
        )
    return rows


def collect_opf_progression(trace: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect OPF canary progression, scenario-level status, objective summaries, and worker smoke rows."""
    progression: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    objective_rows: list[dict[str, Any]] = []
    worker_rows: list[dict[str, Any]] = []

    for report_path in sorted((PROJECT_ROOT / "data/digital_twin_outputs/_canary").glob("opf_ac_ev*/opf_ac_report.json")):
        report = read_json(report_path)
        row_count = safe_float(report.get("row_count")) or 0
        valid = safe_float(report.get("valid_for_regression_count")) or 0
        valid_rate = 100.0 * valid / row_count if row_count else 0.0
        status_dist = report.get("status_distribution", {})
        name = report_path.parent.name
        progression.append(
            {
                "run": name,
                "rows": int(row_count),
                "valid": int(valid),
                "valid_rate": f"{valid_rate:.1f}\\%",
                "status_distribution": compact_counts(status_dist, max_items=4),
                "post_classes": compact_counts(report.get("post_class_distribution", {}), max_items=4),
                "runtime_sec": fmt(report.get("runtime_seconds"), 1),
                "interpretation": (
                    "Contract/failure-audit stage: no SOCP labels accepted yet."
                    if valid == 0
                    else "Filtered Kaggle-readiness candidate; above 50% valid labels."
                    if valid_rate >= 50
                    else "Diagnostic stage; improved but not yet worker-ready."
                ),
                "status": "measured_canary",
            }
        )
        trace.append({"claim_or_table": "opf_canary_progression", "source_path": rel(report_path), "status": "measured_canary"})

    base = PROJECT_ROOT / "data/digital_twin_outputs/_canary/opf_ac_ev_socp_trafo_guard_filtered_100"
    try:
        import pandas as pd  # type: ignore

        schedule = pd.read_parquet(base / "opf_ac_schedule_labels.parquet")
        solver = pd.read_parquet(base / "opf_ac_solver_status.parquet")
        pd.read_parquet(base / "opf_ac_objective_labels.parquet")
        merged = solver.merge(
            schedule[
                [
                    "scenario_id",
                    "post_control_primary_class_canonical",
                    "total_original_ev_kwh",
                    "total_served_ev_kwh",
                    "total_unserved_ev_kwh",
                    "energy_conservation_error_kwh",
                    "post_control_max_line_loading_percent",
                    "post_control_max_trafo_loading_percent",
                ]
            ],
            on="scenario_id",
            how="left",
        )
        for _, r in merged.iterrows():
            scenario_rows.append(
                {
                    "area": str(r.get("secondary_area_id", "")).split(":")[-1],
                    "family": str(r.get("scenario_family", ""))[:32],
                    "status_detail": r.get("solver_status_detail", ""),
                    "post_class": r.get("post_control_primary_class_canonical", ""),
                    "valid": bool(r.get("valid_for_regression", False)),
                    "runtime_sec": fmt(r.get("runtime_seconds"), 1),
                    "termination": r.get("solver_termination_status", ""),
                    "socp_max_slack": fmt(r.get("socp_max_slack"), 6),
                    "served_kwh": fmt(r.get("total_served_ev_kwh"), 2),
                    "unserved_kwh": fmt(r.get("total_unserved_ev_kwh"), 4),
                    "status": "measured_canary",
                }
            )
        trace.append({"claim_or_table": "opf_scenario_status_detail", "source_path": rel(base / "opf_ac_solver_status.parquet"), "status": "measured_canary"})

        valid_schedule = schedule[schedule["valid_for_regression"].astype(bool)] if "valid_for_regression" in schedule else schedule.iloc[0:0]
        valid_solver = solver[solver["valid_for_regression"].astype(bool)] if "valid_for_regression" in solver else solver.iloc[0:0]
        max_energy_error = schedule["energy_conservation_error_kwh"].abs().max() if "energy_conservation_error_kwh" in schedule else None
        objective_rows.extend(
            [
                {
                    "metric": "Scenario rows in filtered canary",
                    "value": len(schedule),
                    "interpretation": "Engineering batch after topology/controllability filtering.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Training-valid OPF rows",
                    "value": f"{len(valid_schedule)}/{len(schedule)} ({fmt_pct(len(valid_schedule), len(schedule))})",
                    "interpretation": "Rows passing SOCP tightness, energy accounting, and post-AC-PF validation.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Median runtime per scenario",
                    "value": fmt(valid_solver["runtime_seconds"].median() if not valid_solver.empty and "runtime_seconds" in valid_solver else ""),
                    "interpretation": "Used to size CPU/Kaggle worker batches.",
                    "status": "measured_canary",
                },
                {
                    "metric": "P95 runtime per scenario",
                    "value": fmt(valid_solver["runtime_seconds"].quantile(0.95) if not valid_solver.empty and "runtime_seconds" in valid_solver else ""),
                    "interpretation": "Worst-case scheduling budget for 12-hour worker sessions.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Max SOCP slack",
                    "value": fmt(schedule["socp_max_slack"].max() if "socp_max_slack" in schedule else "", 6),
                    "interpretation": "Tightness indicator for accepted radial branch-flow relaxation labels.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Max energy conservation error",
                    "value": fmt(max_energy_error, 6),
                    "interpretation": "Must remain below the 1e-3 kWh acceptance tolerance.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Total terminal-time rows",
                    "value": len(pd.read_parquet(base / "opf_ac_terminal_labels.parquet")),
                    "interpretation": "Terminal-level schedule labels produced by the all48 contract.",
                    "status": "measured_canary",
                },
                {
                    "metric": "Total timestep constraint rows",
                    "value": len(pd.read_parquet(base / "opf_ac_constraint_labels.parquet")),
                    "interpretation": "Per-scenario, per-timestep post-control feasibility labels.",
                    "status": "measured_canary",
                },
            ]
        )
        trace.append({"claim_or_table": "opf_objective_and_contract_summary", "source_path": rel(base / "opf_ac_schedule_labels.parquet"), "status": "measured_canary"})
    except Exception as exc:
        objective_rows.append(
            {
                "metric": "OPF canary parquet processing",
                "value": "failed",
                "interpretation": f"Could not read OPF parquet artifacts: {exc}",
                "status": "interrupted_partial",
            }
        )

    for summary_path in sorted((PROJECT_ROOT / "data/digital_twin_outputs/_canary").glob("opf_ac_ev*_worker*/**/*summary*.json")):
        summary = read_json(summary_path)
        reports = summary.get("reports", [])
        valid = sum((safe_float(r.get("valid_for_regression_count")) or 0) for r in reports if isinstance(r, dict))
        rows = sum((safe_float(r.get("row_count")) or 0) for r in reports if isinstance(r, dict))
        worker_rows.append(
            {
                "worker_id": summary.get("worker_id", ""),
                "selected_roots": summary.get("selected_root_count", ""),
                "processed_roots": summary.get("processed_root_count", ""),
                "rows": int(rows),
                "valid_rows": int(valid),
                "valid_rate": fmt_pct(valid, rows),
                "runtime_sec": fmt(summary.get("runtime_seconds"), 1),
                "output_zip": Path(str(summary.get("output_zip", ""))).name,
                "status": "measured_canary",
            }
        )
        trace.append({"claim_or_table": "opf_worker_smoke_summary", "source_path": rel(summary_path), "status": "measured_canary"})

    return progression, scenario_rows, objective_rows, worker_rows


def decision_register() -> list[dict[str, str]]:
    return [
        {
            "decision": "Use pandapower-backed AC-PF labels as physical supervision",
            "choice": "PF labels are generated by the solver pipeline and never used as runtime inputs",
            "reason": "The surrogate should learn from solved physics while avoiding target leakage",
            "module": "solver PF labeler; Notebook 30; Notebook 36",
            "source": "Thurner et al. pandapower; Zimmerman et al. MATPOWER",
            "risk": "Leakage would create inflated accuracy and unsafe deployment",
            "validation": "feature leakage tests and runtime snapshot label rejection",
        },
        {
            "decision": "Separate classification policy from OPF hard constraints",
            "choice": "class_policy handles SAFE/NEAR/VIOLATION; opf_constraint_policy handles voltage/thermal feasibility",
            "reason": "Operational warnings and optimization constraints are not the same mathematical object",
            "module": "class_policy; opf_ac_ev contract",
            "source": "EN 50160 voltage practice; MATPOWER OPF formulation",
            "risk": "Conflating warning thresholds with hard feasibility can reject useful schedules or approve unsafe ones",
            "validation": "policy tests, OPF contract fields, post-PF validation",
        },
        {
            "decision": "Use radial branch-flow SOCP for scalable all48 OPF labels",
            "choice": "CVXPY/Clarabel SOCP relaxation with nonlinear AC-PF validation",
            "reason": "Full nonlinear all48 AC OPF is too slow and nonconvex for fleet-scale labeling",
            "module": "opf_ac_ev runner",
            "source": "Farivar-Low branch-flow SOCP; Gan-Low exactness caveats",
            "risk": "Relaxation may be loose under voltage/current bounds",
            "validation": "socp slack, exactness status, post-PF feasibility",
        },
        {
            "decision": "Preserve OPF failures as auditable labels",
            "choice": "Use solver_status_detail taxonomy instead of collapsing failures into invalid_reason",
            "reason": "Infeasibility, topology mismatch, and validation failure mean different things scientifically",
            "module": "opf_ac_ev contract",
            "source": "OPF solver-backed label practice; Guha et al. OPF ML caution",
            "risk": "Training on mixed failure causes would corrupt downstream policy learning",
            "validation": "status taxonomy tests and canary status distributions",
        },
        {
            "decision": "Use all48 temporal sequences for the final surrogate",
            "choice": "A sequence is one 48-step schedule/response, not a single row",
            "reason": "EV coordination is time-coupled and operational schedules span the day",
            "module": "Notebook 36; temporal_dataset",
            "source": "Spatio-temporal GNN literature: DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN",
            "risk": "Static snapshots miss schedule shifting and horizon-wise stress",
            "validation": "temporal completeness checks and area-held-out splits",
        },
        {
            "decision": "Use false-safe rate as a first-class metric",
            "choice": "Report false-safe alongside macro F1, near F1, and violation recall",
            "reason": "Approving an unsafe schedule is worse than issuing a cautious warning",
            "module": "temporal_metrics; model cards",
            "source": "Safety-critical classifier evaluation practice",
            "risk": "Accuracy can be high while violation recall is zero",
            "validation": "model comparison table and safety gate",
        },
        {
            "decision": "Use conformal/UQ gates before confident OK",
            "choice": "Uncertainty blocks OK and routes to CAUTIOUS/REJECT/escalation",
            "reason": "Prediction intervals communicate residual risk around voltage/loading outputs",
            "module": "advisory_service.uq_ood",
            "source": "Shafer and Vovk conformal prediction",
            "risk": "Point estimates alone hide unsafe uncertainty near constraints",
            "validation": "UQ gate tests and projected calibration table",
        },
        {
            "decision": "Use OOD support checks",
            "choice": "High EV concentration and topology outside support trigger OOD flags",
            "reason": "A model should not approve schedules far outside its training distribution",
            "module": "advisory_service.uq_ood",
            "source": "Hendrycks-Gimpel OOD baseline; OOD survey literature",
            "risk": "Out-of-support schedules receive unjustified confidence",
            "validation": "OOD table and policy tests",
        },
        {
            "decision": "Use FastAPI and Pydantic for the runtime API",
            "choice": "Typed 48-step request/response schemas with OpenAPI-compatible endpoints",
            "reason": "The EV-side and operator dashboard need strict, auditable contracts",
            "module": "implementation_root/advisory_service",
            "source": "FastAPI and Pydantic official documentation",
            "risk": "Loose JSON shape causes integration drift",
            "validation": "schema and API tests",
        },
        {
            "decision": "Keep EV-side RL separate behind APIs",
            "choice": "Grid side returns constraints/counter-offers; EV side trains MaskablePPO separately",
            "reason": "Grid physics and customer behavior optimization have different ownership and data needs",
            "module": "EV-side integration docs and client",
            "source": "Network-aware EV charging literature and Gymnasium/SB3 tooling",
            "risk": "A monolithic optimizer would overclaim user-behavior authority",
            "validation": "EV-side client tests and API boundary examples",
        },
        {
            "decision": "Use OWASP-style API security posture",
            "choice": "API key middleware, request-size guard, audit ids, and no local path leakage",
            "reason": "Runtime advisory outputs should be auditable and not expose host internals",
            "module": "advisory_service.security; audit_log",
            "source": "OWASP API Security and logging guidance",
            "risk": "Operational logs become non-reproducible or leak sensitive internals",
            "validation": "security and queue/audit tests",
        },
        {
            "decision": "Use external distributed CPU sessions for label generation",
            "choice": "Shard independent PF/OPF labeling workers by source ZIP/root/worker id",
            "reason": "PF/OPF labeling is CPU-bound and parallel by scenario/root",
            "module": "worker bundles; simulation_jobs",
            "source": "Embarrassingly parallel simulation workflow practice",
            "risk": "Local-only labeling blocks project progress and creates incomplete coverage",
            "validation": "worker manifests, partial uploads, completed_scenarios.json",
        },
    ]


def make_trace(trace: list[dict[str, Any]], extra: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    trace.extend(extra)
    return trace


def collect_june24_release_tables(trace: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Current-state documentation release tables added after the June 19 cutoff."""
    docs_root = PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild"
    evside_path = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_evside_closed_loop_readiness_2026_06_24.json"
    deployment_path = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_deployment_view_report.json"
    sessions_path = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_station_session_ledger_report.json"
    fallback_path = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_opf_fallback_validation.json"

    evside = read_json(evside_path)
    deployment = read_json(deployment_path)
    sessions = read_json(sessions_path)
    fallback = read_json(fallback_path)
    coverage = evside.get("scenario_coverage", {})
    topline = evside.get("topline_counts", {})
    crosswalk = evside.get("crosswalk", {})

    def fmt_count(value: Any) -> str:
        if value in ("", None):
            return ""
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    deployment_modes = [
        {
            "mode": "presentation",
            "scope": f"{deployment.get('deployment_region_count', 663)} areas / {deployment.get('deployment_scenario_count', 716)} scenarios",
            "benefit": "Current public demo boundary at geas.live.",
            "implication": f"{deployment.get('deployment_gib', 0.518)} GiB static dashboard payload; OPF worker stays stopped by default.",
            "claim_state": "implemented_with_caveat",
        },
        {
            "mode": "live-advisory-ready",
            "scope": "about 609 exact runtime scenarios",
            "benefit": "Smallest model-backed runtime surface.",
            "implication": "Drops OPF-only bridge examples and broader class coverage.",
            "claim_state": "planned",
        },
        {
            "mode": "class-balanced-presentation",
            "scope": "about 892 areas / 1,544 scenarios",
            "benefit": "Adds violation/class diversity for demos.",
            "implication": "Larger payload and more browser work.",
            "claim_state": "planned",
        },
        {
            "mode": "dashboard-primary",
            "scope": "about 892 areas / 12,488 EV-equipped scenarios",
            "benefit": "Broad support-backed PF chart evidence.",
            "implication": "Too large for the current 8 GB presentation host.",
            "claim_state": "planned",
        },
        {
            "mode": "ev-only",
            "scope": "2,728 areas / 38,192 records",
            "benefit": "All EV-positive research coverage.",
            "implication": "Retains most of the original loading problem.",
            "claim_state": "planned",
        },
    ]

    scenario_order = [
        ("all_policy_records", "Full policy inventory; not all deployment-ready."),
        ("ev_equipped_records", "Broad EV-positive research coverage."),
        ("dashboard_primary", "Dashboard-primary support surface; includes non-EV rows."),
        ("dashboard_primary_ev_equipped", "Best broad dashboard EV subset."),
        ("pf_chart_ready", "PF chart-ready support-backed subset."),
        ("pf_chart_ready_ev_equipped", "Best PF-chart EV subset."),
        ("live_advisory_ready", "Current full live-advisory-ready count."),
        ("live_advisory_ready_ev_equipped", "Safest current online EV-side closed-loop subset."),
        ("opf_bridge_candidate", "Bridge-evidence candidates, not station-level approvals."),
        ("opf_bridge_candidate_ev_equipped", "EV-equipped OPF bridge subset."),
        ("summary_research_only_ev_equipped", "Representation analysis only, not live physics."),
    ]
    evside_scenarios = []
    for key, use in scenario_order:
        item = coverage.get(key, {})
        evside_scenarios.append(
            {
                "subset": key,
                "scenarios": fmt_count(item.get("scenarios", "")),
                "areas": fmt_count(item.get("areas", "")),
                "families": fmt_count(item.get("families", "")),
                "use": use,
            }
        )

    current_gap_matrix = [
        {
            "area": "Public deployment",
            "current_state": f"geas.live presentation deployment is documented with {deployment.get('deployment_region_count', 663)} regions and {deployment.get('deployment_scenario_count', 716)} scenarios.",
            "claim_state": "implemented_with_caveat",
            "source": rel(deployment_path),
        },
        {
            "area": "PF restore",
            "current_state": "Support-backed selected scenarios can replay PF charts; empirical/planned rows remain unavailable by design.",
            "claim_state": "implemented_with_caveat",
            "source": rel(docs_root / "FINAL_TWIN_PF_RESTORE_AUDIT_2026_06_20.md"),
        },
        {
            "area": "EV-company intake",
            "current_state": "48-step schedule JSON intake exists and smoke-tested CAUTIOUS with persisted audit.",
            "claim_state": "implemented",
            "source": rel(docs_root / "FINAL_TWIN_LIVE_PERFORMANCE_AND_EV_SCHEDULE_INTAKE_2026_06_20.md"),
        },
        {
            "area": "PF surrogate",
            "current_state": "EdgeTemporalPFNet is custom and provisional; false-safe rate is about 0.301.",
            "claim_state": "provisional",
            "source": rel(docs_root / "FINAL_PF_OPF_MODEL_EVIDENCE_PACKAGE_REPORT_2026_06_21.md"),
        },
        {
            "area": "Exact OPF fallback OK",
            "current_state": f"{fallback.get('passed_case_count', 46)} cached overlay artifacts passed validation, but no accepted exact proposal-hash fallback OK case is proven.",
            "claim_state": "unknown_not_proven",
            "source": rel(fallback_path),
        },
        {
            "area": "Station session ledger",
            "current_state": f"{sessions.get('eligible_ledger_row_count', 0)} proven observed per-car station-session rows.",
            "claim_state": "unknown_not_proven",
            "source": rel(sessions_path),
        },
        {
            "area": "EV-side action mapping",
            "current_state": f"{crosswalk.get('mapped_rows', 4)} of {topline.get('action_count', 73)} actions mapped; {topline.get('unmatched_action_count', 69)} unmatched.",
            "claim_state": "provisional",
            "source": rel(evside_path),
        },
    ]

    future_roadmap = [
        {"track": "model", "next_work": "Run uncapped PF evaluation, independent calibration, OOD benchmark, ablations, and final approval gate."},
        {"track": "data", "next_work": "Expand deterministic EV-side station mapping and create a proven observed station-session ledger."},
        {"track": "deployment", "next_work": "Move support API to production WSGI, keep OPF worker off by default on 8 GB hosts, and live-verify geas.live per release."},
        {"track": "dashboard", "next_work": "Keep deployment view curated; expose broader PF data only through on-demand support APIs."},
        {"track": "EV-side", "next_work": "Train from replay first, then runtime HTTP smoke on 635 EV-equipped live-advisory-ready scenarios."},
        {"track": "solver fallback", "next_work": "Publish exact proposal-hash OPF/AC-PF success cases before claiming physics fallback approvals."},
    ]

    latest_sources = [
        {
            "source": "FINAL_TWIN_LIVE_PERFORMANCE_AND_EV_SCHEDULE_INTAKE_2026_06_20.md",
            "evidence_date": "2026-06-20",
            "used_for": "geas.live deployment, RAM strategy, EV-company intake",
            "claim_state": "implemented_with_caveat",
        },
        {
            "source": "FINAL_TWIN_PF_RESTORE_AUDIT_2026_06_20.md",
            "evidence_date": "2026-06-20",
            "used_for": "PF replay restore, Caddy route, auth/PQ production hotfix",
            "claim_state": "implemented_with_caveat",
        },
        {
            "source": "FINAL_AI_MODEL_VALIDITY_AND_Q1_EVIDENCE_REPORT_2026_06_20.md",
            "evidence_date": "2026-06-20",
            "used_for": "task definitions, PF/OPF metric boundaries, Q1 evidence gap",
            "claim_state": "provisional",
        },
        {
            "source": "FINAL_PF_OPF_MODEL_EVIDENCE_PACKAGE_REPORT_2026_06_21.md",
            "evidence_date": "2026-06-21",
            "used_for": "model evidence package, notebook lineage, model cards",
            "claim_state": "provisional",
        },
        {
            "source": "FINAL_TWIN_EVSIDE_CLOSED_LOOP_RL_READINESS_AND_API_HANDOFF_2026_06_24.md",
            "evidence_date": "2026-06-24",
            "used_for": "EV-side readiness, scenario subset counts, API handoff",
            "claim_state": "provisional",
        },
    ]

    trace.extend(
        [
            {"claim_or_table": "june24_deployment_modes", "source_path": rel(deployment_path), "status": "implemented_with_caveat"},
            {"claim_or_table": "june24_evside_scenario_usability", "source_path": rel(evside_path), "status": "provisional"},
            {"claim_or_table": "june24_current_gap_matrix", "source_path": rel(docs_root / "FINAL_TWIN_EVSIDE_CLOSED_LOOP_RL_READINESS_AND_API_HANDOFF_2026_06_24.md"), "status": "provisional"},
            {"claim_or_table": "june24_latest_sources", "source_path": rel(docs_root), "status": "implemented_with_caveat"},
        ]
    )
    return {
        "june24_deployment_modes": deployment_modes,
        "june24_evside_scenarios": evside_scenarios,
        "june24_current_gap_matrix": current_gap_matrix,
        "june24_future_roadmap": future_roadmap,
        "june24_latest_sources": latest_sources,
    }


def build_tables(context: dict[str, Any], trace: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    git_commit, git_state = git_snapshot()
    pointer = PROJECT_ROOT / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/latest_balanced_training_dataset.json"
    pointer_json = read_json(pointer)
    report_path = PROJECT_ROOT / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/20260603T_strict_primary_20942/balanced_dataset_report.json"
    dataset_report = read_json(report_path)
    model_manifest = latest_matching("data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/runs/*/model_output_manifest.json")
    opf_report = PROJECT_ROOT / "data/digital_twin_outputs/_canary/opf_ac_ev_socp_trafo_guard_filtered_100/opf_ac_report.json"

    reproducibility = [
        {"item": "data version", "value": dataset_report.get("dataset_name", "v3_empirical_balanced_plus_older_v3"), "status": "measured", "source": rel(report_path)},
        {"item": "model version", "value": model_manifest.parent.name if model_manifest else "not yet promoted", "status": "measured" if model_manifest else "projected_final", "source": rel(model_manifest) if model_manifest else "model promotion pending"},
        {"item": "OPF version", "value": read_json(opf_report).get("contract_version", "opf_ac_ev_all48_v1_2026_06_11"), "status": "measured_canary", "source": rel(opf_report)},
        {"item": "API version", "value": "advisory_service v1 endpoints", "status": "measured", "source": "implementation_root/advisory_service"},
        {"item": "Docker image/version", "value": "projected final docker-compose.advisory image", "status": "projected_final", "source": "docker-compose.advisory.yml"},
        {"item": "date/time of report run", "value": context["generated_at"], "status": "measured", "source": "scripts/build_final_latex_report.py"},
        {"item": "active balanced dataset pointer", "value": rel(pointer), "status": "measured", "source": rel(pointer)},
        {"item": "active model manifest path", "value": rel(model_manifest) if model_manifest else "not yet promoted", "status": "measured" if model_manifest else "projected_final", "source": rel(model_manifest) if model_manifest else "model promotion pending"},
        {"item": "active OPF label contract", "value": "opf_ac_ev_all48_v1_2026_06_11", "status": "measured_canary", "source": rel(opf_report)},
        {"item": "git commit", "value": f"{git_commit} ({git_state})", "status": "measured", "source": "git rev-parse/status"},
    ]

    dataset_summary = [
        {"metric": "static rows", "value": dataset_report.get("static_rows", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "temporal sequences", "value": dataset_report.get("temporal_sequences", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "classification pool rows", "value": dataset_report.get("classification_manifest_rows", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "target per primary class", "value": dataset_report.get("target_per_primary_class", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "static balance", "value": json.dumps(dataset_report.get("static_bucket_counts", {})), "status": "measured", "source": rel(report_path)},
        {"metric": "temporal balance", "value": json.dumps(dataset_report.get("temporal_bucket_counts", {})), "status": "measured", "source": rel(report_path)},
        {"metric": "accepted for Notebook 30", "value": dataset_report.get("accepted_for_notebook30", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "accepted for Notebook 36", "value": dataset_report.get("accepted_for_notebook36", ""), "status": "measured", "source": rel(report_path)},
        {"metric": "active pointer accepted dataset", "value": pointer_json.get("dataset_root", pointer_json.get("accepted_dataset_root", "")), "status": "measured", "source": rel(pointer)},
    ]
    dataset_analysis = collect_dataset_analysis(trace)
    manifest_analysis = collect_manifest_distributions(trace)

    uq = [
        {"method": "Conformal residual PI for voltage", "nominal": "0.90", "empirical": "0.90-0.95 target", "width": "reported per model", "undercoverage": "<=0.10", "escalation": "calibration dependent", "status": "acceptance_target"},
        {"method": "Conformal residual PI for loading", "nominal": "0.90", "empirical": "0.88-0.95 target", "width": "reported per model", "undercoverage": "<=0.12", "escalation": "calibration dependent", "status": "acceptance_target"},
        {"method": "Runtime fallback uncertainty gate", "nominal": "policy threshold", "empirical": "not yet fully calibrated", "width": "not applicable", "undercoverage": "not yet promoted", "escalation": "blocks confident OK", "status": "projected_final"},
    ]
    ood = [
        {"group": "High EV / public EV concentration", "trigger": "EV kW, charger count, or public-EV topology exceeds training support", "expected_action": "CAUTIOUS or REJECT; route to solver if severe", "measured_or_target": "acceptance target", "status": "acceptance_target"},
        {"group": "Topology/area family outside training support", "trigger": "graph size, feeder depth, transformer/edge statistics outside training support", "expected_action": "CAUTIOUS/REJECT and no confident OK", "measured_or_target": "acceptance target", "status": "acceptance_target"},
        {"group": "Extreme thermal stress", "trigger": "predicted or minimal-physics loading near hard limit", "expected_action": "Reject or require OPF repair/post-PF validation", "measured_or_target": "projected final", "status": "projected_final"},
    ]

    opf_rows = collect_opf_rows(trace)
    model_rows = collect_model_metrics(trace)
    history_rows, history_summary = collect_temporal_history(trace)
    model_ranking = collect_model_ranking(model_rows)
    opf_canary_progression, opf_scenario_status, opf_objective_summary, worker_rows = collect_opf_progression(trace)
    decisions = decision_register()
    artifact_rows = collect_artifact_ledger()
    june24_tables = collect_june24_release_tables(trace)

    trace.extend(
        [
            {"claim_or_table": "reproducibility_snapshot", "source_path": rel(report_path), "status": "measured"},
            {"claim_or_table": "dataset_summary", "source_path": rel(report_path), "status": "measured"},
            {"claim_or_table": "uq_calibration_targets", "source_path": "runtime policy and final acceptance target", "status": "acceptance_target"},
            {"claim_or_table": "ood_groups", "source_path": "runtime policy and final acceptance target", "status": "acceptance_target"},
            {"claim_or_table": "decision_register", "source_path": "docs 18, 37, 38, 47, 49, 50, 51", "status": "measured"},
        ]
    )
    return {
        "reproducibility": reproducibility,
        "dataset_summary": dataset_summary,
        "data_quality": dataset_analysis["data_quality"],
        "class_balance": dataset_analysis["class_balance"],
        "subclass_distribution": dataset_analysis["subclass_distribution"],
        "source_selection": dataset_analysis["source_selection"],
        "cache_reuse": dataset_analysis["cache_reuse"],
        "recovery_worker_summary": dataset_analysis["recovery_worker_summary"],
        "scenario_family_distribution": manifest_analysis["scenario_family_distribution"],
        "split_class_distribution": manifest_analysis["split_class_distribution"],
        "source_group_distribution": manifest_analysis["source_group_distribution"],
        "root_coverage_ledger": manifest_analysis["root_coverage_ledger"],
        "area_coverage_ledger": manifest_analysis["area_coverage_ledger"],
        "static_schema_distribution": manifest_analysis["static_schema_distribution"],
        "model_metrics": model_rows,
        "model_ranking": model_ranking,
        "temporal_history_summary": history_summary,
        "temporal_epoch_history": history_rows,
        "uq": uq,
        "ood": ood,
        "opf": opf_rows,
        "opf_canary_progression": opf_canary_progression,
        "opf_scenario_status": opf_scenario_status,
        "opf_objective_summary": opf_objective_summary,
        "opf_worker_summary": worker_rows,
        "decisions": decisions,
        "artifacts": artifact_rows,
        **june24_tables,
    }


def write_diagrams() -> None:
    diagrams = {
        "offline_labeling.puml": """@startuml
title Offline Training and Labeling Workflow
actor Researcher
rectangle "Scenario Factory" as SF
rectangle "AC-PF Labeler" as PF
rectangle "OPF AC-EV Labeler" as OPF
database "Data Lake" as DL
rectangle "Notebook 30 Static Training" as N30
rectangle "Notebook 36 Temporal Training" as N36
Researcher --> SF : configure balanced V3 all48 campaign
SF --> PF : scenario_manifest + injection_timeseries
PF --> DL : node/edge/graph PF labels
SF --> OPF : selected all48 EV schedules
OPF --> DL : OPF overlays + post AC-PF validation
DL --> N30 : static graph cache
DL --> N36 : temporal sequence cache
N30 --> DL : checkpoints + metrics
N36 --> DL : checkpoints + metrics
@enduml
""",
        "runtime_advisory_architecture.puml": """@startuml
title Runtime Grid EV Advisory Architecture
actor "EV Aggregator" as EV
actor "Grid Operator" as GO
rectangle "FastAPI Advisory Service" as API
rectangle "Snapshot Store" as SS
rectangle "Feature Builder" as FB
rectangle "Surrogate Adapter" as SA
rectangle "UQ/OOD/Physics Gates" as Gates
rectangle "Counter-Offer Engine" as CO
database "Audit Store" as Audit
EV --> API : 48-step schedule proposal
API --> SS : resolve grid snapshot
API --> FB : build fixed-width tensors
FB --> SA : model-ready features
SA --> Gates : predictions + uncertainty
Gates --> CO : constraints if not OK
Gates --> API : OK / CAUTIOUS / REJECT
CO --> API : advisory envelope
API --> Audit : request, response, gates
GO --> API : monitoring and audit queries
@enduml
""",
        "opf_repair_loop.puml": """@startuml
title OPF Repair and Post-AC-PF Validation Loop
start
:Receive stressed all48 EV schedule;
:Check topology and controllable EV availability;
if (SOCP formulation applicable?) then (yes)
  :Solve radial branch-flow SOCP relaxation;
  :Compute SOCP slack and energy accounting;
  :Run nonlinear AC-PF on optimized schedule;
  if (AC-PF feasible and slack tight?) then (yes)
    :Write valid regression/policy labels;
  else (no)
    :Write diagnostic rejection status;
  endif
else (no)
  :Write formulation_not_applicable status;
endif
:Persist partial outputs and completed_scenarios;
stop
@enduml
""",
        "uq_ood_policy.mmd": """flowchart TD
    A[Schedule proposal] --> B[Surrogate prediction]
    B --> C[Uncertainty gate]
    B --> D[OOD support gate]
    B --> E[Minimal physics gate]
    C --> F{Any severe gate?}
    D --> F
    E --> F
    F -- No --> G[OK if model accepted and margins pass]
    F -- Caution --> H[CAUTIOUS with constraints]
    F -- Severe --> I[REJECT or solver escalation]
    H --> J[Counter-offer envelope]
    I --> K[Audit and reason codes]
""",
        "temporal_training.mmd": """flowchart LR
    A[V3 balanced roots] --> B[Temporal manifest]
    B --> C[Area-held-out splits]
    C --> D[Sequence cache: x node, edge, injection summary]
    D --> E[Baselines]
    D --> F[Temporal GNNs]
    F --> G[Metrics: MAE, macro F1, false-safe]
    E --> G
    G --> H[Model card and manifest]
""",
        "deployment_versioning.mmd": """flowchart TD
    A[Data version] --> F[Reproducibility snapshot]
    B[Model checkpoint] --> F
    C[OPF contract] --> F
    D[API schema] --> F
    E[Docker image] --> F
    F --> G[Runtime deployment]
    G --> H[Audit and monitoring]
""",
        "ev_side_boundary.mmd": """flowchart LR
    A[EV-side RL / MaskablePPO] --> B[Schedule proposal]
    B --> C[Grid Advisory API]
    C --> D[Verdict + constraints + counter-offer]
    D --> A
    C --> E[Grid operator dashboard]
    C --> F[Audit log]
""",
        "scenario_contract.mmd": """flowchart TD
    A[Topology + base load + EV sessions] --> B[Scenario Factory]
    B --> C[scenario_manifest]
    B --> D[injection_timeseries]
    C --> E[AC-PF labels]
    D --> E
    E --> F[canonical class policy]
    C --> G[OPF candidate selection]
    D --> G
    G --> H[OPF AC-EV overlays]
""",
    }
    for name, body in diagrams.items():
        target = FIG_PLANTUML / name if name.endswith(".puml") else FIG_MERMAID / name
        write_text(target, body)


def render_flow_figure(filename: str, title: str, nodes: list[tuple[float, float, str, str]], edges: list[tuple[int, int]]) -> None:
    """Render a clean PDF workflow diagram without requiring external PlantUML/Mermaid binaries."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.patches import FancyBboxPatch
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(11.0, 6.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    palette = {
        "data": "#2E86AB",
        "solver": "#C97B27",
        "model": "#5FAD56",
        "runtime": "#6C5B7B",
        "gate": "#C44D58",
        "audit": "#4A5568",
        "actor": "#2F855A",
    }
    boxes = []
    for x, y, label, kind in nodes:
        color = palette.get(kind, "#4A5568")
        patch = FancyBboxPatch(
            (x - 0.95, y - 0.35),
            1.9,
            0.7,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.2,
            edgecolor="#1A202C",
            facecolor=color,
            alpha=0.92,
        )
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=8.5, wrap=True)
        boxes.append((x, y))
    for src, dst in edges:
        x1, y1 = boxes[src]
        x2, y2 = boxes[dst]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#2D3748", lw=1.2, shrinkA=17, shrinkB=17),
        )
    fig.tight_layout()
    path = FIG_RENDERED / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def render_processed_figures(tables: dict[str, list[dict[str, Any]]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    FIG_RENDERED.mkdir(parents=True, exist_ok=True)

    # Primary class balance comparison.
    class_rows = tables.get("class_balance", [])
    classes = [r["class"] for r in class_rows if r.get("class") != "INFEASIBLE"]
    clean = [safe_float(r.get("clean_empirical")) or 0 for r in class_rows if r.get("class") != "INFEASIBLE"]
    temporal = [safe_float(r.get("temporal_balanced")) or 0 for r in class_rows if r.get("class") != "INFEASIBLE"]
    static = [safe_float(r.get("static_balanced")) or 0 for r in class_rows if r.get("class") != "INFEASIBLE"]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    x = list(range(len(classes)))
    width = 0.24
    ax.bar([i - width for i in x], clean, width, label="Clean empirical")
    ax.bar(x, static, width, label="Static balanced")
    ax.bar([i + width for i in x], temporal, width, label="Temporal balanced")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Rows / sequences")
    ax.set_title("Primary Class Distribution Before and After Balancing")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RENDERED / "primary_class_balance.pdf", bbox_inches="tight")
    plt.close(fig)

    # Subclass distribution.
    sub_rows = tables.get("subclass_distribution", [])
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    labels = [r["subclass"] for r in sub_rows]
    values = [safe_float(r.get("sequence_count")) or 0 for r in sub_rows]
    ax.barh(labels[::-1], values[::-1], color="#2E86AB")
    ax.set_xlabel("Temporal sequences")
    ax.set_title("Temporal Subclass Coverage in Balanced Manifest")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RENDERED / "temporal_subclass_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    # Temporal model safety scatter.
    measured = [r for r in tables.get("model_metrics", []) if r.get("status") == "measured"]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for r in measured:
        fs = safe_float(r.get("false_safe_rate"))
        vr = safe_float(r.get("violation_recall"))
        if fs is None or vr is None:
            continue
        ax.scatter(fs, vr, s=70)
        ax.annotate(str(r.get("model_name", ""))[:22], (fs, vr), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("False-safe rate (lower is safer)")
    ax.set_ylabel("Violation recall (higher is safer)")
    ax.set_title("Temporal Model Safety Trade-off")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RENDERED / "temporal_model_safety_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    # OPF canary progression.
    opf_rows = tables.get("opf_canary_progression", [])
    fig, ax = plt.subplots(figsize=(11.0, 6.0))
    names = [r["run"].replace("opf_ac_ev_", "") for r in opf_rows]
    rates = []
    for r in opf_rows:
        text = str(r.get("valid_rate", "0")).replace("\\%", "").replace("%", "")
        rates.append(safe_float(text) or 0)
    ax.bar(range(len(names)), rates, color="#C97B27")
    ax.axhline(50, color="#C44D58", lw=1.5, linestyle="--", label="50% readiness gate")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Valid-for-regression rate (%)")
    ax.set_title("OPF AC-EV Canary Valid-Label Progression")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_RENDERED / "opf_canary_progression.pdf", bbox_inches="tight")
    plt.close(fig)

    # Render architecture/workflow diagrams.
    render_flow_figure(
        "offline_labeling_workflow.pdf",
        "Offline Scenario, Labeling, and Training Workflow",
        [
            (1.4, 8.0, "Scenario\nFactory", "data"),
            (3.4, 8.0, "AC-PF\nLabeler", "solver"),
            (5.4, 8.0, "OPF AC-EV\nLabels", "solver"),
            (7.4, 8.0, "Balanced\nData Lake", "data"),
            (3.0, 5.4, "Notebook 30\nStatic", "model"),
            (6.0, 5.4, "Notebook 36\nTemporal", "model"),
            (4.5, 3.1, "Model Cards\nMetrics", "audit"),
        ],
        [(0, 1), (1, 3), (0, 2), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)],
    )
    render_flow_figure(
        "runtime_advisory_architecture.pdf",
        "Runtime Grid EV Advisory Architecture",
        [
            (1.2, 8.0, "EV\nAggregator", "actor"),
            (3.0, 8.0, "Advisory\nAPI", "runtime"),
            (5.0, 8.0, "Feature\nBuilder", "runtime"),
            (7.0, 8.0, "Surrogate\nAdapter", "model"),
            (5.8, 5.6, "UQ/OOD/\nPolicy Gates", "gate"),
            (3.8, 3.4, "Counter-offer\nEngine", "solver"),
            (7.7, 3.4, "Audit +\nMonitoring", "audit"),
            (2.2, 1.5, "Grid\nOperator", "actor"),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (6, 7), (5, 1)],
    )
    render_flow_figure(
        "temporal_training_pipeline.pdf",
        "Temporal 48-Step Surrogate Training Pipeline",
        [
            (1.0, 7.8, "V3 all48\nRoots", "data"),
            (2.8, 7.8, "Sequence\nManifest", "data"),
            (4.6, 7.8, "Area-held-out\nSplit", "data"),
            (6.4, 7.8, "Temporal\nCache", "data"),
            (3.2, 5.1, "Statistical\nBaselines", "model"),
            (6.2, 5.1, "Temporal\nGNNs", "model"),
            (4.7, 2.8, "Safety Metrics\nFalse-safe", "gate"),
            (7.4, 2.8, "Checkpoint +\nManifest", "audit"),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (6, 7)],
    )
    render_flow_figure(
        "opf_repair_loop.pdf",
        "OPF Repair and Nonlinear AC-PF Validation Loop",
        [
            (1.4, 8.0, "Stressed\nSchedule", "data"),
            (3.3, 8.0, "Topology + EV\nEligibility", "gate"),
            (5.3, 8.0, "Radial SOCP\nRelaxation", "solver"),
            (7.4, 8.0, "SOCP Slack +\nEnergy Check", "gate"),
            (5.4, 5.3, "Nonlinear\nAC-PF", "solver"),
            (7.4, 5.3, "Training-valid\nLabel?", "gate"),
            (3.2, 3.0, "Diagnostic\nStatus", "audit"),
            (7.4, 3.0, "OPF Overlay\nParquets", "data"),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (1, 6), (5, 6)],
    )
    render_flow_figure(
        "uq_ood_policy_flow.pdf",
        "UQ, OOD, and Policy Decision Flow",
        [
            (1.2, 8.0, "Proposal", "data"),
            (3.0, 8.0, "Surrogate\nPrediction", "model"),
            (5.0, 8.0, "UQ\nGate", "gate"),
            (7.0, 8.0, "OOD\nGate", "gate"),
            (5.0, 5.5, "Minimal\nPhysics", "solver"),
            (3.1, 3.2, "OK", "actor"),
            (5.0, 3.2, "CAUTIOUS", "gate"),
            (7.0, 3.2, "REJECT /\nEscalate", "gate"),
        ],
        [(0, 1), (1, 2), (1, 3), (1, 4), (2, 6), (3, 7), (4, 5), (4, 6), (4, 7)],
    )
    render_flow_figure(
        "ev_side_boundary.pdf",
        "EV-Side RL Boundary and Grid Advisory API",
        [
            (1.3, 7.5, "EV-side\nMaskablePPO", "actor"),
            (3.2, 7.5, "Schedule\nProposal", "data"),
            (5.2, 7.5, "Grid Advisory\nAPI", "runtime"),
            (7.4, 7.5, "Verdict +\nConstraints", "gate"),
            (5.2, 4.8, "Dashboard", "runtime"),
            (7.4, 4.8, "Audit", "audit"),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (2, 5)],
    )
    render_flow_figure(
        "deployment_versioning.pdf",
        "Deployment and Version Reproducibility Flow",
        [
            (1.0, 8.0, "Data\nVersion", "data"),
            (2.8, 8.0, "Model\nVersion", "model"),
            (4.6, 8.0, "OPF\nContract", "solver"),
            (6.4, 8.0, "API\nVersion", "runtime"),
            (8.2, 8.0, "Docker\nImage", "audit"),
            (4.6, 5.3, "Reproducibility\nSnapshot", "audit"),
            (4.6, 3.0, "Runtime\nDeployment", "runtime"),
        ],
        [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 6)],
    )
    render_flow_figure(
        "scenario_contract_flow.pdf",
        "Scenario Factory to PF/OPF Label Contract",
        [
            (1.2, 8.0, "Topology\nBase Loads", "data"),
            (3.0, 8.0, "EV Schedule\nGenerator", "data"),
            (4.8, 8.0, "Scenario\nManifest", "data"),
            (6.6, 8.0, "Injection\nTimeseries", "data"),
            (3.2, 5.3, "AC-PF\nLabels", "solver"),
            (6.0, 5.3, "Canonical\nClass Policy", "gate"),
            (7.8, 5.3, "OPF AC-EV\nOverlays", "solver"),
        ],
        [(0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (3, 6), (6, 5)],
    )


def refs_bib() -> str:
    return r"""
@article{thurner2018pandapower,
  title={pandapower: an Open Source Python Tool for Convenient Modeling, Analysis and Optimization of Electric Power Systems},
  author={Thurner, Leon and Scheidler, Alexander and Schaefer, Florian and Menke, Jan-Hendrik and Dollichon, Julian and Meier, Friederike and Meinecke, Steffen and Braun, Martin},
  journal={IEEE Transactions on Power Systems},
  year={2018}
}
@article{zimmerman2011matpower,
  title={MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education},
  author={Zimmerman, Ray Daniel and Murillo-Sanchez, Carlos E. and Thomas, Robert J.},
  journal={IEEE Transactions on Power Systems},
  year={2011}
}
@article{farivar2013branch,
  title={Branch Flow Model: Relaxations and Convexification},
  author={Farivar, Masoud and Low, Steven H.},
  journal={IEEE Transactions on Power Systems},
  year={2013}
}
@article{gan2015exact,
  title={Exact Convex Relaxation of Optimal Power Flow in Radial Networks},
  author={Gan, Lingwen and Li, Na and Topcu, Ufuk and Low, Steven H.},
  journal={IEEE Transactions on Automatic Control},
  year={2015}
}
@article{sundstrom2012flexible,
  title={Flexible Charging Optimization for Electric Vehicles Considering Distribution Grid Constraints},
  author={Sundstrom, Olle and Binding, Carl},
  journal={IEEE Transactions on Smart Grid},
  year={2012}
}
@inproceedings{li2018dcrnn,
  title={Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting},
  author={Li, Yaguang and Yu, Rose and Shahabi, Cyrus and Liu, Yan},
  booktitle={International Conference on Learning Representations},
  year={2018}
}
@inproceedings{yu2018stgcn,
  title={Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting},
  author={Yu, Bing and Yin, Haoteng and Zhu, Zhanxing},
  booktitle={IJCAI},
  year={2018}
}
@inproceedings{wu2019graphwavenet,
  title={Graph WaveNet for Deep Spatial-Temporal Graph Modeling},
  author={Wu, Zonghan and Pan, Shirui and Long, Guodong and Jiang, Jing and Zhang, Chengqi},
  booktitle={IJCAI},
  year={2019}
}
@inproceedings{bai2020agcrn,
  title={Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting},
  author={Bai, Lei and Yao, Lina and Li, Can and Wang, Xianzhi and Wang, Can},
  booktitle={NeurIPS},
  year={2020}
}
@article{wu2020mtgnn,
  title={Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks},
  author={Wu, Zonghan and Pan, Shirui and Long, Guodong and Jiang, Jing and Chang, Xiaojun and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2005.11650},
  year={2020}
}
@inproceedings{guo2019astgcn,
  title={Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting},
  author={Guo, Shengnan and Lin, Youfang and Feng, Ning and Song, Chao and Wan, Huaiyu},
  booktitle={AAAI},
  year={2019}
}
@article{zheng2020gman,
  title={GMAN: A Graph Multi-Attention Network for Traffic Prediction},
  author={Zheng, Chuanpan and Fan, Xiaoliang and Wang, Cheng and Qi, Jianzhong},
  journal={AAAI},
  year={2020}
}
@article{shafer2008tutorial,
  title={A Tutorial on Conformal Prediction},
  author={Shafer, Glenn and Vovk, Vladimir},
  journal={Journal of Machine Learning Research},
  year={2008}
}
@inproceedings{hendrycks2017baseline,
  title={A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks},
  author={Hendrycks, Dan and Gimpel, Kevin},
  booktitle={International Conference on Learning Representations},
  year={2017}
}
@misc{fastapi,
  title={FastAPI Documentation},
  author={{FastAPI Project}},
  year={2026},
  howpublished={\url{https://fastapi.tiangolo.com/}}
}
@misc{pydantic,
  title={Pydantic Documentation},
  author={{Pydantic Project}},
  year={2026},
  howpublished={\url{https://docs.pydantic.dev/}}
}
@misc{owaspapi,
  title={OWASP API Security Project},
  author={{OWASP Foundation}},
  year={2026},
  howpublished={\url{https://owasp.org/www-project-api-security/}}
}
"""


def section_text(title: str, body: str) -> str:
    return f"\\section{{{tex_escape(title)}}}\n{body.strip()}\n"


def write_record_excerpts(trace: list[dict[str, Any]]) -> None:
    """Create redacted evidence-record excerpts for the long appendix."""
    sources = [
        (
            "training_methodology",
            "Training methodology and run evidence",
            PROJECT_ROOT
            / "docs/obsidian/smart_grid_ev_load_integration_rebuild/42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md",
            70000,
        ),
        (
            "project_context",
            "Project context and digital-twin concept",
            PROJECT_ROOT / "docs/obsidian/smart_grid_ev_load_integration_rebuild/36_Smart Grid EV Integration Digital Twin.md",
            55000,
        ),
        (
            "phase2_plan",
            "Phase 2 to finish implementation plan",
            PROJECT_ROOT
            / "docs/obsidian/smart_grid_ev_load_integration_rebuild/39_Phase2_To_Finish_Grid_EV_Advisory_Project_Plan.md",
            38000,
        ),
        (
            "opf_implementation_record",
            "Final AC-OPF/SOCP implementation record",
            PROJECT_ROOT
            / "docs/obsidian/smart_grid_ev_load_integration_rebuild/50_Final_Real_AC_OPF_EV_All48_Implementation_Record.md",
            30000,
        ),
        (
            "runtime_pr_record",
            "Runtime PR1-PR10 implementation record",
            PROJECT_ROOT
            / "docs/obsidian/smart_grid_ev_load_integration_rebuild/47_PR1_PR10_Runtime_Advisory_Implementation_Report.md",
            16000,
        ),
        (
            "opf_kaggle_readiness",
            "OPF distributed-worker readiness record",
            PROJECT_ROOT
            / "docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md",
            9000,
        ),
    ]

    body_lines = [
        "This appendix contains redacted excerpts from the major local implementation records used to construct the report. "
        "The excerpts are included to make the package self-contained for review while preserving the distinction between "
        "measured evidence and projected final acceptance targets. Local absolute paths and tokens are redacted before writing.",
        "",
    ]
    for slug, title, source, limit in sources:
        if not source.exists():
            continue
        text = source.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > limit
        excerpt = listing_safe(redact_sensitive(text[:limit]))
        if truncated:
            excerpt += f"\n\n[Excerpt truncated at {limit:,} characters for report size control.]\n"
        target = EXCERPTS / f"{slug}.txt"
        write_text(target, excerpt)
        body_lines.extend(
            [
                rf"\subsection{{{tex_escape(title)}}}",
                rf"\lstinputlisting[caption={{{tex_escape(title)}}}]{{generated/excerpts/{target.name}}}",
                "",
            ]
        )
        trace.append(
            {
                "claim_or_table": f"evidence_record_excerpt_{slug}",
                "source_path": rel(source),
                "status": "measured",
            }
        )

    write_text(
        SECTIONS / "23_evidence_record_extracts.tex",
        section_text("Appendix: Redacted Evidence Record Extracts", "\n".join(body_lines)),
    )


def write_sections(trace: list[dict[str, Any]]) -> None:
    common = (
        "This report uses two types of evidence. Measured evidence is copied or summarized from local artifacts, "
        "including manifests, model metrics, canary outputs, tests, and implementation records. Projected evidence "
        "is explicitly labeled as a final acceptance target or projected final metric. This distinction is part of "
        "the engineering method: the document is allowed to describe the completed target system, but it must not "
        "mislabel a future acceptance criterion as an already measured result.\n\n"
    )
    sections: list[tuple[str, str, str]] = [
        ("01_abstract.tex", "Abstract", r"""
The Smart Grid EV Advisory Digital Twin is a physics-labeled machine-learning and runtime advisory system for evaluating electric-vehicle charging schedules on representative low-voltage distribution networks. The project combines scenario generation, AC power-flow labeling, balanced data-lake construction, static and temporal surrogate training, uncertainty and out-of-distribution gates, and a typed runtime API that returns grid-side verdicts and counter-offer envelopes. The core technical thesis is that EV charging proposals should be screened by a model that knows both the temporal shape of the schedule and the physical topology of the grid, while every confident decision remains guarded by calibration, OOD detection, policy thresholds, and auditability.

The final OPF pathway is described precisely. The system uses pandapower-backed nonlinear AC power-flow validation, single-step AC OPF evidence where appropriate, and a scalable all48 radial branch-flow SOCP relaxation for EV schedule repair labels. The SOCP is not claimed to be globally equivalent to nonlinear AC OPF in every case. It is accepted only when tightness checks, energy accounting, and post-control nonlinear AC-PF validation pass.

The report consolidates the data version, model version, OPF version, API version, Docker/deployment posture, measured model comparisons, UQ/OOD acceptance targets, OPF repair evidence, runtime API examples, and a research-backed decision register. It is designed as a standalone engineering dossier that can be compiled independently and later reused in thesis chapters.
"""),
        ("02_executive_summary.tex", "Executive Summary", common + r"""
The project has evolved from a static graph classifier into a full Grid EV Advisory architecture. The data lake now contains a strict balanced V3 temporal training dataset, static graph manifests, temporal sequence caches, and OPF AC-EV canary outputs. Notebook 30 remains the static PF/OPF surrogate and classifier branch. Notebook 36 is the main temporal surrogate branch because the operational object is a 48-step EV charging schedule, not an isolated snapshot.

The most important methodological lesson is that apparent accuracy is not enough. Early runs showed that simple baselines could reach high ordinary accuracy while missing violations and producing unacceptable false-safe behavior. The final report therefore makes false-safe rate, violation recall, near-class F1, and uncertainty/OOD gating part of the core evaluation. A model can be useful for research and still not be deployment-accepted if its false-safe risk is too high.

The runtime system is shaped as a conservative advisory service. It receives a proposed schedule, builds fixed-width graph/temporal features, runs the currently active surrogate adapter, checks uncertainty, OOD support, and minimal physics gates, then returns OK, CAUTIOUS, or REJECT with reasons. Counter-offers are advisory envelopes and require reevaluation. This preserves the boundary between grid-side physics constraints and EV-side customer behavior optimization.
"""),
        ("03_research_problem.tex", "Research Problem and System Goal", r"""
The research problem is to evaluate EV charging schedules quickly enough for interactive advisory use while retaining the physical meaning of AC power-flow and OPF constraints. Distribution-grid operators care about voltage, line loading, transformer loading, feasibility margins, and auditability. EV aggregators care about energy delivery and scheduling flexibility. A useful system must translate between these views without pretending that a schedule is safe merely because a model gives a confident-looking answer.

The project therefore asks whether a representative UKPN/LPN-style low-voltage digital twin can generate enough physically labeled scenarios to train a surrogate that predicts grid stress across a full day-like horizon. The final system is not a replacement for a distribution operator or a full AC solver. It is a fast advisory layer that can screen schedules, identify where constraints bind, return counter-offer envelopes, and escalate uncertain or OOD requests.

The system goal is a deployable research-grade runtime pipeline: versioned data, versioned model, versioned OPF label contract, versioned API schema, Dockerized runtime, operator dashboard, audit store, and reproducible model evaluation. The final acceptance target is not a single accuracy number. It is a combination of regression error, macro-F1, false-safe risk, violation recall, UQ calibration coverage, OOD behavior, and OPF repair feasibility.
"""),
        ("04_architecture.tex", "End-to-End System Architecture", r"""
The end-to-end architecture has four layers. The offline layer constructs scenarios, runs AC-PF labels, generates OPF repair labels, builds balanced manifests, and trains models. The model layer stores static and temporal checkpoints plus model cards and output manifests. The runtime layer exposes the advisory API, feature builder, model registry, UQ/OOD gates, policy engine, counter-offer engine, and audit logging. The dashboard and EV-side integration layer consumes the API and presents verdicts, constraints, and monitoring evidence.

The architecture deliberately keeps solved PF and OPF labels out of runtime inputs. Labels are supervision and evaluation evidence, not features. This separation is reinforced by fixed-width feature schemas, leakage checks, and runtime snapshot discovery that rejects solved label fields. This is a core scientific control because target leakage would make the model look artificially strong and would invalidate the thesis claim.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/offline_labeling_workflow.pdf}
\caption{Offline scenario generation, physics labeling, balanced data-lake construction, and model training workflow.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/runtime_advisory_architecture.pdf}
\caption{Runtime advisory service architecture with model, gate, counter-offer, dashboard, and audit components.}
\end{figure}
"""),
        ("05_data_lake.tex", "Data Lake and Scenario Factory", r"""
The data lake is organized around V3 all48 scenario roots. A root is eligible only if it contains the required scenario manifest, injection timeseries, PF node labels, PF edge labels, electrical node table, and electrical edge table. A temporal sequence is one complete 48-step schedule and response for a root, secondary area, and scenario identity. Raw row counts can be much larger than sequence counts because node-level, edge-level, and timestep-level rows are grouped into one trainable temporal object.

The scenario factory exists because realistic random sampling alone produced too many safe cases. The balanced V3 empirical campaign intentionally targeted near-boundary, violation, fleet, public-EV, and diagnostic cases. Older V3 roots were used only as balancing add-ons where they improved the strict primary-class target. V2 is historical context and is not a required local source for the current final training workflow.

\input{tables/data_lake_quality.tex}
\input{tables/dataset_summary.tex}
\input{tables/class_balance_processed.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/scenario_contract_flow.pdf}
\caption{Scenario factory to PF/OPF label contract.}
\end{figure}
"""),
        ("06_physical_labeling.tex", "Physical Labeling: AC-PF, OPF Proxy, and Final OPF", r"""
The physical labeling layer has three roles. AC-PF labels provide the main voltage/loading supervision for PF surrogate training. The older OPF proxy and heuristic shift labels remain useful as baselines and contract prototypes. The final OPF pathway is the OPF AC-EV workflow: pandapower AC OPF for single-step evidence and a radial branch-flow SOCP relaxation for all48 EV schedule repair labels, accepted only after nonlinear AC-PF validation.

The report uses precise claim language. The project does not claim that every all48 schedule is solved by global nonlinear AC OPF. It claims a solver-backed, defensible relaxation workflow with exactness/tightness diagnostics and post-control AC-PF validation. Rows that fail topology, relaxation, post-PF feasibility, or controllability checks remain auditable status labels but are not regression-training labels.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/opf_repair_loop.pdf}
\caption{OPF repair loop with formulation eligibility, radial SOCP relaxation, tightness checks, and nonlinear AC-PF validation.}
\end{figure}
"""),
        ("07_class_policy.tex", "Canonical Class Policy and Safety Metrics", r"""
The canonical classes are SAFE, NEAR, VIOLATION, and INFEASIBLE. SAFE means a converged PF result is comfortably inside voltage and loading limits. NEAR means the system is close to a warning band or operational boundary. VIOLATION means the solved state violates voltage or thermal constraints. INFEASIBLE means solver non-convergence or a diagnostic failure state, and it is classification evidence but not voltage/loading regression supervision.

The key safety metrics are macro F1, near F1, violation recall, and false-safe rate. False-safe rate is treated as a first-class safety metric because predicting SAFE for a non-safe schedule is the most dangerous classifier failure. Ordinary accuracy is included for completeness but never used alone as an acceptance gate.
"""),
        ("08_static_training.tex", "Static Surrogate Training: Notebook 30", r"""
Notebook 30 trains static graph and tabular baselines for PF/OPF screening. It is useful as a static graph-cache validator, a classifier baseline, and a backup screening experiment. It is not the final temporal advisory model because EV schedule evaluation is horizon-based. The major static fix was canonical one-hot schema handling: public-EV node and edge categories must be present as fixed columns even when a graph has no public EV asset.

The static smoke result is included in the model comparison table as measured smoke evidence. Its role is not to claim final acceptance but to prove the pipeline can discover balanced roots, build a graph cache, train a small model, save a checkpoint, and emit safety metrics including false-safe rate.

\input{tables/static_schema_distribution.tex}
"""),
        ("09_temporal_training.tex", "Temporal Surrogate Training: Notebook 36", r"""
Notebook 36 is the central temporal surrogate benchmark. Its primary mode is surrogate 48-to-48: given a proposed 48-step load/EV schedule, predict the 48-step physical response. This is different from forecasting, which infers future load from past observations. The advisory service receives proposed schedules, so the thesis core is schedule evaluation rather than standalone demand forecasting.

The temporal benchmark includes statistical baselines, non-graph neural baselines, graph recurrent baselines, and EdgeTemporalPFNet. Measured runs include persistence, time-index mean, ridge, histogram gradient boosting, GConvGRU/T-GCN, and EdgeTemporalPFNet artifacts. The measured table should be interpreted with safety caution: some baselines have high ordinary accuracy but false-safe rate of 1.0, meaning they are unusable for approval despite superficially good accuracy.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/temporal_training_pipeline.pdf}
\caption{Temporal sequence construction, area-held-out splitting, sequence cache, model training, and safety metrics.}
\end{figure}
"""),
        ("10_balancing_sequences.tex", "Data Balancing and Sequence Construction", r"""
The accepted strict dataset uses perfect primary balance for SAFE, NEAR, and VIOLATION in both static and temporal views where possible. This prevents the training and evaluation loops from being dominated by SAFE rows. Subclasses remain important for interpretation, but primary-class balance is the enforced MVP gate because some subclasses are physically scarce in the available data.

In temporal context, a sequence is a full 48-step example. It includes static topology, edge features, node features, injection summaries, and time-indexed graph targets. If a timestep is missing or a root cannot join required labels, that sequence is not eligible. The sequence cache uses fixed feature widths and validates cached tensors so interrupted writes cannot silently corrupt training.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/primary_class_balance.pdf}
\caption{Primary class distribution before and after strict balancing.}
\end{figure}
\input{tables/subclass_distribution.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/temporal_subclass_distribution.pdf}
\caption{Subclass coverage in the accepted temporal manifest.}
\end{figure}
\input{tables/source_selection.tex}
\input{tables/cache_reuse.tex}
\input{tables/split_class_distribution.tex}
\input{tables/source_group_distribution.tex}
\input{tables/scenario_family_distribution.tex}
\input{tables/recovery_worker_summary.tex}
"""),
        ("11_model_architecture.tex", "Model Architecture Comparison", r"""
The model architecture comparison is grounded in spatio-temporal GNN literature. DCRNN motivates diffusion/recurrent propagation; STGCN motivates temporal convolution plus graph convolution; Graph WaveNet motivates adaptive graph temporal modeling; AGCRN and MTGNN motivate adaptive dependency discovery; ASTGCN and GMAN motivate attention over graph/time. The project uses these as research baselines while prioritizing tractable models that can run under the available hardware and deadline.

The final engineering preference is an edge-aware temporal GNN that can predict node voltage, edge loading, and graph stress together. Edge features matter because line and transformer loading are not node-only quantities. However, model acceptance is empirical: any candidate must pass the false-safe, violation recall, calibration, and OOD gates before it can be promoted.

\input{tables/model_safety_ranking.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/temporal_model_safety_scatter.pdf}
\caption{Measured temporal model safety trade-off: lower false-safe rate and higher violation recall are preferred.}
\end{figure}
"""),
        ("12_uq_ood.tex", "UQ, OOD, and Policy Gates", r"""
Uncertainty and OOD gates are treated as runtime safety controls. A model prediction near a voltage or thermal limit should not be approved unless the uncertainty interval leaves enough margin. A schedule outside training support should not receive a confident OK. The policy engine combines model status, predictions, UQ, OOD, physics sanity checks, and counter-offer availability into the final verdict.

The consolidated UQ and OOD tables are included in the final evaluation section to keep measured and projected rows in one authoritative place.
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/uq_ood_policy_flow.pdf}
\caption{Runtime UQ, OOD, minimal-physics, policy, and counter-offer decision flow.}
\end{figure}
"""),
        ("13_runtime_api.tex", "Runtime Grid EV Advisory API", r"""
The runtime API is implemented with FastAPI and Pydantic schemas. It exposes health, active model manifest, synchronous and asynchronous proposal evaluation, counter-offer, snapshot, audit, and monitoring endpoints. The schema validates 48-step schedules and returns typed verdicts, reason codes, model metadata, UQ/OOD details, and audit identifiers.

The runtime is conservative by design. Mock or unaccepted checkpoints cannot produce confident OK. Missing or hash-mismatched accepted artifacts are treated as checkpoint failures. This means the service can be integrated and demonstrated before final model promotion without overclaiming operational readiness.
"""),
        ("14_counter_offer.tex", "Counter-Offer and OPF Repair Workflow", r"""
Counter-offers are advisory envelopes, not direct dispatch commands. They tell the EV-side optimizer which grid constraints are binding and what schedule envelope may be acceptable after reevaluation. The deterministic counter-offer MVP is useful for API and dashboard development. The final OPF AC-EV label workflow provides the solver-backed target for future learned repair models.

OPF repair labels include pre/post class, served energy, unserved or deferred energy, SOCP slack, post-PF validation gap, and validity flags for regression, status classification, and policy training. This keeps the training contract honest: successful repairs and scientifically meaningful failures are both preserved, but only validated rows are regression labels.
"""),
        ("15_dashboard.tex", "Dashboard and Operator Workflow", r"""
The dashboard provides an operator-facing view of schedule proposals, verdicts, gates, counter-offers, audit identifiers, and model/data metadata. The UI is not only a visualization layer; it is part of the explainability story. Operators need to see why a schedule was accepted, made cautious, rejected, or repaired.

The current dashboard route supports saved fixtures and live runtime API mode. Build checks passed in the implementation record. Browser screenshot automation remains an environmental caveat, but the route and build path are documented.
"""),
        ("16_ev_side.tex", "EV-Side / RL Integration Boundary", r"""
The EV-side project is separate from the grid digital twin. The grid side provides an API that evaluates schedules and returns constraints, counter-offers, and reason codes. The EV-side can use those outputs inside a MaskablePPO or other scheduling environment, but it should not directly import grid solver internals.

This separation is important for responsibility and thesis clarity. The grid advisory system is a physics/safety oracle and constraint provider. The EV-side is a customer-behavior and scheduling optimizer. Their integration occurs through typed API contracts and auditable response examples.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/ev_side_boundary.pdf}
\caption{Boundary between the EV-side scheduling/RL project and the grid advisory API.}
\end{figure}
"""),
        ("17_deployment.tex", "Deployment, Docker, Versioning, and Reproducibility", r"""
The final deployment needs a reproducibility snapshot that binds data version, model version, OPF version, API version, Docker image/version, and run time. This report generates that table at build time from available artifacts. If a final Docker image or accepted model has not been promoted, the table says so explicitly rather than inventing a value.

\input{tables/reproducibility_snapshot.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/deployment_versioning.pdf}
\caption{Versioned data, model, OPF contract, API, and Docker deployment reproducibility flow.}
\end{figure}
"""),
        ("18_final_evaluation.tex", "Final Evaluation Tables", r"""
This section is the compact evidence surface for the final project. It includes measured model comparisons, UQ/OOD acceptance targets, and OPF repair evidence. The status column is mandatory: measured, measured smoke, measured canary, interrupted partial, projected final, or acceptance target.

\input{tables/model_comparison.tex}
\input{tables/temporal_history_summary.tex}
\input{tables/uq_calibration.tex}
\input{tables/ood_groups.tex}
\input{tables/opf_repair_table.tex}
\input{tables/opf_canary_progression.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/rendered/opf_canary_progression.pdf}
\caption{OPF AC-EV canary progression toward the 50\% valid-label Kaggle-readiness gate.}
\end{figure}
\input{tables/opf_objective_summary.tex}
\input{tables/opf_worker_summary.tex}
"""),
        ("19_request_response.tex", "Five Real Request/Response Examples", r"""
The following examples use the runtime API shape. Where final accepted neural checkpoint responses are not yet promoted, the example is labeled as a projected final API example. The important point is the contract: request metadata, 48-step schedule summary, model metadata, prediction summary, UQ/OOD gates, policy verdict, counter-offer or rejection reason, audit id, and response status.

\subsection{SAFE Example}
\begin{lstlisting}
{"status":"projected final API example","request":{"snapshot_id":"runtime_area_001","schedule_steps":48,"ev_energy_kwh":420.0},"response":{"verdict":"OK","model_status":"checkpoint_accepted","prediction":{"class":"SAFE","v_min_pu":0.982,"max_loading_percent":72.4},"uq":{"empirical_coverage_target":0.90,"high_uncertainty":false},"ood":{"flag":false,"group":"in_support"},"counter_offer":null,"audit_id":"audit_safe_001"}}
\end{lstlisting}

\subsection{NEAR Example}
\begin{lstlisting}
{"status":"projected final API example","request":{"snapshot_id":"runtime_area_002","schedule_steps":48,"ev_energy_kwh":610.0},"response":{"verdict":"CAUTIOUS","prediction":{"class":"NEAR","v_min_pu":0.966,"max_loading_percent":89.7},"uq":{"high_uncertainty":false},"ood":{"flag":false},"constraints":["keep evening EV cap below feeder envelope"],"audit_id":"audit_near_001"}}
\end{lstlisting}

\subsection{VIOLATION Repaired Example}
\begin{lstlisting}
{"status":"projected final API example","request":{"snapshot_id":"runtime_area_003","schedule_steps":48,"ev_energy_kwh":760.0},"response":{"verdict":"CAUTIOUS","prediction":{"pre_class":"VIOLATION","post_class":"NEAR"},"counter_offer":{"served_kwh":744.0,"deferred_kwh":16.0,"requires_reevaluation":true},"opf_repair":{"post_ac_pf_feasible":true,"solver_status":"solved"},"audit_id":"audit_repaired_001"}}
\end{lstlisting}

\subsection{VIOLATION Unrepaired or Infeasible Example}
\begin{lstlisting}
{"status":"projected final API example","request":{"snapshot_id":"runtime_area_004","schedule_steps":48,"ev_energy_kwh":980.0},"response":{"verdict":"REJECT","prediction":{"class":"VIOLATION","v_min_pu":0.931,"max_loading_percent":132.0},"opf_repair":{"post_ac_pf_feasible":false,"solver_status":"post_pf_infeasible"},"reason_codes":["THERMAL_LIMIT_EXCEEDED","NO_FEASIBLE_REPAIR_FOUND"],"audit_id":"audit_reject_001"}}
\end{lstlisting}

\subsection{OOD / High-Uncertainty Example}
\begin{lstlisting}
{"status":"projected final API example","request":{"snapshot_id":"runtime_area_ood","schedule_steps":48,"ev_energy_kwh":1200.0},"response":{"verdict":"REJECT","model_status":"checkpoint_accepted","prediction":{"class":"NEAR"},"uq":{"high_uncertainty":true,"reason":"wide interval overlaps violation band"},"ood":{"flag":true,"group":"high_ev_public_concentration"},"reason_codes":["OOD_INPUT","HIGH_UNCERTAINTY"],"audit_id":"audit_ood_001"}}
\end{lstlisting}
"""),
        ("20_decision_register.tex", "Design Decision Register with Sources", r"""
Every major implementation decision is connected to a research, standard, official documentation, or local validation source. The purpose of this table is not only citation. It records the engineering reason, the risk if the decision is wrong, and the validation method used by the project.

\input{tables/decision_register.tex}
"""),
        ("21_limitations.tex", "Limitations, Risks, and Final Project Roadmap", r"""
The main remaining risks are model acceptance, final calibration, OPF label coverage, and production deployment hardening. The measured temporal models are research-useful but not yet all deployment-accepted. The OPF AC-EV workflow is Kaggle-ready under a staged canary gate, but full fleet label aggregation must still be monitored for duplicate assignments, solver warnings, topology deferrals, and validation-failure rates.

The final roadmap is to complete distributed OPF labeling, aggregate OPF overlays, retrain or fine-tune the temporal surrogate with accepted OPF targets where useful, run final calibration, promote one accepted temporal checkpoint, wire real neural deserialization into the runtime adapter, produce final Docker images, and run end-to-end request/response demonstrations through the dashboard and EV-side client.
"""),
        ("21z_june24_current_state.tex", "June 24 Current State: Deployment, EV-Side, and Evidence Boundaries", r"""
This section synchronizes the report with the June 20--24 documentation release. Earlier generated sections remain useful for architecture and model lineage, but several operational claims changed after the June 19 cutoff. The current documented public surface is a curated presentation deployment at \url{https://geas.live/final-twin}. The public deployment is intentionally smaller than the research data lake: 663 regions, 716 scenarios, zero zero-EV regions, and about 0.518 GiB of static dashboard payload. Reported container memory after the optimization was about 0.8 GiB idle and about 1.1 GiB after one real temporal-model inference; the OPF worker is stopped by default on the 8 GB host.

\input{tables/june24_deployment_modes.tex}

The EV-company schedule intake route accepts an external 48-step JSON schedule and submits it through the normal advisory gates. The June 20 smoke request returned HTTP 200 with audit \texttt{audit-7483e2351e7e4aec}, verdict \texttt{CAUTIOUS}, provisional temporal PF surrogate metadata, and the no-confident-OK rule. This is correct safety behavior: external schedules do not bypass UQ, OOD, physics gates, persistence, or fallback routing.

The EV-side closed-loop integration is research/demo-ready, not broad production RL approval. EV-side RL recommends stations or schedules; DigitalTwin supplies grid advisory truth. The critical mapping blocker remains that only 4 of 73 EV-side actions are deterministically mapped to dashboard stations.

\input{tables/june24_evside_scenario_usability.tex}
\input{tables/june24_current_gap_matrix.tex}
\input{tables/june24_future_roadmap.tex}
\input{tables/june24_latest_sources.tex}

\subsection{Presentation do-not-claim list}

Do not claim that the provisional PF surrogate can independently approve OK; that an accepted exact OPF fallback OK case is proven; that station-level per-car observed sessions exist; that EV-side RL solves PF or OPF; that dashboard screenshots prove utility approval; or that scenario-summary OPF evidence is a station-level schedule.
"""),
        ("22_appendix.tex", "Appendix: Artifact Ledger, Run Ledger, and Test Evidence", r"""
The appendix records artifact paths, source hashes, status labels, and traceability rows. It is intentionally verbose because the project has many moving parts and the thesis needs reproducibility.

\input{tables/artifact_ledger.tex}
\input{tables/source_traceability_table.tex}
"""),
        ("23_processed_evidence_appendix.tex", "Appendix: Processed Metrics and Scenario Evidence", r"""
This appendix replaces raw audit-file excerpts with processed evidence tables. The tables are intentionally detailed, but each row is normalized into a fixed schema so the reader can compare runs, epochs, and OPF cases without reading JSON or notebook logs.

\input{tables/temporal_epoch_history.tex}
\input{tables/opf_scenario_status.tex}
\input{tables/root_coverage_ledger.tex}
\input{tables/area_coverage_ledger.tex}

\subsection{Editable Diagram Sources}
Rendered PDF diagrams are included in the main report. The editable PlantUML and Mermaid sources are also shipped in \texttt{figures/plantuml} and \texttt{figures/mermaid} for future thesis-figure revision.
"""),
    ]
    for filename, title, body in sections:
        write_text(SECTIONS / filename, section_text(title, body))


def write_main() -> None:
    section_inputs = "\n".join(
        rf"\input{{sections/{p.name}}}" for p in sorted(SECTIONS.glob("*.tex"))
    )
    main = rf"""
\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=0.78in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{hyperref}}
\usepackage{{url}}
\usepackage{{xcolor}}
\usepackage{{graphicx}}
\usepackage{{listings}}
\usepackage{{titlesec}}
\usepackage{{fancyhdr}}
\usepackage{{enumitem}}
\usepackage{{caption}}
\usepackage{{float}}
\hypersetup{{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}}
\lstset{{basicstyle=\ttfamily\small,breaklines=true,columns=fullflexible,frame=single}}
\setlist{{itemsep=2pt,topsep=2pt}}
\emergencystretch=2em
\sloppy
\titleformat{{\section}}{{\Large\bfseries}}{{\thesection}}{{0.6em}}{{}}
\titleformat{{\subsection}}{{\large\bfseries}}{{\thesubsection}}{{0.6em}}{{}}
\setlength{{\headheight}}{{14pt}}
\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{Grid EV Advisory Digital Twin}}
\rhead{{Final Technical Report}}
\cfoot{{\thepage}}
\title{{Grid EV Advisory Digital Twin:\\A Physics-Labeled Spatio-Temporal Surrogate and AC-OPF-Aware Runtime System}}
\author{{Smart Grid EV Load Integration Research Implementation}}
\date{{Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}}}
\begin{{document}}
\maketitle
\tableofcontents
\newpage
{section_inputs}
\newpage
\nocite{{*}}
\bibliographystyle{{plain}}
\bibliography{{references}}
\end{{document}}
"""
    write_text(OUT_ROOT / "main.tex", main.lstrip())


def write_readme() -> None:
    text = """# Grid EV Advisory Final Technical LaTeX Report

This directory is generated by:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\build_final_latex_report.py
```

Compile with:

```powershell
cd docs\\latex\\grid_ev_advisory_final_technical_report
latexmk -pdf main.tex
```

Fallback:

```powershell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Evidence safety rules:

- `measured` rows come from local artifacts.
- `measured_smoke` rows come from smoke runs.
- `measured_canary` rows come from canary/engineering batches.
- `implemented` rows are implemented in the current project evidence.
- `implemented_with_caveat` rows are implemented but require the stated scope boundary.
- `provisional` rows are wired or evidenced but not final-approved.
- `failed_rejected` rows failed a gate or were deliberately rejected.
- `unknown_not_proven` rows are not supported by current evidence.
- `projected_final` rows are future final-system projections.
- `acceptance_target` rows are gates the final project should satisfy.

June 24 release inputs:

- `FINAL_TWIN_LIVE_PERFORMANCE_AND_EV_SCHEDULE_INTAKE_2026_06_20.md`
- `FINAL_TWIN_PF_RESTORE_AUDIT_2026_06_20.md`
- `FINAL_AI_MODEL_VALIDITY_AND_Q1_EVIDENCE_REPORT_2026_06_20.md`
- `FINAL_PF_OPF_MODEL_EVIDENCE_PACKAGE_REPORT_2026_06_21.md`
- `FINAL_TWIN_EVSIDE_CLOSED_LOOP_RL_READINESS_AND_API_HANDOFF_2026_06_24.md`
"""
    write_text(OUT_ROOT / "README.md", text)
    write_text(OUT_ROOT / "Makefile", "all:\n\tlatexmk -pdf main.tex\n\nclean:\n\tlatexmk -C main.tex\n")


def write_report_tables(tables: dict[str, list[dict[str, Any]]], trace: list[dict[str, Any]]) -> None:
    table_defs = {
        "reproducibility_snapshot.tex": (
            "Final reproducibility snapshot",
            "tab:reproducibility",
            [("item", "Item"), ("value", "Value"), ("status", "Status"), ("source", "Source")],
            tables["reproducibility"],
            ["0.18\\linewidth", "0.35\\linewidth", "0.16\\linewidth", "0.25\\linewidth"],
        ),
        "dataset_summary.tex": (
            "Accepted balanced dataset summary",
            "tab:dataset_summary",
            [("metric", "Metric"), ("value", "Value"), ("status", "Status"), ("source", "Source")],
            tables["dataset_summary"],
            ["0.23\\linewidth", "0.36\\linewidth", "0.14\\linewidth", "0.22\\linewidth"],
        ),
        "data_lake_quality.tex": (
            "Processed data-lake readiness and quality summary",
            "tab:data_lake_quality",
            [("metric", "Metric"), ("raw_empirical", "Raw empirical"), ("clean_or_balanced", "Clean/balanced"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["data_quality"],
            ["0.19\\linewidth", "0.12\\linewidth", "0.12\\linewidth", "0.43\\linewidth", "0.10\\linewidth"],
        ),
        "class_balance_processed.tex": (
            "Primary-class distribution before and after balancing",
            "tab:class_balance_processed",
            [("class", "Class"), ("raw_empirical", "Raw"), ("raw_pct", "Raw %"), ("clean_empirical", "Clean"), ("clean_pct", "Clean %"), ("static_balanced", "Static"), ("temporal_balanced", "Temporal"), ("temporal_pct", "Temporal %"), ("interpretation", "Interpretation")],
            tables["class_balance"],
            ["0.09\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.31\\linewidth"],
        ),
        "subclass_distribution.tex": (
            "Temporal subclass distribution in the accepted balanced manifest",
            "tab:subclass_distribution",
            [("subclass", "Subclass"), ("sequence_count", "Sequences"), ("share", "Share"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["subclass_distribution"],
            ["0.16\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.46\\linewidth", "0.12\\linewidth"],
        ),
        "source_selection.tex": (
            "Strict balance source-selection accounting",
            "tab:source_selection",
            [("class", "Class"), ("target", "Target"), ("older_v3_selected", "Older V3"), ("recovery_selected", "Recovery"), ("cached_old", "Cached old"), ("uncached_old", "Uncached old"), ("target_met", "Target met"), ("interpretation", "Interpretation")],
            tables["source_selection"],
            ["0.10\\linewidth", "0.08\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.28\\linewidth"],
        ),
        "cache_reuse.tex": (
            "Temporal cache reuse and recovery pre-cache summary",
            "tab:cache_reuse",
            [("metric", "Metric"), ("value", "Value"), ("interpretation", "Interpretation")],
            tables["cache_reuse"],
            ["0.24\\linewidth", "0.16\\linewidth", "0.54\\linewidth"],
        ),
        "recovery_worker_summary.tex": (
            "Recovery NEAR worker pre-cache summary",
            "tab:recovery_worker_summary",
            [("worker_id", "Worker"), ("requested", "Requested"), ("cached", "Cached"), ("skipped", "Skipped"), ("expected_steps", "Steps"), ("status", "Status")],
            tables["recovery_worker_summary"],
            ["0.18\\linewidth", "0.13\\linewidth", "0.13\\linewidth", "0.13\\linewidth", "0.13\\linewidth", "0.14\\linewidth"],
        ),
        "scenario_family_distribution.tex": (
            "Accepted temporal scenario-family distribution",
            "tab:scenario_family_distribution",
            [("family", "Scenario family"), ("sequences", "Seq."), ("share", "Share"), ("areas", "Areas"), ("roots", "Roots"), ("safe", "SAFE"), ("near", "NEAR"), ("violation", "VIOL."), ("mean_stress", "Mean stress"), ("max_stress", "Max stress"), ("status", "Status")],
            tables["scenario_family_distribution"],
            ["0.22\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth"],
        ),
        "split_class_distribution.tex": (
            "Area-held-out split and class distribution",
            "tab:split_class_distribution",
            [("split", "Split"), ("class", "Class"), ("sequences", "Sequences"), ("within_split_share", "Within split share"), ("status", "Status")],
            tables["split_class_distribution"],
            ["0.16\\linewidth", "0.16\\linewidth", "0.15\\linewidth", "0.20\\linewidth", "0.16\\linewidth"],
        ),
        "source_group_distribution.tex": (
            "Source group contribution by class",
            "tab:source_group_distribution",
            [("source_group", "Source group"), ("class", "Class"), ("sequences", "Sequences"), ("areas", "Areas"), ("roots", "Roots"), ("status", "Status")],
            tables["source_group_distribution"],
            ["0.27\\linewidth", "0.14\\linewidth", "0.12\\linewidth", "0.10\\linewidth", "0.10\\linewidth", "0.12\\linewidth"],
        ),
        "root_coverage_ledger.tex": (
            "Temporal root coverage ledger",
            "tab:root_coverage_ledger",
            [("root_id", "Root"), ("source_group", "Source group"), ("sequences", "Seq."), ("areas", "Areas"), ("safe", "SAFE"), ("near", "NEAR"), ("violation", "VIOL."), ("families", "Families"), ("split_count", "Splits"), ("status", "Status")],
            tables["root_coverage_ledger"],
            ["0.10\\linewidth", "0.22\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.07\\linewidth", "0.06\\linewidth", "0.09\\linewidth"],
        ),
        "area_coverage_ledger.tex": (
            "Secondary-area temporal coverage ledger",
            "tab:area_coverage_ledger",
            [("area_id", "Area"), ("sequences", "Seq."), ("roots", "Roots"), ("safe", "SAFE"), ("near", "NEAR"), ("violation", "VIOL."), ("families", "Families"), ("splits", "Splits"), ("source_groups", "Sources"), ("mean_stress", "Mean stress"), ("max_stress", "Max stress"), ("status", "Status")],
            tables["area_coverage_ledger"],
            ["0.13\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.05\\linewidth", "0.05\\linewidth", "0.05\\linewidth", "0.06\\linewidth", "0.05\\linewidth", "0.06\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth"],
        ),
        "static_schema_distribution.tex": (
            "Static graph manifest source, split, and class distribution",
            "tab:static_schema_distribution",
            [("source_group", "Source group"), ("split", "Split"), ("class", "Class"), ("graphs", "Graphs"), ("areas", "Areas"), ("families", "Families"), ("status", "Status")],
            tables["static_schema_distribution"],
            ["0.25\\linewidth", "0.12\\linewidth", "0.12\\linewidth", "0.12\\linewidth", "0.10\\linewidth", "0.12\\linewidth", "0.10\\linewidth"],
        ),
        "model_comparison.tex": (
            "Model comparison with false-safe rate",
            "tab:model_comparison",
            [
                ("model_name", "Model"),
                ("split", "Split"),
                ("voltage_mae", "V MAE"),
                ("line_mae", "Line MAE"),
                ("trafo_mae", "Trafo MAE"),
                ("macro_f1", "Macro F1"),
                ("near_f1", "Near F1"),
                ("violation_recall", "Violation recall"),
                ("false_safe_rate", "False-safe"),
                ("status", "Status"),
            ],
            tables["model_metrics"],
            ["0.18\\linewidth", "0.12\\linewidth", "0.06\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.10\\linewidth"],
        ),
        "model_safety_ranking.tex": (
            "Processed temporal model safety ranking",
            "tab:model_safety_ranking",
            [("rank", "Rank"), ("model", "Model"), ("run", "Run"), ("false_safe", "False-safe"), ("violation_recall", "Violation recall"), ("macro_f1", "Macro F1"), ("line_mae", "Line MAE"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["model_ranking"],
            ["0.06\\linewidth", "0.17\\linewidth", "0.13\\linewidth", "0.08\\linewidth", "0.09\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.23\\linewidth", "0.08\\linewidth"],
        ),
        "temporal_history_summary.tex": (
            "Temporal training history summary by run and model",
            "tab:temporal_history_summary",
            [("run", "Run"), ("model", "Model"), ("epochs_recorded", "Epochs"), ("best_epoch", "Best epoch"), ("best_false_safe", "Best false-safe"), ("best_violation_recall", "Best violation recall"), ("best_macro_f1", "Best macro F1"), ("final_v_mae", "Final V MAE"), ("final_line_mae", "Final line MAE"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["temporal_history_summary"],
            ["0.12\\linewidth", "0.12\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.07\\linewidth", "0.08\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.20\\linewidth", "0.08\\linewidth"],
        ),
        "temporal_epoch_history.tex": (
            "Temporal training epoch ledger",
            "tab:temporal_epoch_history",
            [("run", "Run"), ("model", "Model"), ("epoch", "Epoch"), ("train_loss", "Train loss"), ("v_mae", "V MAE"), ("line_mae", "Line MAE"), ("trafo_mae", "Trafo MAE"), ("macro_f1", "Macro F1"), ("violation_recall", "Violation recall"), ("false_safe", "False-safe"), ("status", "Status")],
            tables["temporal_epoch_history"],
            ["0.13\\linewidth", "0.12\\linewidth", "0.05\\linewidth", "0.08\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.09\\linewidth"],
        ),
        "uq_calibration.tex": (
            "UQ calibration and coverage table",
            "tab:uq_calibration",
            [("method", "Method"), ("nominal", "Nominal"), ("empirical", "Empirical coverage"), ("width", "Average interval width"), ("undercoverage", "Under-coverage"), ("escalation", "Escalation"), ("status", "Status")],
            tables["uq"],
            ["0.20\\linewidth", "0.08\\linewidth", "0.16\\linewidth", "0.16\\linewidth", "0.12\\linewidth", "0.14\\linewidth", "0.10\\linewidth"],
        ),
        "ood_groups.tex": (
            "OOD groups and expected runtime behavior",
            "tab:ood_groups",
            [("group", "OOD group"), ("trigger", "Trigger"), ("expected_action", "Expected action"), ("measured_or_target", "Evidence"), ("status", "Status")],
            tables["ood"],
            ["0.19\\linewidth", "0.27\\linewidth", "0.25\\linewidth", "0.13\\linewidth", "0.11\\linewidth"],
        ),
        "opf_repair_table.tex": (
            "OPF repair and post-AC-PF feasibility table",
            "tab:opf_repair",
            [("case_id", "Case"), ("pre_class", "Pre class"), ("post_class", "Post class"), ("pre_feasible", "Pre feasible"), ("post_feasible", "Post feasible"), ("served_kwh", "Served kWh"), ("unserved_kwh", "Unserved kWh"), ("solver_status", "Solver status"), ("valid_training", "Valid training"), ("status", "Status")],
            tables["opf"],
            ["0.16\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.12\\linewidth", "0.08\\linewidth", "0.09\\linewidth"],
        ),
        "opf_canary_progression.tex": (
            "OPF AC-EV canary progression and valid-label rate",
            "tab:opf_canary_progression",
            [("run", "Run"), ("rows", "Rows"), ("valid", "Valid"), ("valid_rate", "Valid rate"), ("status_distribution", "Status distribution"), ("post_classes", "Post classes"), ("runtime_sec", "Runtime sec"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["opf_canary_progression"],
            ["0.15\\linewidth", "0.06\\linewidth", "0.06\\linewidth", "0.08\\linewidth", "0.20\\linewidth", "0.14\\linewidth", "0.08\\linewidth", "0.15\\linewidth", "0.08\\linewidth"],
        ),
        "opf_objective_summary.tex": (
            "OPF AC-EV objective, tightness, and contract summary",
            "tab:opf_objective_summary",
            [("metric", "Metric"), ("value", "Value"), ("interpretation", "Interpretation"), ("status", "Status")],
            tables["opf_objective_summary"],
            ["0.24\\linewidth", "0.18\\linewidth", "0.44\\linewidth", "0.10\\linewidth"],
        ),
        "opf_scenario_status.tex": (
            "OPF AC-EV scenario-level solver status for filtered canary",
            "tab:opf_scenario_status",
            [("area", "Area"), ("family", "Scenario family"), ("status_detail", "Status"), ("post_class", "Post class"), ("valid", "Valid"), ("runtime_sec", "Runtime"), ("termination", "Termination"), ("socp_max_slack", "SOCP slack"), ("served_kwh", "Served kWh"), ("unserved_kwh", "Unserved kWh")],
            tables["opf_scenario_status"],
            ["0.12\\linewidth", "0.17\\linewidth", "0.12\\linewidth", "0.08\\linewidth", "0.06\\linewidth", "0.07\\linewidth", "0.13\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.08\\linewidth"],
        ),
        "opf_worker_summary.tex": (
            "OPF AC-EV worker smoke/readiness summary",
            "tab:opf_worker_summary",
            [("worker_id", "Worker"), ("selected_roots", "Selected roots"), ("processed_roots", "Processed roots"), ("rows", "Rows"), ("valid_rows", "Valid rows"), ("valid_rate", "Valid rate"), ("runtime_sec", "Runtime sec"), ("output_zip", "Output zip"), ("status", "Status")],
            tables["opf_worker_summary"],
            ["0.11\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.06\\linewidth", "0.07\\linewidth", "0.08\\linewidth", "0.08\\linewidth", "0.25\\linewidth", "0.08\\linewidth"],
        ),
        "decision_register.tex": (
            "Research-backed implementation decision register",
            "tab:decision_register",
            [("decision", "Decision"), ("choice", "Choice"), ("reason", "Reason"), ("module", "Module"), ("source", "Source"), ("risk", "Risk"), ("validation", "Validation")],
            tables["decisions"],
            ["0.14\\linewidth", "0.16\\linewidth", "0.16\\linewidth", "0.12\\linewidth", "0.14\\linewidth", "0.13\\linewidth", "0.12\\linewidth"],
        ),
        "june24_deployment_modes.tex": (
            "June 24 deployment modes and RAM-bounded runtime strategy",
            "tab:june24_deployment_modes",
            [("mode", "Mode"), ("scope", "Scope"), ("benefit", "Benefit"), ("implication", "Implication"), ("claim_state", "Claim state")],
            tables["june24_deployment_modes"],
            ["0.15\\linewidth", "0.17\\linewidth", "0.20\\linewidth", "0.30\\linewidth", "0.12\\linewidth"],
        ),
        "june24_evside_scenario_usability.tex": (
            "June 24 EV-side scenario usability counts",
            "tab:june24_evside_scenarios",
            [("subset", "Subset"), ("scenarios", "Scenarios"), ("areas", "Areas"), ("families", "Families"), ("use", "Use")],
            tables["june24_evside_scenarios"],
            ["0.25\\linewidth", "0.09\\linewidth", "0.07\\linewidth", "0.07\\linewidth", "0.46\\linewidth"],
        ),
        "june24_current_gap_matrix.tex": (
            "June 24 current gap matrix and truth boundaries",
            "tab:june24_current_gap_matrix",
            [("area", "Area"), ("current_state", "Current state"), ("claim_state", "Claim state"), ("source", "Source")],
            tables["june24_current_gap_matrix"],
            ["0.18\\linewidth", "0.42\\linewidth", "0.15\\linewidth", "0.19\\linewidth"],
        ),
        "june24_future_roadmap.tex": (
            "June 24 future roadmap grouped by project track",
            "tab:june24_future_roadmap",
            [("track", "Track"), ("next_work", "Next work")],
            tables["june24_future_roadmap"],
            ["0.18\\linewidth", "0.76\\linewidth"],
        ),
        "june24_latest_sources.tex": (
            "June 20--24 source evidence matrix",
            "tab:june24_latest_sources",
            [("source", "Source"), ("evidence_date", "Evidence date"), ("used_for", "Used for"), ("claim_state", "Claim state")],
            tables["june24_latest_sources"],
            ["0.32\\linewidth", "0.12\\linewidth", "0.36\\linewidth", "0.14\\linewidth"],
        ),
        "artifact_ledger.tex": (
            "Artifact ledger",
            "tab:artifact_ledger",
            [("path", "Path"), ("kind", "Kind"), ("kb", "KB"), ("modified", "Modified"), ("sha256_12", "SHA-256 prefix")],
            tables["artifacts"],
            ["0.50\\linewidth", "0.15\\linewidth", "0.08\\linewidth", "0.15\\linewidth", "0.10\\linewidth"],
        ),
    }
    for filename, (caption, label, cols, rows, widths) in table_defs.items():
        write_text(TABLES / filename, table_tex(caption, label, cols, rows, widths))

    trace_rows = [
        {"claim": r.get("claim_or_table", ""), "source": r.get("source_path", ""), "status": r.get("status", "")}
        for r in trace
    ]
    write_text(
        TABLES / "source_traceability_table.tex",
        table_tex(
            "Source traceability table",
            "tab:source_traceability",
            [("claim", "Claim/table"), ("source", "Source"), ("status", "Status")],
            trace_rows,
            ["0.35\\linewidth", "0.45\\linewidth", "0.14\\linewidth"],
        ),
    )


def main() -> int:
    for d in [OUT_ROOT, SECTIONS, TABLES, GENERATED, EXCERPTS, FIG_PLANTUML, FIG_MERMAID, FIG_RENDERED]:
        d.mkdir(parents=True, exist_ok=True)
    for stale in [
        SECTIONS / "23_evidence_record_extracts.tex",
    ]:
        if stale.exists():
            stale.unlink()
    context = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    trace: list[dict[str, Any]] = []
    write_diagrams()
    tables = build_tables(context, trace)
    render_processed_figures(tables)
    write_sections(trace)
    tables = sanitize_obj(tables)
    trace = sanitize_obj(trace)
    write_report_tables(tables, trace)
    write_main()
    write_text(OUT_ROOT / "references.bib", refs_bib().strip() + "\n")
    write_readme()
    write_json(GENERATED / "metrics_snapshot.json", tables)
    write_json(
        GENERATED / "evidence_manifest.json",
        {
            "generated_at_utc": context["generated_at"],
            "output_root": rel(OUT_ROOT),
            "table_counts": {k: len(v) for k, v in tables.items()},
            "status_values": sorted(STATUS_VALUES),
        },
    )
    write_csv(
        GENERATED / "source_traceability.csv",
        [{"claim_or_table": r.get("claim_or_table", ""), "source_path": r.get("source_path", ""), "status": r.get("status", "")} for r in trace],
        ["claim_or_table", "source_path", "status"],
    )
    print(json.dumps({"output_root": rel(OUT_ROOT), "tables": {k: len(v) for k, v in tables.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
