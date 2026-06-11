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
