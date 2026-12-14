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
