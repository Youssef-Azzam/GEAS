#!/usr/bin/env python
"""Build a unique-area source policy for staged PF surrogate roots.

Raw staging preserves every valid root for provenance. Recovery batches can
overlap original batches, though, so training should keep only one source per
secondary_area_id. This script writes a policy CSV consumed by notebook 30.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.report_pf_surrogate_v2_training_readiness import find_solver_roots, root_summary

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "digital_twin_outputs" / "hf_downloads" / "intake_registry"


def priority_for_root(root_text: str) -> int:
    lower = root_text.lower()
    if "full6700_b50" in lower:
        return 0
    if "recovery39" in lower:
        return 1
    return 9


def read_root_area_candidates(root: Path, summary: dict[str, Any]) -> pd.DataFrame:
    labels_path = root / "labels.parquet"
    labels = pd.read_parquet(labels_path, columns=["secondary_area_id"])
    areas = labels["secondary_area_id"].dropna().astype(str).drop_duplicates().reset_index(drop=True)
    df = pd.DataFrame({"secondary_area_id": areas})
    df["candidate_root"] = str(root)
    df["candidate_root_name"] = root.name
    df["candidate_priority"] = priority_for_root(str(root))
    df["worker_id"] = summary.get("worker_id")
    df["area_offset"] = summary.get("area_offset")
    df["actual_area_count"] = summary.get("actual_area_count")
    return df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name-filter", default="full6700_b50,recovery39")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    roots = find_solver_roots(project_root, args.name_filter)
    rows: list[pd.DataFrame] = []
    summaries = []
    for root in roots:
        summary = root_summary(project_root, root).__dict__
        summaries.append(summary)
        if summary["status"] != "eligible":
            continue
        rows.append(read_root_area_candidates(root, summary))

    candidates = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if candidates.empty:
        raise RuntimeError("No eligible area candidates found")

    candidates = candidates.sort_values(
        ["secondary_area_id", "candidate_priority", "candidate_root_name"],
        kind="stable",
    )
    candidates["candidate_count"] = candidates.groupby("secondary_area_id")["secondary_area_id"].transform("size")
    keep = candidates.groupby("secondary_area_id", as_index=False).head(1).copy()
    keep = keep.rename(
        columns={
            "candidate_root": "keep_root",
            "candidate_root_name": "keep_root_name",
            "candidate_priority": "keep_priority",
        }
    )
    candidate_roots = (
        candidates.groupby("secondary_area_id")["candidate_root_name"]
        .apply(lambda values: " | ".join(values.astype(str).tolist()))
        .rename("candidate_roots")
        .reset_index()
    )
    keep = keep.merge(candidate_roots, on="secondary_area_id", how="left")
    keep["dedupe_policy"] = "prefer full6700_b50 over recovery39 for overlapping secondary_area_id"

    exclusions = candidates.merge(
        keep[["secondary_area_id", "keep_root"]],
        on="secondary_area_id",
        how="left",
    )
    exclusions = exclusions[exclusions["candidate_root"].ne(exclusions["keep_root"])].copy()

    keep_path = output_dir / "training_unique_area_source_policy.csv"
    exclusions_path = output_dir / "training_duplicate_area_exclusions.csv"
    candidates_path = output_dir / "training_area_source_candidates.csv"
    summary_path = output_dir / "training_unique_area_source_policy_summary.json"

    keep.to_csv(keep_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    candidates.to_csv(candidates_path, index=False)

    summary = {
        "name_filter": args.name_filter,
        "eligible_roots": int(sum(1 for item in summaries if item["status"] == "eligible")),
        "candidate_area_rows": int(len(candidates)),
        "unique_secondary_area_count": int(keep["secondary_area_id"].nunique()),
        "duplicate_area_candidate_rows_excluded": int(len(exclusions)),
        "duplicate_secondary_area_count": int(exclusions["secondary_area_id"].nunique()) if not exclusions.empty else 0,
        "policy_path": str(keep_path),
        "exclusions_path": str(exclusions_path),
        "candidates_path": str(candidates_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
