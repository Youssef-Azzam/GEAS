from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_ROOT = Path("implementation_root/topology/phase3_9")
OUTPUT_ROOT = Path("implementation_root/label_bank")
DESIGN_JSON = OUTPUT_ROOT / "phase39_small_expansion_design.json"
DESIGN_MD = OUTPUT_ROOT / "phase39_small_expansion_design.md"


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    containers = pd.read_parquet(PHASE39_ROOT / "snapshot=phase39_3_public_ev_moderate_010" / "secondary_area_containers.parquet")
    history = build_history()
    selected = select_areas(containers, history)
    design = build_design(selected)
    DESIGN_JSON.write_text(json.dumps(clean_value(design), indent=2, allow_nan=False), encoding="utf-8")
    DESIGN_MD.write_text(markdown(design), encoding="utf-8")
    print(f"selected_area_count={len(design['selected_areas'])}")
    print(f"output={DESIGN_JSON}")


def build_history() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for snapshot_dir in PHASE39_ROOT.glob("snapshot=*"):
        base_path = snapshot_dir / "base_powerflow_results.parquet"
        cand_path = snapshot_dir / "topology_candidates.parquet"
        if not base_path.exists() or not cand_path.exists():
            continue
        base = pd.read_parquet(base_path)
        candidates = pd.read_parquet(cand_path)
        merged = candidates.merge(
            base[[
                "topology_candidate_id",
                "secondary_area_id",
                "qa_pass",
                "failure_reason",
                "line_loading_max_percent",
                "trafo_loading_max_percent",
                "v_min_pu",
            ]],
            on=["topology_candidate_id", "secondary_area_id"],
            how="left",
        )
        merged["snapshot_id"] = snapshot_dir.name.removeprefix("snapshot=")
        rows.append(merged)
    if not rows:
        return pd.DataFrame(columns=["secondary_area_id"])
    hist = pd.concat(rows, ignore_index=True)
    hist["qa_pass"] = hist["qa_pass"].fillna(False).astype(bool)
    hist["failure_reason"] = hist["failure_reason"].fillna("").astype(str)
    grouped = hist.groupby("secondary_area_id").agg(
        historical_candidate_count=("topology_candidate_id", "nunique"),
        historical_qa_pass_candidate_count=("qa_pass", "sum"),
        historical_public_ev_count=("public_ev_count", "max"),
        historical_line_loading_max_percent=("line_loading_max_percent", "max"),
        historical_trafo_loading_max_percent=("trafo_loading_max_percent", "max"),
        historical_v_min_pu=("v_min_pu", "min"),
        historical_failure_reasons=("failure_reason", lambda s: sorted({item for item in s.astype(str) if item})),
        historical_snapshots=("snapshot_id", lambda s: sorted(set(s.astype(str)))),
    ).reset_index()
    return grouped


def select_areas(containers: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    frame = containers.merge(history, on="secondary_area_id", how="left")
    frame["public_ev_count"] = pd.to_numeric(frame["public_ev_count"], errors="coerce").fillna(0)
    frame["customer_count"] = pd.to_numeric(frame["customer_count"], errors="coerce").fillna(0)
    frame["uprn_count"] = pd.to_numeric(frame["uprn_count"], errors="coerce").fillna(0)
    frame["building_count"] = pd.to_numeric(frame["building_count"], errors="coerce").fillna(0)
    frame["onan_kva_total"] = pd.to_numeric(frame["onan_kva_total"], errors="coerce").fillna(0)
    for column in ["central_london_like", "meshed_lv_required_review", "review_required", "redacted_or_missing_source"]:
        frame[column] = frame.get(column, False)
        frame[column] = frame[column].fillna(False).astype(bool)
    frame["central_dense_caveat"] = frame["central_london_like"] | frame["meshed_lv_required_review"]
    frame["historical_qa_pass_candidate_count"] = pd.to_numeric(frame["historical_qa_pass_candidate_count"], errors="coerce").fillna(0)
    frame["historical_line_loading_max_percent"] = pd.to_numeric(frame["historical_line_loading_max_percent"], errors="coerce")
    frame["historical_trafo_loading_max_percent"] = pd.to_numeric(frame["historical_trafo_loading_max_percent"], errors="coerce")

    selected: list[pd.DataFrame] = []
    used: set[str] = set()

    def add(bucket: str, reason: str, pool: pd.DataFrame, count: int, sort_fields: list[str], ascending: list[bool]) -> None:
        nonlocal selected, used
        if count <= 0 or pool.empty:
            return
        working = pool[~pool["secondary_area_id"].astype(str).isin(used)].copy()
        if working.empty:
            return
        picked = working.sort_values(sort_fields, ascending=ascending).head(count).copy()
        picked["selection_bucket"] = bucket
        picked["reason_selected"] = reason
        used.update(picked["secondary_area_id"].astype(str).tolist())
        selected.append(picked)

    pass_history = frame["historical_qa_pass_candidate_count"].gt(0)
    observed_rating = frame["onan_kva_total"].gt(0) & ~frame["transformer_rating_source"].fillna("").astype(str).str.contains("missing|unknown|inferred", case=False, regex=True)
    manageable = frame["review_required"].eq(False) & frame["redacted_or_missing_source"].eq(False) & observed_rating

    add(
        "central_dense_caveat_limited",
        "Limited central-dense representative radial caveat coverage; selected only where prior Phase 3.9 QA evidence exists and the caveat will remain explicit.",
        frame[frame["central_dense_caveat"] & observed_rating & pass_history],
        2,
        ["historical_qa_pass_candidate_count", "public_ev_count", "customer_count", "secondary_area_id"],
        [False, True, False, True],
    )
    add(
        "no_public_ev_baseline_control",
        "No-public-EV control area for base/current scenario separation.",
        frame[frame["public_ev_count"].eq(0) & manageable],
        4,
        ["historical_qa_pass_candidate_count", "customer_count", "uprn_count", "secondary_area_id"],
        [False, False, False, True],
    )
    add(
        "low_public_ev",
        "Low public-EV count with manageable topology metadata.",
        frame[frame["public_ev_count"].eq(1) & manageable & ~frame["central_dense_caveat"]],
        5,
        ["historical_qa_pass_candidate_count", "customer_count", "uprn_count", "secondary_area_id"],
        [False, True, True, True],
    )
    add(
        "moderate_public_ev",
        "Moderate public-EV count, excluding high-EV/central-dense stress until QA proves otherwise.",
        frame[frame["public_ev_count"].between(2, 5) & manageable & ~frame["central_dense_caveat"]],
        5,
        ["historical_qa_pass_candidate_count", "public_ev_count", "customer_count", "secondary_area_id"],
        [False, True, True, True],
    )
    add(
        "transformer_constrained_probe",
        "Transformer-constrained probe selected from high utilisation, low rating headroom, or prior transformer overload evidence.",
        frame[
            manageable
            & (
                frame["utilisation_band"].fillna("").astype(str).isin(["60-80%", "80-100%", ">100%"])
                | frame["historical_trafo_loading_max_percent"].gt(85)
                | ((frame["customer_count"] / frame["onan_kva_total"].replace(0, pd.NA)).gt(0.35))
            )
        ],
        2,
        ["historical_trafo_loading_max_percent", "customer_count", "onan_kva_total", "secondary_area_id"],
        [False, False, True, True],
    )
    add(
        "line_constrained_probe",
        "Line-constrained probe selected from prior line-loading evidence or high road/building complexity.",
        frame[
            manageable
            & (
                frame["historical_line_loading_max_percent"].gt(85)
                | frame["road_edge_count"].fillna(0).astype(float).gt(frame["road_edge_count"].fillna(0).astype(float).quantile(0.85))
            )
        ],
        2,
        ["historical_line_loading_max_percent", "road_edge_count", "building_count", "secondary_area_id"],
        [False, False, False, True],
    )

    result = pd.concat(selected, ignore_index=True).drop_duplicates("secondary_area_id")
    if len(result) < 20:
        fallback = frame[manageable & ~frame["secondary_area_id"].astype(str).isin(set(result["secondary_area_id"].astype(str)))]
        fallback = fallback.sort_values(["public_ev_count", "customer_count", "secondary_area_id"], ascending=[True, False, True]).head(20 - len(result)).copy()
        fallback["selection_bucket"] = "fallback_diversity_fill"
        fallback["reason_selected"] = "Fallback fill to reach the minimum 20-area small-expansion design without using full London."
        result = pd.concat([result, fallback], ignore_index=True)
    return result.head(20)


def build_design(selected: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for row in selected.to_dict(orient="records"):
        rows.append({
            "secondary_area_id": row.get("secondary_area_id"),
            "public_ev_count": int(row.get("public_ev_count") or 0),
            "transformer_rating_source": row.get("transformer_rating_source") or row.get("onan_kva_source"),
            "central_dense_caveat": bool(row.get("central_dense_caveat")),
            "historical_qa_pass_candidate_count": int(row.get("historical_qa_pass_candidate_count") or 0),
            "qa_pass_candidate_count": int(row.get("historical_qa_pass_candidate_count") or 0),
            "selection_bucket": row.get("selection_bucket"),
            "reason_selected": row.get("reason_selected"),
            "utilisation_band": row.get("utilisation_band"),
            "onan_kva_total": clean_value(row.get("onan_kva_total")),
            "customer_count": clean_value(row.get("customer_count")),
            "review_required": bool(row.get("review_required")),
        })
    return {
        "artifact": "phase39_small_expansion_design",
        "selected_area_count": len(rows),
        "area_limit_policy": "20 secondary areas selected; not full London.",
        "phase3_9_source_snapshot_for_selection": "phase39_3_public_ev_moderate_010",
        "high_public_ev_policy": "High public-EV pressure is excluded unless a generated topology candidate for that area passes Phase 3.9 QA.",
        "selected_secondary_area_ids": [row["secondary_area_id"] for row in rows],
        "bucket_counts": dict(pd.Series([row["selection_bucket"] for row in rows]).value_counts()),
        "selected_areas": rows,
    }


def markdown(design: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Small Label-Bank Expansion Design",
        "",
        f"- Selected secondary areas: {design['selected_area_count']}",
        f"- Area limit policy: {design['area_limit_policy']}",
        f"- High-public-EV policy: {design['high_public_ev_policy']}",
        "",
        "## Bucket Counts",
        "",
    ]
    for bucket, count in design["bucket_counts"].items():
        lines.append(f"- `{bucket}`: {count}")
    lines.extend([
        "",
        "## Selected Areas",
        "",
        "| Secondary area | EV count | Rating source | Central dense | Historical QA-pass candidates | Bucket | Reason |",
        "| --- | ---: | --- | --- | ---: | --- | --- |",
    ])
    for row in design["selected_areas"]:
        lines.append(
            f"| `{row['secondary_area_id']}` | {row['public_ev_count']} | {row['transformer_rating_source']} | "
            f"{row['central_dense_caveat']} | {row['historical_qa_pass_candidate_count']} | `{row['selection_bucket']}` | {row['reason_selected']} |"
        )
    return "\n".join(lines) + "\n"


def clean_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(clean_value(key)): clean_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_value(item) for item in value]
    if isinstance(value, tuple):
        return [clean_value(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


if __name__ == "__main__":
    main()
