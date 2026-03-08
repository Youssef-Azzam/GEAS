from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFAULT_PROJECT_ROOT
from .reports import markdown_table, write_report


OVERHEAD_ROUTE_DATASETS: tuple[tuple[str, str, str], ...] = (
    (
        "ukpn_lv_overhead_lines",
        "LV",
        "ukpn.network_infrastructure.ukpn_lv_overhead_lines_shapefile",
    ),
    (
        "ukpn_hv_overhead_lines",
        "HV",
        "ukpn.network_infrastructure.ukpn_hv_overhead_lines_shapefile",
    ),
    (
        "ukpn_33kv_overhead_lines",
        "33kV",
        "ukpn.network_infrastructure.ukpn_33kv_overhead_lines",
    ),
    (
        "ukpn_66kv_overhead_lines",
        "66kV",
        "ukpn.network_infrastructure.ukpn_66kv_overhead_lines_shapefile",
    ),
    (
        "ukpn_132kv_overhead_lines",
        "132kV",
        "ukpn.network_infrastructure.ukpn_132kv_overhead_lines",
    ),
)


@dataclass(frozen=True)
class UpstreamEvidenceSummary:
    secondary_area_count: int
    overhead_dataset_count: int
    observed_overhead_route_rows: int
    direct_secondary_transformer_rows: int
    unmapped_primary_rows: int

    def to_record(self) -> dict[str, int]:
        return {
            "secondary_area_count": self.secondary_area_count,
            "overhead_dataset_count": self.overhead_dataset_count,
            "observed_overhead_route_rows": self.observed_overhead_route_rows,
            "direct_secondary_transformer_rows": self.direct_secondary_transformer_rows,
            "unmapped_primary_rows": self.unmapped_primary_rows,
        }


def build_overhead_route_inventory(
    canonical_ukpn_root: Path | str | None = None,
    datasets: Iterable[tuple[str, str, str]] = OVERHEAD_ROUTE_DATASETS,
) -> pd.DataFrame:
    """Inventory observed UKPN overhead route evidence.

    These rows are real above-ground route evidence where UKPN exposes them.
    They do not fill missing underground LV cable truth.
    """

    root = Path(canonical_ukpn_root) if canonical_ukpn_root is not None else DEFAULT_PROJECT_ROOT / "implementation_root" / "canonical" / "ukpn"
    rows: list[dict[str, object]] = []
    for dataset_id, voltage_level, folder_name in datasets:
        folder = root / folder_name / "snapshot=20260423T082255Z"
        parquet_files = sorted(folder.glob("*.parquet")) if folder.exists() else []
        row_count = sum(_parquet_row_count(path) for path in parquet_files)
        rows.append(
            {
                "dataset_id": dataset_id,
                "voltage_level": voltage_level,
                "source_path": str(folder),
                "exists": folder.exists(),
                "parquet_file_count": len(parquet_files),
                "observed_route_row_count": int(row_count),
                "bridge_evidence_level": "observed_overhead_route" if row_count else "missing_overhead_route_dataset",
                "usable_for_upstream_graph_context": bool(row_count),
                "usable_for_hidden_underground_lv_truth": False,
                "caveat": "Observed above-ground route evidence only; underground LV/service routes remain representative unless explicit shared cable truth exists.",
            }
        )
    return pd.DataFrame(rows)


def build_upstream_network_evidence(
    base_loads: pd.DataFrame,
    overhead_inventory: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build secondary-area upstream evidence rows for physical V3 pre-solve checks.

    This intentionally does not invent primary-secondary connectivity.  It
    records secondary transformer constraints and leaves upstream links as
    `unmapped_pending` unless a later bridge supplies stronger evidence.
    """

    if base_loads.empty:
        return pd.DataFrame(columns=_upstream_evidence_columns())
    required = {"secondary_area_id", "base_peak_kw", "transformer_kva", "base_load_quality"}
    missing = required - set(base_loads.columns)
    if missing:
        raise ValueError(f"base_loads missing required columns: {sorted(missing)}")

    frame = base_loads.copy()
    frame["base_peak_kw"] = pd.to_numeric(frame["base_peak_kw"], errors="coerce").fillna(0.0)
    frame["transformer_kva"] = pd.to_numeric(frame["transformer_kva"], errors="coerce").fillna(0.0)
    frame["secondary_site_id"] = frame.get("secondary_site_id", frame["secondary_area_id"]).astype(str)
    frame["secondary_transformer_headroom_kw"] = (frame["transformer_kva"] * 0.90 - frame["base_peak_kw"]).clip(lower=0.0)
    frame["base_load_pct_of_transformer_rating"] = (
        100.0 * frame["base_peak_kw"] / frame["transformer_kva"].where(frame["transformer_kva"] > 0)
    ).fillna(0.0)
    frame["secondary_bridge_evidence_level"] = frame.apply(_secondary_evidence_level, axis=1)
    overhead_available = bool(
        overhead_inventory is not None
        and not overhead_inventory.empty
        and pd.to_numeric(overhead_inventory.get("observed_route_row_count", 0), errors="coerce").fillna(0).sum() > 0
    )

    out = pd.DataFrame(
        {
            "secondary_area_id": frame["secondary_area_id"].astype(str),
            "secondary_site_id": frame["secondary_site_id"].astype(str),
            "secondary_transformer_kva": frame["transformer_kva"].astype(float),
            "base_peak_kw": frame["base_peak_kw"].astype(float),
            "base_load_quality": frame["base_load_quality"].astype(str),
            "utilisation_band": frame.get("utilisation_band", "").astype(str),
            "utilisation_midpoint_pct": pd.to_numeric(frame.get("utilisation_midpoint_pct", 0.0), errors="coerce").fillna(0.0),
            "base_load_pct_of_transformer_rating": frame["base_load_pct_of_transformer_rating"].astype(float),
            "secondary_transformer_headroom_kw": frame["secondary_transformer_headroom_kw"].astype(float),
            "secondary_bridge_evidence_level": frame["secondary_bridge_evidence_level"].astype(str),
            "primary_site_id": "",
            "primary_bridge_evidence_level": "unmapped_pending",
            "upstream_usage_evidence_level": "not_joined_yet",
            "overhead_route_context_available": overhead_available,
            "overhead_route_evidence_level": "observed_overhead_route_inventory" if overhead_available else "missing_or_unloaded",
            "underground_lv_truth_available": False,
            "physical_claim_level": "representative_lv_with_observed_overhead_context",
            "caveat": "Secondary constraints are usable now; primary roll-up and observed overhead context must be joined before claiming full upstream connectivity.",
        }
    )
    return out[_upstream_evidence_columns()]


def build_secondary_primary_rollup_constraints(upstream_evidence: pd.DataFrame) -> pd.DataFrame:
    if upstream_evidence.empty:
        return pd.DataFrame(columns=_rollup_columns())
    frame = upstream_evidence.copy()
    return pd.DataFrame(
        {
            "secondary_area_id": frame["secondary_area_id"],
            "secondary_site_id": frame["secondary_site_id"],
            "primary_site_id": frame["primary_site_id"],
            "primary_bridge_evidence_level": frame["primary_bridge_evidence_level"],
            "base_peak_kw": frame["base_peak_kw"],
            "secondary_transformer_kva": frame["secondary_transformer_kva"],
            "secondary_transformer_headroom_kw": frame["secondary_transformer_headroom_kw"],
            "base_load_pct_of_transformer_rating": frame["base_load_pct_of_transformer_rating"],
            "constraint_status": frame.apply(_constraint_status, axis=1),
            "constraint_caveat": frame.apply(_constraint_caveat, axis=1),
        }
    )[_rollup_columns()]


def write_upstream_network_outputs(
    report_root: Path | str | None = None,
    canonical_ukpn_root: Path | str | None = None,
    base_load_path: Path | str | None = None,
) -> dict[str, Path]:
    project_root = DEFAULT_PROJECT_ROOT
    report_root = Path(report_root) if report_root is not None else project_root / "implementation_root" / "reports" / "scenario_factory_v3"
    report_root.mkdir(parents=True, exist_ok=True)
    base_load_path = (
        Path(base_load_path)
        if base_load_path is not None
        else report_root / "base_load_calibration.parquet"
    )
    if not base_load_path.exists():
        raise FileNotFoundError(f"Missing base-load calibration table: {base_load_path}")
    base_loads = pd.read_parquet(base_load_path)
    overhead = build_overhead_route_inventory(canonical_ukpn_root)
    upstream = build_upstream_network_evidence(base_loads, overhead)
    rollup = build_secondary_primary_rollup_constraints(upstream)

    outputs = {
        "overhead_route_inventory": report_root / "overhead_route_inventory.parquet",
        "upstream_network_evidence": report_root / "upstream_network_evidence.parquet",
        "secondary_primary_rollup_constraints": report_root / "secondary_primary_rollup_constraints.parquet",
        "upstream_network_evidence_report": report_root / "upstream_network_evidence_report.md",
    }
    overhead.to_parquet(outputs["overhead_route_inventory"], index=False)
    upstream.to_parquet(outputs["upstream_network_evidence"], index=False)
    rollup.to_parquet(outputs["secondary_primary_rollup_constraints"], index=False)
    write_report(outputs["upstream_network_evidence_report"], render_upstream_network_report(upstream, overhead, rollup))
    return outputs


def render_upstream_network_report(
    upstream: pd.DataFrame,
    overhead: pd.DataFrame,
    rollup: pd.DataFrame,
) -> str:
    summary = summarize_upstream_evidence(upstream, overhead)
    overhead_view = overhead[
        [
            "dataset_id",
            "voltage_level",
            "exists",
            "parquet_file_count",
            "observed_route_row_count",
            "bridge_evidence_level",
        ]
    ] if not overhead.empty else pd.DataFrame()
    constraint_counts = (
        rollup["constraint_status"].value_counts(dropna=False).rename_axis("constraint_status").reset_index(name="count")
        if not rollup.empty
        else pd.DataFrame(columns=["constraint_status", "count"])
    )
    bridge_counts = (
        upstream["primary_bridge_evidence_level"].value_counts(dropna=False).rename_axis("primary_bridge_evidence_level").reset_index(name="count")
        if not upstream.empty
        else pd.DataFrame(columns=["primary_bridge_evidence_level", "count"])
    )
    lines = [
        "# Scenario Factory V3 Upstream Network Evidence",
        "",
        "This report applies the upstream-network rule: UKPN overhead/above-ground assets are observed route evidence where present, while hidden underground LV/service routes remain representative unless explicit shared cable truth exists.",
        "Do not claim hidden UKPN LV cable truth.",
        "",
        "## Summary",
        "",
        markdown_table(pd.DataFrame([summary.to_record()])),
        "",
        "## Observed Overhead Route Inventory",
        "",
        markdown_table(overhead_view, max_rows=20),
        "",
        "## Secondary/Primary Roll-Up Constraint Counts",
        "",
        markdown_table(constraint_counts, max_rows=20),
        "",
        "## Primary Bridge Evidence Levels",
        "",
        markdown_table(bridge_counts, max_rows=20),
        "",
        "## Engineering Meaning",
        "",
        "- Use observed overhead LV/HV/33kV/66kV/132kV route datasets as real above-ground network context where they exist.",
        "- Do not use overhead route presence to invent hidden underground LV service cable truth.",
        "- Treat secondary transformer capacity and utilisation as hard pre-solve constraints for production-like V3 scenarios.",
        "- Treat primary/grid transformer and LTDS joins as a separate bridge layer. Until that bridge is direct or explicitly evidenced, mark it as `unmapped_pending` or `spatial_proxy`.",
        "- The physical pandapower builder should consume these tables before injecting V3 base load and EV sessions.",
    ]
    return "\n".join(lines)


def summarize_upstream_evidence(upstream: pd.DataFrame, overhead: pd.DataFrame) -> UpstreamEvidenceSummary:
    observed_routes = int(pd.to_numeric(overhead.get("observed_route_row_count", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if not overhead.empty else 0
    direct_secondary = int((upstream.get("secondary_bridge_evidence_level", pd.Series(dtype=str)) == "direct_secondary_transformer_or_calibrated_load").sum()) if not upstream.empty else 0
    unmapped_primary = int((upstream.get("primary_bridge_evidence_level", pd.Series(dtype=str)) == "unmapped_pending").sum()) if not upstream.empty else 0
    return UpstreamEvidenceSummary(
        secondary_area_count=len(upstream),
        overhead_dataset_count=len(overhead),
        observed_overhead_route_rows=observed_routes,
        direct_secondary_transformer_rows=direct_secondary,
        unmapped_primary_rows=unmapped_primary,
    )


def _parquet_row_count(path: Path) -> int:
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        try:
            return int(len(pd.read_parquet(path, columns=[])))
        except Exception:
            return 0


def _secondary_evidence_level(row: pd.Series) -> str:
    if float(row.get("transformer_kva", 0.0) or 0.0) > 0 and str(row.get("secondary_site_id", "")).strip():
        return "direct_secondary_transformer_or_calibrated_load"
    if str(row.get("base_load_quality", "")).strip() in {"profile_proxy", "weak_proxy"}:
        return "profile_proxy"
    return "secondary_proxy"


def _constraint_status(row: pd.Series) -> str:
    rating = float(row.get("secondary_transformer_kva", 0.0) or 0.0)
    pct = float(row.get("base_load_pct_of_transformer_rating", 0.0) or 0.0)
    if rating <= 0:
        return "missing_secondary_transformer_rating"
    if pct >= 100:
        return "base_load_exceeds_transformer_rating"
    if pct >= 90:
        return "near_secondary_transformer_limit"
    return "secondary_constraint_available"


def _constraint_caveat(row: pd.Series) -> str:
    status = _constraint_status(row)
    if status == "secondary_constraint_available":
        return "Secondary transformer/base-load constraint can be used by the V3 physical PF builder."
    if status == "near_secondary_transformer_limit":
        return "Area is already close to secondary transformer capacity before EV injection; V3 scenarios need careful EV caps."
    if status == "base_load_exceeds_transformer_rating":
        return "Base-load calibration exceeds transformer rating; quarantine or repair before production PF."
    return "Transformer rating missing; no production claim without imputation flag."


def _upstream_evidence_columns() -> list[str]:
    return [
        "secondary_area_id",
        "secondary_site_id",
        "secondary_transformer_kva",
        "base_peak_kw",
        "base_load_quality",
        "utilisation_band",
        "utilisation_midpoint_pct",
        "base_load_pct_of_transformer_rating",
        "secondary_transformer_headroom_kw",
        "secondary_bridge_evidence_level",
        "primary_site_id",
        "primary_bridge_evidence_level",
        "upstream_usage_evidence_level",
        "overhead_route_context_available",
        "overhead_route_evidence_level",
        "underground_lv_truth_available",
        "physical_claim_level",
        "caveat",
    ]


def _rollup_columns() -> list[str]:
    return [
        "secondary_area_id",
        "secondary_site_id",
        "primary_site_id",
        "primary_bridge_evidence_level",
        "base_peak_kw",
        "secondary_transformer_kva",
        "secondary_transformer_headroom_kw",
        "base_load_pct_of_transformer_rating",
        "constraint_status",
        "constraint_caveat",
    ]
