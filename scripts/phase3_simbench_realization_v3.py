from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd
import pandapower as pp
import pyarrow.dataset as ds

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD_REPO_ROOT = REPO_ROOT.parent / "grid-ev-advisory"
SIMBENCH_RAW_ROOT = REPO_ROOT / "raw" / "simbench" / "1-complete_data-mixed-all"

if str(OLD_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(OLD_REPO_ROOT))

from offline.build_net import BuildNet, validate_net_sanity  # type: ignore  # noqa: E402
from offline.simbench_csv.read_tables import ReadAllTables  # type: ignore  # noqa: E402


MATCH_WEIGHTS = {
    "voltage_class_score": 0.20,
    "demand_scale_score": 0.20,
    "transformer_capacity_score": 0.20,
    "topology_richness_score": 0.15,
    "load_class_score": 0.10,
    "headroom_proxy_score": 0.15,
}
TOP_K_SIMBENCH = 5
TOP_K_BUSES = 6
HEADROOM_V_MIN = 0.95
HEADROOM_LOADING_MAX = 100.0
DEFAULT_PF = 0.95
TOP_NETWORKS_FOR_PLACEMENT = 4
TOP_SINGLE_BUS_TRIALS = 8
TOP_PAIR_TRIALS = 10


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_parent(path)
    path.write_text(text, encoding="utf-8")


def load_parquet_dir(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return ds.dataset(path, format="parquet").to_table(columns=columns).to_pandas()


def parse_root_network_id(subnet: Any) -> str | None:
    text = "" if pd.isna(subnet) else str(subnet).strip()
    if not text:
        return None
    if "_LV" in text and text.endswith("_eq"):
        return text.split("_LV")[0]
    if "_Feeder" in text:
        return text.split("_Feeder")[0]
    if "_MV" in text:
        parts = re.findall(r"(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)", text)
        return parts[-1] if parts else text
    direct = re.match(r"^(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)$", text)
    if direct:
        return direct.group(1)
    parts = re.findall(r"(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)", text)
    return parts[0] if parts else text


def classify_voltage_class(kv: Any) -> str:
    if pd.isna(kv):
        return "unknown"
    kv = float(kv)
    if kv <= 0.6:
        return "LV"
    if kv <= 35.0:
        return "MV"
    if kv <= 150.0:
        return "HV"
    return "EHV"


def bounded_similarity(a: Any, b: Any) -> float:
    if pd.isna(a) or pd.isna(b):
        return 0.5
    denom = max(abs(float(a)), abs(float(b)), 1.0)
    return max(0.0, 1.0 - abs(float(a) - float(b)) / denom)


def log_similarity(a: Any, b: Any) -> float:
    if pd.isna(a) or pd.isna(b):
        return 0.5
    al = float(np.log1p(max(float(a), 0.0)))
    bl = float(np.log1p(max(float(b), 0.0)))
    denom = max(al, bl, 1.0)
    return max(0.0, 1.0 - abs(al - bl) / denom)


def load_class_score(ukpn_load_class: str, simbench_load_class: str) -> float:
    if ukpn_load_class == simbench_load_class:
        return 1.0
    relaxed = {
        ("urban", "mixed"),
        ("urban", "semiurban"),
        ("semiurban", "urban"),
        ("semiurban", "mixed"),
        ("urban_primary", "urban"),
        ("urban_primary", "mixed"),
        ("rural", "semiurban"),
    }
    if (ukpn_load_class, simbench_load_class) in relaxed:
        return 0.8
    if simbench_load_class == "unknown":
        return 0.5
    return 0.3


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]).replace("\n", " ") for col in columns) + " |")
    return "\n".join(lines)


def infer_simbench_load_class(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return "unknown"
    text = " ".join(sorted(values.unique()))
    if "lv_urban" in text:
        return "urban"
    if "lv_semiurb" in text:
        return "semiurban"
    if "lv_rural" in text:
        return "rural"
    if any(item.startswith("G") for item in values.unique()):
        return "commercial"
    if any(item.startswith("L") for item in values.unique()):
        return "industrial"
    return "mixed"


def build_simbench_network_features() -> pd.DataFrame:
    node = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_node")
    line = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_line")
    trafo = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_transformer")
    trafo_type = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_transformer_type")
    load = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_load")

    for frame in [node, line, trafo, load]:
        frame["simbench_network_id"] = frame["subnet"].map(parse_root_network_id)

    trafo = trafo.merge(
        trafo_type[["transformer_type_id", "s_r_mva", "vm_hv_kv", "vm_lv_kv"]],
        on="transformer_type_id",
        how="left",
    )
    trafo["simbench_network_id"] = trafo["subnet"].map(parse_root_network_id)

    node_rollup = node.groupby("simbench_network_id", dropna=False).agg(
        n_buses=("node_id", "nunique"),
        node_voltage_kv=("vm_r", "median"),
    ).reset_index()
    line_rollup = line.groupby("simbench_network_id", dropna=False).agg(
        n_lines=("line_id", "nunique"),
        total_line_length_km=("length_km", "sum"),
    ).reset_index()
    trafo_rollup = trafo.groupby("simbench_network_id", dropna=False).agg(
        n_transformers=("transformer_id", "nunique"),
        transformer_capacity_total_kva=("s_r_mva", lambda s: s.fillna(0).sum() * 1000.0),
        transformer_capacity_min_kva=("s_r_mva", lambda s: s.fillna(0).min() * 1000.0),
        transformer_capacity_median_kva=("s_r_mva", lambda s: s.fillna(0).median() * 1000.0),
        transformer_capacity_max_kva=("s_r_mva", lambda s: s.fillna(0).max() * 1000.0),
        lv_voltage_kv=("vm_lv_kv", "median"),
        hv_voltage_kv=("vm_hv_kv", "median"),
    ).reset_index()
    load_rollup = load.groupby("simbench_network_id", dropna=False).agg(
        load_count=("load_id", "nunique"),
        connected_load_total_kw=("p_load_mw", lambda s: s.fillna(0).sum() * 1000.0),
        connected_load_total_kva=("s_r_mva", lambda s: s.fillna(0).sum() * 1000.0),
        avg_load_kva=("s_r_mva", lambda s: s.fillna(0).mean() * 1000.0),
        load_class_proxy=("profile_id", infer_simbench_load_class),
    ).reset_index()

    features = node_rollup.merge(line_rollup, on="simbench_network_id", how="left")
    features = features.merge(trafo_rollup, on="simbench_network_id", how="left")
    features = features.merge(load_rollup, on="simbench_network_id", how="left")
    features = features.fillna(
        {
            "n_lines": 0,
            "total_line_length_km": 0.0,
            "n_transformers": 0,
            "transformer_capacity_total_kva": 0.0,
            "transformer_capacity_min_kva": 0.0,
            "transformer_capacity_median_kva": 0.0,
            "transformer_capacity_max_kva": 0.0,
            "load_count": 0,
            "connected_load_total_kw": 0.0,
            "connected_load_total_kva": 0.0,
            "avg_load_kva": 0.0,
            "load_class_proxy": "unknown",
        }
    )
    features = features[(features["simbench_network_id"].notna()) & (features["n_buses"] >= 20) & (features["n_transformers"] >= 1)].copy()
    features["network_voltage_kv"] = np.where(
        features["simbench_network_id"].astype(str).str.startswith("LV"),
        0.4,
        np.where(
            features["simbench_network_id"].astype(str).str.startswith("MV"),
            features["lv_voltage_kv"].fillna(features["node_voltage_kv"]),
            features["node_voltage_kv"],
        ),
    )
    features["voltage_class"] = features["network_voltage_kv"].map(classify_voltage_class)
    features["customer_density_proxy"] = features["load_count"] / features["n_buses"].replace({0: np.nan})
    features["topology_size_proxy"] = features["n_buses"] + 0.5 * features["n_lines"] + 2.0 * features["n_transformers"]
    features["transformer_capacity_distribution"] = features.apply(
        lambda row: f"min={row['transformer_capacity_min_kva']:.0f};median={row['transformer_capacity_median_kva']:.0f};max={row['transformer_capacity_max_kva']:.0f}",
        axis=1,
    )
    return features.sort_values(["voltage_class", "topology_size_proxy", "simbench_network_id"], ascending=[True, False, True]).reset_index(drop=True)


def build_ukpn_context_features() -> pd.DataFrame:
    crosswalk = pd.read_csv(REPO_ROOT / "bridge" / "depot_identity_crosswalk_final_v2.csv")
    ukpn_final = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_ukpn_final_v2.csv")
    ukpn_candidates = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_ukpn_candidates_v2.csv")

    top_detail = (
        ukpn_candidates.sort_values(["depot_name", "final_score"], ascending=[True, False])
        .groupby("depot_name", dropna=False)
        .head(1)
        .copy()
    )
    for col in [
        "candidate_key",
        "candidate_area",
        "transformer_count",
        "customer_count",
        "max_true_peak_kw",
        "firm_capacity_kva",
        "candidate_capacity_source",
    ]:
        if col not in top_detail.columns:
            top_detail[col] = pd.NA
    context = ukpn_final.merge(
        crosswalk[
            [
                "depot_name",
                "depot_id",
                "power_meter_site_id",
                "connection_point_kva",
                "chargepoint_count",
                "total_chargepoint_kw",
                "vehicle_count_assigned",
                "confidence",
                "review_status",
            ]
        ].rename(columns={"confidence": "identity_confidence", "review_status": "identity_review_status"}),
        on=["depot_name", "depot_id", "power_meter_site_id"],
        how="left",
    )
    context = context.merge(
        top_detail[
            [
                "depot_name",
                "candidate_key",
                "candidate_area",
                "transformer_count",
                "customer_count",
                "max_true_peak_kw",
                "firm_capacity_kva",
                "candidate_capacity_source",
            ]
        ],
        left_on=["depot_name", "chosen_ukpn_candidate"],
        right_on=["depot_name", "candidate_key"],
        how="left",
    )
    for base_col in ["candidate_area", "transformer_count", "customer_count", "max_true_peak_kw", "firm_capacity_kva", "candidate_capacity_source"]:
        if base_col not in context.columns:
            if f"{base_col}_x" in context.columns:
                context[base_col] = context[f"{base_col}_x"]
            elif f"{base_col}_y" in context.columns:
                context[base_col] = context[f"{base_col}_y"]
            else:
                context[base_col] = pd.NA
    context["depot_max_capacity_kva"] = context[["connection_point_kva", "total_chargepoint_kw"]].apply(
        lambda row: max(
            [v for v in [row["connection_point_kva"], (row["total_chargepoint_kw"] / DEFAULT_PF if pd.notna(row["total_chargepoint_kw"]) else np.nan)] if pd.notna(v)],
            default=np.nan,
        ),
        axis=1,
    )
    context["peak_demand_kw_proxy"] = context["max_true_peak_kw"].fillna(context["candidate_capacity_kva"] * 0.45)
    context["peak_demand_kw_proxy"] = context[["peak_demand_kw_proxy", "depot_max_capacity_kva"]].max(axis=1, skipna=True)
    context["customer_count_proxy"] = context["customer_count"].combine_first(context["vehicle_count_assigned"]).combine_first(context["chargepoint_count"])
    transformer_defaults = pd.Series(np.where(context["candidate_class"] == "primary", 2, 1), index=context.index)
    context["transformer_count_proxy"] = context["transformer_count"].combine_first(transformer_defaults)
    context["transformer_capacity_proxy_kva"] = context["firm_capacity_kva"].fillna(context["candidate_capacity_kva"])
    context["ukpn_load_class_proxy"] = np.where(
        context["candidate_class"] == "primary",
        "urban_primary",
        np.where(
            context["candidate_area"] == "LPN",
            "urban",
            np.where(context["candidate_area"] == "SPN", "semiurban", np.where(context["candidate_area"] == "EPN", "rural", "mixed")),
        ),
    )
    context["target_voltage_class"] = np.where(
        (context["candidate_class"] == "primary") | (context["depot_max_capacity_kva"] > 1500.0),
        "MV",
        "LV",
    )
    context["ukpn_context_id"] = context.apply(
        lambda row: f"ukpn_ctx_depot_{int(row['depot_id'])}_{str(row['candidate_id']).replace(':', '_')}",
        axis=1,
    )
    cols = [
        "ukpn_context_id",
        "depot_name",
        "depot_id",
        "power_meter_site_id",
        "lat",
        "lon",
        "candidate_id",
        "candidate_class",
        "candidate_name",
        "candidate_area",
        "candidate_voltage_kv",
        "candidate_capacity_kva",
        "depot_max_capacity_kva",
        "peak_demand_kw_proxy",
        "customer_count_proxy",
        "transformer_count_proxy",
        "transformer_capacity_proxy_kva",
        "ukpn_load_class_proxy",
        "target_voltage_class",
        "confidence",
        "review_status",
        "identity_confidence",
        "identity_review_status",
        "raw_top_margin",
    ]
    return context[cols].rename(columns={"candidate_id": "ukpn_site_id", "candidate_class": "ukpn_class"}).sort_values("depot_name").reset_index(drop=True)


def family_bucket(network_id: Any) -> str:
    text = "" if pd.isna(network_id) else str(network_id)
    if "." in text:
        return text.split(".")[0]
    return text


def topology_requirement(context_row: pd.Series) -> float:
    customer = float(context_row["customer_count_proxy"])
    depot_kva = float(context_row["depot_max_capacity_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    base = max(120.0, customer * 3.4 + depot_kva * 0.32 + peak_kw * 0.06)
    if str(context_row["ukpn_class"]) == "primary":
        base = max(base, 280.0)
    if str(context_row["ukpn_load_class_proxy"]) == "urban":
        base *= 1.10
    if str(context_row["ukpn_load_class_proxy"]) == "semiurban":
        base *= 0.95
    return float(base)


def required_surrogate_kw(context_row: pd.Series) -> float:
    depot_kva = float(context_row["depot_max_capacity_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    if str(context_row["ukpn_class"]) == "primary":
        return float(max(peak_kw * 0.95, depot_kva * 2.2))
    return float(max(peak_kw * 0.8, depot_kva * 1.45))


def required_transformer_kva(context_row: pd.Series) -> float:
    depot_kva = float(context_row["depot_max_capacity_kva"])
    transformer_proxy = float(context_row["transformer_capacity_proxy_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    if str(context_row["ukpn_class"]) == "primary":
        return float(max(transformer_proxy * 0.75, peak_kw * 1.6, depot_kva * 3.0))
    return float(max(transformer_proxy * 0.65, peak_kw * 1.25, depot_kva * 2.2, 500.0))


def voltage_realization_score_v3(target_voltage_class: str, simbench_voltage_class: str, depot_kva: float) -> float:
    if target_voltage_class == "LV":
        if depot_kva <= 90.0:
            return {"LV": 1.0, "MV": 0.62, "HV": 0.10, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        if depot_kva <= 180.0:
            return {"LV": 0.92, "MV": 0.82, "HV": 0.12, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        if depot_kva <= 320.0:
            return {"LV": 0.80, "MV": 1.0, "HV": 0.15, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        return {"LV": 0.45, "MV": 1.0, "HV": 0.35, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
    if target_voltage_class == "MV":
        return {"LV": 0.30, "MV": 1.0, "HV": 0.72, "EHV": 0.10}.get(simbench_voltage_class, 0.0)
    if target_voltage_class == simbench_voltage_class:
        return 1.0
    return 0.35


def topology_richness_score_v3(context_row: pd.Series, candidate_row: pd.Series) -> float:
    desired = topology_requirement(context_row)
    richness = float(candidate_row["topology_size_proxy"])
    ratio = richness / max(desired, 1.0)
    if ratio >= 1.3:
        return 1.0
    if ratio >= 1.0:
        return 0.90 + min((ratio - 1.0) / 0.3, 1.0) * 0.10
    if ratio >= 0.75:
        return 0.60 + (ratio - 0.75) / 0.25 * 0.30
    return max(0.15, ratio * 0.80)


def headroom_proxy_score_v3(context_row: pd.Series, candidate_row: pd.Series) -> float:
    required = float(context_row["depot_max_capacity_kva"]) * 1.10
    available = float(candidate_row["transformer_capacity_total_kva"]) - float(candidate_row["connected_load_total_kva"]) / DEFAULT_PF
    ratio = available / max(required, 1.0)
    if ratio >= 2.0:
        return 1.0
    if ratio >= 1.25:
        return 0.88 + min((ratio - 1.25) / 0.75, 1.0) * 0.12
    if ratio >= 1.0:
        return 0.72 + (ratio - 1.0) / 0.25 * 0.16
    if ratio >= 0.8:
        return 0.45 + (ratio - 0.8) / 0.2 * 0.27
    return max(0.05, ratio * 0.55)


def structural_penalty_v3(context_row: pd.Series, candidate_row: pd.Series) -> tuple[float, list[str]]:
    penalties = 0.0
    reasons: list[str] = []
    depot_kva = float(context_row["depot_max_capacity_kva"])
    customer = float(context_row["customer_count_proxy"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    trafo_total = float(candidate_row["transformer_capacity_total_kva"])
    topology = float(candidate_row["topology_size_proxy"])
    voltage_class = str(candidate_row["voltage_class"])
    family = family_bucket(candidate_row["simbench_network_id"])

    if voltage_class == "LV" and depot_kva >= 120.0 and topology < 200.0:
        penalties += 0.12
        reasons.append("lv_topology_too_small")
    if voltage_class == "LV" and max(customer, peak_kw / 10.0) >= 45.0 and topology < 230.0:
        penalties += 0.08
        reasons.append("urban_context_richer_than_candidate")
    if voltage_class == "LV" and trafo_total < max(630.0, depot_kva * 2.4):
        penalties += 0.10
        reasons.append("lv_transformer_capacity_low")
    if family in {"LV4", "LV6"} and depot_kva >= 120.0:
        penalties += 0.08
        reasons.append("tiny_lv_family_penalty")
    if voltage_class == "MV" and depot_kva <= 80.0 and str(context_row["ukpn_load_class_proxy"]) != "urban_primary":
        penalties += 0.04
        reasons.append("mv_for_small_depot_penalty")
    return penalties, reasons


def global_consistency_select_v3(candidates: pd.DataFrame, ukpn_context: pd.DataFrame) -> pd.DataFrame:
    usage_by_family: Counter[str] = Counter()
    usage_by_network: Counter[str] = Counter()
    final_rows: list[pd.Series] = []
    rows: list[pd.Series] = []
    for _, context in ukpn_context.sort_values(["depot_max_capacity_kva", "peak_demand_kw_proxy"], ascending=[False, False]).iterrows():
        subset = candidates[candidates["ukpn_context_id"] == context["ukpn_context_id"]].copy()
        if subset.empty:
            continue
        subset["family_bucket"] = subset["simbench_network_id"].map(family_bucket)
        subset["global_consistency_penalty"] = subset.apply(
            lambda row: (
                usage_by_family[str(row["family_bucket"])] * (0.09 if row["topology_size_proxy"] < 220.0 else 0.04)
                + usage_by_network[str(row["simbench_network_id"])] * 0.05
            ),
            axis=1,
        )
        subset["selection_score"] = subset["similarity_score"] - subset["global_consistency_penalty"]
        subset = subset.sort_values(["selection_score", "similarity_score", "simbench_network_id"], ascending=[False, False, True]).reset_index(drop=True)
        top_score = float(subset.iloc[0]["selection_score"])
        top_family = str(subset.iloc[0]["family_bucket"])
        distinct_subset = subset[subset["family_bucket"].astype(str) != top_family]
        second_score = float(distinct_subset.iloc[0]["selection_score"]) if not distinct_subset.empty else float("nan")
        raw_margin = top_score - (second_score if math.isfinite(second_score) else 0.0)
        subset["selection_rank"] = range(1, len(subset) + 1)
        subset["selection_top_margin"] = raw_margin
        selected = subset.iloc[0].copy()
        usage_by_family[str(selected["family_bucket"])] += 1
        usage_by_network[str(selected["simbench_network_id"])] += 1
        final_rows.append(selected)
        rows.append(subset)
    if rows:
        updated = pd.concat(rows, ignore_index=True)
    else:
        updated = candidates.copy()
        updated["selection_score"] = updated["similarity_score"]
        updated["selection_rank"] = updated["rank"]
        updated["selection_top_margin"] = pd.NA
    final = pd.DataFrame(final_rows).sort_values("depot_name").reset_index(drop=True) if final_rows else pd.DataFrame()
    return updated, final


def score_ukpn_to_simbench_v3(ukpn_context: pd.DataFrame, simbench_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    pool = simbench_features.copy()
    for _, context in ukpn_context.iterrows():
        demand_target_kw = required_surrogate_kw(context)
        transformer_target_kva = required_transformer_kva(context)
        for _, sb in pool.iterrows():
            family = family_bucket(sb["simbench_network_id"])
            comp = {
                "voltage_class_score": voltage_realization_score_v3(str(context["target_voltage_class"]), str(sb["voltage_class"]), float(context["depot_max_capacity_kva"])),
                "demand_scale_score": log_similarity(demand_target_kw, sb["connected_load_total_kw"]),
                "transformer_capacity_score": float(np.mean([log_similarity(transformer_target_kva, sb["transformer_capacity_total_kva"]), bounded_similarity(context["transformer_count_proxy"], sb["n_transformers"])])),
                "topology_richness_score": topology_richness_score_v3(context, sb),
                "load_class_score": load_class_score(str(context["ukpn_load_class_proxy"]), str(sb["load_class_proxy"])),
                "headroom_proxy_score": headroom_proxy_score_v3(context, sb),
            }
            base_score = sum(MATCH_WEIGHTS[k] * comp[k] for k in MATCH_WEIGHTS)
            structural_penalty, structural_reasons = structural_penalty_v3(context, sb)
            final_score = max(0.0, base_score - structural_penalty)
            rows.append(
                {
                    "ukpn_context_id": context["ukpn_context_id"],
                    "depot_name": context["depot_name"],
                    "depot_id": context["depot_id"],
                    "power_meter_site_id": context["power_meter_site_id"],
                    "ukpn_site_id": context["ukpn_site_id"],
                    "ukpn_class": context["ukpn_class"],
                    "simbench_network_id": sb["simbench_network_id"],
                    "family_bucket": family,
                    "rank": 0,
                    "similarity_score": final_score,
                    "base_similarity_score": base_score,
                    "structural_penalty": structural_penalty,
                    "matching_method": "weighted_engineering_match_v3",
                    "rationale": f"{context['target_voltage_class']} target, depot {float(context['depot_max_capacity_kva']):.0f} kVA, proxy peak {float(context['peak_demand_kw_proxy']):.0f} kW, candidate {sb['voltage_class']} with {float(sb['n_buses']):.0f} buses",
                    "voltage_class_score": comp["voltage_class_score"],
                    "demand_scale_score": comp["demand_scale_score"],
                    "transformer_capacity_score": comp["transformer_capacity_score"],
                    "topology_richness_score": comp["topology_richness_score"],
                    "load_class_score": comp["load_class_score"],
                    "headroom_proxy_score": comp["headroom_proxy_score"],
                    "transformer_capacity_total_kva": sb["transformer_capacity_total_kva"],
                    "transformer_capacity_max_kva": sb["transformer_capacity_max_kva"],
                    "connected_load_total_kw": sb["connected_load_total_kw"],
                    "topology_size_proxy": sb["topology_size_proxy"],
                    "voltage_class": sb["voltage_class"],
                    "structural_reasons": ";".join(structural_reasons),
                    "review_status": "accepted",
                    "notes": "v3 realization candidate from full mixed-all SimBench pool",
                }
            )
    candidates = pd.DataFrame(rows).sort_values(["ukpn_context_id", "similarity_score", "topology_size_proxy", "simbench_network_id"], ascending=[True, False, False, True]).reset_index(drop=True)
    candidates["rank"] = candidates.groupby("ukpn_context_id").cumcount() + 1
    raw_top = candidates.groupby("ukpn_context_id")["similarity_score"].max().reset_index(name="raw_top_score")
    raw_second = (
        candidates.groupby("ukpn_context_id")
        .apply(
            lambda frame: (
                frame.loc[frame["family_bucket"].astype(str) != str(frame.sort_values(["similarity_score", "topology_size_proxy"], ascending=[False, False]).iloc[0]["family_bucket"]), "similarity_score"].iloc[0]
                if len(frame.loc[frame["family_bucket"].astype(str) != str(frame.sort_values(["similarity_score", "topology_size_proxy"], ascending=[False, False]).iloc[0]["family_bucket"]), "similarity_score"]) > 0
                else np.nan
            )
        )
        .reset_index(name="raw_second_score")
    )
    raw_top = raw_top.merge(raw_second, on="ukpn_context_id", how="left")
    raw_top["raw_top_margin"] = raw_top["raw_top_score"].fillna(0.0) - raw_top["raw_second_score"].fillna(0.0)
    candidates = candidates.merge(raw_top[["ukpn_context_id", "raw_top_margin"]], on="ukpn_context_id", how="left")
    candidates["raw_rank"] = candidates["rank"]
    candidates = (
        candidates.sort_values(["ukpn_context_id", "similarity_score", "topology_size_proxy", "simbench_network_id"], ascending=[True, False, False, True])
        .groupby(["ukpn_context_id", "family_bucket"], dropna=False)
        .head(1)
        .reset_index(drop=True)
    )
    candidates["rank"] = candidates.groupby("ukpn_context_id").cumcount() + 1
    candidates = candidates[candidates["rank"] <= max(TOP_K_SIMBENCH, TOP_NETWORKS_FOR_PLACEMENT)].copy()
    candidates, preliminary = global_consistency_select_v3(candidates, ukpn_context)
    candidates["review_status"] = np.where(
        (candidates["similarity_score"] < 0.72)
        | ((candidates["selection_rank"] == 1) & (candidates["selection_top_margin"].fillna(0.0) < 0.03))
        | (candidates["voltage_class_score"] < 0.65),
        "manual_review",
        "accepted",
    )
    return candidates.sort_values(["ukpn_context_id", "selection_rank", "rank", "simbench_network_id"]).reset_index(drop=True), preliminary


def voltage_surrogate_score(target_voltage_class: str, simbench_voltage_class: str, depot_kva: float) -> float:
    if target_voltage_class == simbench_voltage_class:
        return 1.0
    if target_voltage_class == "LV" and simbench_voltage_class == "MV":
        return 0.55 if depot_kva >= 250.0 else 0.30
    if target_voltage_class == "MV" and simbench_voltage_class == "LV":
        return 0.50 if depot_kva <= 700.0 else 0.15
    if {target_voltage_class, simbench_voltage_class} <= {"MV", "HV"}:
        return 0.4
    return 0.0


def choose_simbench_pool(context_row: pd.Series, simbench_features: pd.DataFrame) -> pd.DataFrame:
    target = str(context_row["target_voltage_class"])
    depot_kva = float(context_row["depot_max_capacity_kva"])
    if target == "LV":
        if depot_kva > 350.0:
            return simbench_features[simbench_features["voltage_class"].isin(["LV", "MV"])].copy()
        return simbench_features[simbench_features["voltage_class"] == "LV"].copy()
    return simbench_features[simbench_features["voltage_class"].isin(["MV", "HV"])].copy()


def score_ukpn_to_simbench(ukpn_context: pd.DataFrame, simbench_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for _, context in ukpn_context.iterrows():
        pool = choose_simbench_pool(context, simbench_features)
        if pool.empty:
            pool = simbench_features.copy()
        for _, sb in pool.iterrows():
            comp = {
                "voltage_class_score": voltage_surrogate_score(str(context["target_voltage_class"]), str(sb["voltage_class"]), float(context["depot_max_capacity_kva"])),
                "customer_density_score": float(np.mean([log_similarity(context["customer_count_proxy"], sb["load_count"]), bounded_similarity(context["customer_count_proxy"], sb["n_buses"])])),
                "peak_demand_scale_score": log_similarity(context["peak_demand_kw_proxy"], sb["connected_load_total_kw"]),
                "transformer_distribution_score": float(np.mean([bounded_similarity(context["transformer_count_proxy"], sb["n_transformers"]), log_similarity(context["transformer_capacity_proxy_kva"], sb["transformer_capacity_total_kva"])])),
                "load_class_score": load_class_score(str(context["ukpn_load_class_proxy"]), str(sb["load_class_proxy"])),
            }
            score = sum(MATCH_WEIGHTS[k] * comp[k] for k in MATCH_WEIGHTS)
            rows.append(
                {
                    "ukpn_context_id": context["ukpn_context_id"],
                    "depot_name": context["depot_name"],
                    "depot_id": context["depot_id"],
                    "power_meter_site_id": context["power_meter_site_id"],
                    "ukpn_site_id": context["ukpn_site_id"],
                    "ukpn_class": context["ukpn_class"],
                    "simbench_network_id": sb["simbench_network_id"],
                    "rank": 0,
                    "similarity_score": score,
                    "matching_method": "rule_prefilter_weighted_knn",
                    "rationale": f"target {context['target_voltage_class']} vs {sb['voltage_class']}; peak {context['peak_demand_kw_proxy']:.0f} kW vs load {sb['connected_load_total_kw']:.0f} kW",
                    "voltage_class_score": comp["voltage_class_score"],
                    "customer_density_score": comp["customer_density_score"],
                    "peak_demand_scale_score": comp["peak_demand_scale_score"],
                    "transformer_distribution_score": comp["transformer_distribution_score"],
                    "load_class_score": comp["load_class_score"],
                    "review_status": "accepted",
                    "notes": "representative SimBench surrogate match from repaired depot-to-UKPN bridge",
                }
            )
    candidates = pd.DataFrame(rows).sort_values(["ukpn_context_id", "similarity_score", "simbench_network_id"], ascending=[True, False, True]).reset_index(drop=True)
    candidates["rank"] = candidates.groupby("ukpn_context_id").cumcount() + 1
    top = candidates.groupby("ukpn_context_id")["similarity_score"].max().reset_index(name="raw_top_score")
    second = (
        candidates.groupby("ukpn_context_id")
        .apply(lambda frame: frame["similarity_score"].iloc[1] if len(frame) > 1 else np.nan)
        .reset_index(name="raw_second_score")
    )
    top = top.merge(second, on="ukpn_context_id", how="left")
    top["raw_top_margin"] = top["raw_top_score"].fillna(0.0) - top["raw_second_score"].fillna(0.0)
    candidates = candidates.merge(top, on="ukpn_context_id", how="left")
    candidates["review_status"] = np.where(
        (candidates["similarity_score"] < 0.70) | ((candidates["rank"] == 1) & (candidates["raw_top_margin"] < 0.02)) | (candidates["voltage_class_score"] < 0.75),
        "manual_review",
        "accepted",
    )
    candidates = candidates[candidates["rank"] <= TOP_K_SIMBENCH].copy()
    final = candidates[candidates["rank"] == 1].copy()
    return candidates, final


RAW_TABLES_CACHE: dict[str, pd.DataFrame] | None = None


def load_raw_simbench_tables() -> dict[str, pd.DataFrame]:
    global RAW_TABLES_CACHE
    if RAW_TABLES_CACHE is None:
        tables = ReadAllTables(str(SIMBENCH_RAW_ROOT))
        if "power_plant" in tables and "res" in tables:
            common = sorted(set(tables["power_plant"].columns) & set(tables["res"].columns))
            overlap = len(tables["power_plant"][common].merge(tables["res"][common], how="inner"))
            if overlap == len(tables["power_plant"]) == len(tables["res"]):
                tables["power_plant"] = tables["power_plant"].iloc[0:0].copy()
        RAW_TABLES_CACHE = tables
    return RAW_TABLES_CACHE


def filter_raw_tables(tables: dict[str, pd.DataFrame], network_id: str) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for key, frame in tables.items():
        if "subnet" not in frame.columns or key in {"line_type", "transformer_type", "load_profile", "res_profile", "study_case", "measurement"}:
            out[key] = frame.copy()
        else:
            out[key] = frame[frame["subnet"].map(parse_root_network_id) == network_id].copy()
    return out


def build_net_for_network(network_id: str) -> Any:
    tables = filter_raw_tables(load_raw_simbench_tables(), network_id)
    net, grid_index = BuildNet(tables, feeder_id=network_id)
    source_mode = "direct"
    if len(net.ext_grid) == 0 and len(net.trafo) > 0:
        slack_bus = int(net.trafo.iloc[0]["hv_bus"])
        pp.create_ext_grid(net, bus=slack_bus, vm_pu=1.0, va_degree=0.0, name=f"{network_id}_synthetic_slack")
        source_mode = "synthetic_slack_at_trafo_hv"
    elif len(net.ext_grid) == 0 and len(net.bus) > 0:
        slack_bus = int(net.bus.index[0])
        pp.create_ext_grid(net, bus=slack_bus, vm_pu=1.0, va_degree=0.0, name=f"{network_id}_synthetic_slack")
        source_mode = "synthetic_slack_at_first_bus"
    return net, grid_index, source_mode, str(validate_net_sanity(net))


def line_capacity_kva(max_i_ka: Any, vn_kv: Any) -> float:
    if pd.isna(max_i_ka) or pd.isna(vn_kv):
        return 0.0
    current_ka = float(max_i_ka)
    if current_ka > 20.0:
        current_ka = current_ka / 1000.0
    return math.sqrt(3.0) * float(vn_kv) * current_ka * 1000.0


def build_bus_features(net: Any) -> pd.DataFrame:
    buses = net.bus.copy().reset_index().rename(columns={"index": "bus_idx"})
    buses["connected_load_kva"] = 0.0
    buses["adjacent_line_capacity_kva"] = 0.0
    buses["adjacent_trafo_capacity_kva"] = 0.0
    buses["candidate_role"] = np.where(buses["type"].astype(str).str.contains("b", case=False, na=False), "busbar", "other")
    if len(net.load) > 0:
        load_df = net.load.copy()
        load_df["load_kva"] = np.sqrt((load_df["p_mw"] * 1000.0) ** 2 + (load_df["q_mvar"] * 1000.0) ** 2)
        load_rollup = load_df.groupby("bus")["load_kva"].sum()
        buses.loc[buses["bus_idx"].isin(load_rollup.index), "connected_load_kva"] = buses["bus_idx"].map(load_rollup).fillna(0.0)
        buses.loc[buses["bus_idx"].isin(load_rollup.index), "candidate_role"] = "load_bus"
    line_caps = {}
    if len(net.line) > 0:
        for _, row in net.line.iterrows():
            for bus_col in ["from_bus", "to_bus"]:
                bus_idx = int(row[bus_col])
                vn_kv = float(net.bus.at[bus_idx, "vn_kv"])
                line_caps[bus_idx] = max(line_caps.get(bus_idx, 0.0), line_capacity_kva(row.get("max_i_ka"), vn_kv))
    buses["adjacent_line_capacity_kva"] = buses["bus_idx"].map(line_caps).fillna(0.0)
    trafo_caps = {}
    if len(net.trafo) > 0:
        for _, row in net.trafo.iterrows():
            cap = float(row.get("sn_mva", 0.0)) * 1000.0
            trafo_caps[int(row["hv_bus"])] = max(trafo_caps.get(int(row["hv_bus"]), 0.0), cap)
            trafo_caps[int(row["lv_bus"])] = max(trafo_caps.get(int(row["lv_bus"]), 0.0), cap)
    buses["adjacent_trafo_capacity_kva"] = buses["bus_idx"].map(trafo_caps).fillna(0.0)
    buses["node_rated_capacity_kva"] = buses.apply(
        lambda row: max(float(row["adjacent_line_capacity_kva"]), float(row["adjacent_trafo_capacity_kva"]), float(row["connected_load_kva"]) * 1.5, 50.0),
        axis=1,
    )
    buses["is_ext_grid_bus"] = buses["bus_idx"].isin(net.ext_grid["bus"].tolist() if len(net.ext_grid) > 0 else [])
    buses["structural_fit"] = np.where(buses["candidate_role"] == "load_bus", 1.0, np.where(buses["candidate_role"] == "busbar", 0.8, 0.6))
    return buses.sort_values(["node_rated_capacity_kva", "connected_load_kva", "bus_idx"], ascending=[False, False, True]).reset_index(drop=True)


def runpp_ok(net: Any) -> bool:
    try:
        pp.runpp(net, numba=False, algorithm="nr", max_iteration=50, init="auto")
        return True
    except Exception:
        return False


def current_max_loading(frame: pd.DataFrame) -> float:
    if frame is None or frame.empty or "loading_percent" not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame["loading_percent"], errors="coerce").fillna(0.0).max())


def depot_q_mvar(active_kw: float) -> float:
    phi = math.acos(DEFAULT_PF)
    return (active_kw * math.tan(phi)) / 1000.0


def estimate_headroom_kw(net: Any, bus_idx: int, max_kw: float) -> tuple[float, dict[str, Any]]:
    base = copy.deepcopy(net)
    if not runpp_ok(base):
        return 0.0, {"baseline_ok": False}
    base_vmin = float(pd.to_numeric(base.res_bus["vm_pu"], errors="coerce").min())
    base_loading = max(current_max_loading(getattr(base, "res_line", pd.DataFrame())), current_max_loading(getattr(base, "res_trafo", pd.DataFrame())))
    if base_vmin < HEADROOM_V_MIN or base_loading > HEADROOM_LOADING_MAX:
        return 0.0, {"baseline_ok": False, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}
    low, high, best = 0.0, max_kw, 0.0
    for _ in range(12):
        mid = (low + high) / 2.0
        trial = copy.deepcopy(net)
        pp.create_load(trial, bus=bus_idx, p_mw=mid / 1000.0, q_mvar=depot_q_mvar(mid), name=f"probe_{bus_idx}")
        if not runpp_ok(trial):
            high = mid
            continue
        vmin = float(pd.to_numeric(trial.res_bus["vm_pu"], errors="coerce").min())
        loading = max(current_max_loading(getattr(trial, "res_line", pd.DataFrame())), current_max_loading(getattr(trial, "res_trafo", pd.DataFrame())))
        if vmin >= HEADROOM_V_MIN and loading <= HEADROOM_LOADING_MAX:
            best = mid
            low = mid
        else:
            high = mid
        if high - low < 5.0:
            break
    return best, {"baseline_ok": True, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}


def classify_capacity(available_kva: float, depot_kva: float) -> tuple[str, float]:
    ratio = available_kva / max(depot_kva, 1.0)
    if ratio >= 1.25:
        return "ok", ratio
    if ratio >= 1.0:
        return "tight", ratio
    if ratio >= 0.85:
        return "risky", ratio
    return "exceeds", ratio


def voltage_preference(depot_kva: float, vn_kv: float) -> float:
    voltage_class = classify_voltage_class(vn_kv)
    if depot_kva <= 150.0:
        return 1.0 if voltage_class == "LV" else 0.6
    if depot_kva <= 300.0:
        return 0.95 if voltage_class == "LV" else 0.75
    if depot_kva <= 1000.0:
        return 0.8 if voltage_class == "LV" else 1.0
    return 0.25 if voltage_class == "LV" else 1.0


def estimate_composed_headroom_kw(net: Any, bus_indices: list[int], max_kw: float, weights: list[float] | None = None) -> tuple[float, dict[str, Any]]:
    base = copy.deepcopy(net)
    if not runpp_ok(base):
        return 0.0, {"baseline_ok": False}
    base_vmin = float(pd.to_numeric(base.res_bus["vm_pu"], errors="coerce").min())
    base_loading = max(current_max_loading(getattr(base, "res_line", pd.DataFrame())), current_max_loading(getattr(base, "res_trafo", pd.DataFrame())))
    if base_vmin < HEADROOM_V_MIN or base_loading > HEADROOM_LOADING_MAX:
        return 0.0, {"baseline_ok": False, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}
    if not weights:
        weights = [1.0 / max(len(bus_indices), 1)] * len(bus_indices)
    weights_arr = np.array(weights, dtype=float)
    weights_arr = weights_arr / max(weights_arr.sum(), 1e-9)
    low, high, best = 0.0, max_kw, 0.0
    for _ in range(12):
        mid = (low + high) / 2.0
        trial = copy.deepcopy(net)
        for bus_idx, share in zip(bus_indices, weights_arr.tolist()):
            pp.create_load(trial, bus=int(bus_idx), p_mw=(mid * share) / 1000.0, q_mvar=depot_q_mvar(mid * share), name=f"probe_{bus_idx}")
        if not runpp_ok(trial):
            high = mid
            continue
        vmin = float(pd.to_numeric(trial.res_bus["vm_pu"], errors="coerce").min())
        loading = max(current_max_loading(getattr(trial, "res_line", pd.DataFrame())), current_max_loading(getattr(trial, "res_trafo", pd.DataFrame())))
        if vmin >= HEADROOM_V_MIN and loading <= HEADROOM_LOADING_MAX:
            best = mid
            low = mid
        else:
            high = mid
        if high - low < 5.0:
            break
    return best, {"baseline_ok": True, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}


def status_rank(status: str) -> int:
    return {"ok": 4, "tight": 3, "risky": 2, "exceeds": 1}.get(str(status), 0)


def shortlist_buses_v3(buses: pd.DataFrame, row: pd.Series, network_voltage_class: str) -> pd.DataFrame:
    depot_kva = float(row["depot_max_capacity_kva"])
    if network_voltage_class == "LV":
        subset = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 1.0)].copy()
    else:
        if depot_kva >= 180.0 or str(row["target_voltage_class"]) == "MV":
            subset = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 35.0)].copy()
        else:
            subset = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 1.0)].copy()
    if subset.empty:
        subset = buses[~buses["is_ext_grid_bus"]].copy()
    subset["support_score"] = (
        subset["structural_fit"] * 0.35
        + np.clip(subset["node_rated_capacity_kva"] / max(depot_kva * 2.0, 100.0), 0.0, 1.5) * 0.35
        + np.clip(subset["adjacent_trafo_capacity_kva"] / max(depot_kva * 2.5, 100.0), 0.0, 1.5) * 0.20
        + np.clip(subset["connected_load_kva"] / max(depot_kva, 50.0), 0.0, 1.5) * 0.10
    )
    return subset.sort_values(["support_score", "node_rated_capacity_kva", "connected_load_kva"], ascending=[False, False, False]).head(max(TOP_SINGLE_BUS_TRIALS, 10)).copy()


def placement_confidence_v3(row: pd.Series, placement_score: float, capacity_status: str, composition_used: bool) -> float:
    status_bonus = {"ok": 0.12, "tight": 0.06, "risky": -0.06, "exceeds": -0.16}.get(str(capacity_status), -0.12)
    composition_penalty = 0.05 if composition_used else 0.0
    confidence = 0.28 * float(row["confidence"]) + 0.34 * float(row["similarity_score"]) + 0.38 * placement_score + status_bonus - composition_penalty
    return float(max(0.0, min(0.99, confidence)))


def place_depots_on_nodes_v3(ukpn_context: pd.DataFrame, simbench_candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_networks = simbench_candidates[simbench_candidates["selection_rank"] <= TOP_NETWORKS_FOR_PLACEMENT].copy()
    candidate_networks = candidate_networks.rename(
        columns={
            "raw_top_margin": "simbench_raw_top_margin",
            "selection_top_margin": "simbench_selection_top_margin",
        }
    )
    context = ukpn_context.merge(
        candidate_networks[
            [
                "ukpn_context_id",
                "simbench_network_id",
                "rank",
                "selection_rank",
                "selection_score",
                "similarity_score",
                "voltage_class",
                "topology_size_proxy",
                "transformer_capacity_total_kva",
                "simbench_raw_top_margin",
                "simbench_selection_top_margin",
            ]
        ],
        on="ukpn_context_id",
        how="inner",
    )
    network_cache: dict[str, Any] = {}
    bus_cache: dict[str, pd.DataFrame] = {}
    headroom_cache: dict[tuple[str, tuple[int, ...]], tuple[float, dict[str, Any]]] = {}
    candidate_rows: list[dict[str, Any]] = []

    for _, row in context.sort_values(["depot_max_capacity_kva", "selection_rank", "depot_name"], ascending=[False, True, True]).iterrows():
        network_id = str(row["simbench_network_id"])
        if network_id not in network_cache:
            network_cache[network_id] = build_net_for_network(network_id)
            bus_cache[network_id] = build_bus_features(network_cache[network_id][0])
        net, _, source_mode, _ = network_cache[network_id]
        buses = shortlist_buses_v3(bus_cache[network_id].copy(), row, str(row["voltage_class"]))
        if buses.empty:
            continue

        singles = []
        max_probe_kw = max(6000.0, float(row["depot_max_capacity_kva"]) * 2.2)
        for _, bus in buses.head(TOP_SINGLE_BUS_TRIALS).iterrows():
            cache_key = (network_id, (int(bus["bus_idx"]),))
            if cache_key not in headroom_cache:
                headroom_cache[cache_key] = estimate_headroom_kw(net, int(bus["bus_idx"]), max_probe_kw)
            headroom_kw, baseline = headroom_cache[cache_key]
            available_kva = headroom_kw / DEFAULT_PF
            capacity_status, ratio = classify_capacity(available_kva, float(row["depot_max_capacity_kva"]))
            placement_score = 0.52 * min(max(ratio, 0.0), 1.4) / 1.4 + 0.25 * voltage_preference(float(row["depot_max_capacity_kva"]), float(bus["vn_kv"])) + 0.23 * float(bus["support_score"])
            singles.append(
                {
                    "candidate_mode": "single_node",
                    "primary_injection_node": bus["name"],
                    "secondary_injection_node": pd.NA,
                    "primary_bus_idx": int(bus["bus_idx"]),
                    "secondary_bus_idx": pd.NA,
                    "primary_share": 1.0,
                    "secondary_share": 0.0,
                    "node_rated_capacity_kva": float(bus["node_rated_capacity_kva"]),
                    "secondary_node_rated_capacity_kva": pd.NA,
                    "available_headroom_kva": available_kva,
                    "capacity_headroom_percent": (available_kva - float(row["depot_max_capacity_kva"])) / max(float(row["depot_max_capacity_kva"]), 1.0) * 100.0,
                    "capacity_plausibility_status": capacity_status,
                    "placement_score": placement_score,
                    "baseline_ok": bool(baseline.get("baseline_ok", False)),
                    "composition_used": False,
                }
            )

        single_df = pd.DataFrame(singles).sort_values(["placement_score", "available_headroom_kva"], ascending=[False, False]).reset_index(drop=True)
        pair_rows: list[dict[str, Any]] = []
        top_single_df = single_df.head(5).copy()
        pair_sources = buses[buses["bus_idx"].isin(top_single_df["primary_bus_idx"].tolist())].copy()
        pair_candidates = list(combinations(pair_sources["bus_idx"].astype(int).tolist(), 2))[:TOP_PAIR_TRIALS]
        for bus_a, bus_b in pair_candidates:
            a = top_single_df[top_single_df["primary_bus_idx"] == bus_a].iloc[0]
            b = top_single_df[top_single_df["primary_bus_idx"] == bus_b].iloc[0]
            weight_a = float(a["available_headroom_kva"]) / max(float(a["available_headroom_kva"]) + float(b["available_headroom_kva"]), 1e-6)
            weights = [weight_a, 1.0 - weight_a]
            cache_key = (network_id, tuple(sorted((int(bus_a), int(bus_b)))))
            if cache_key not in headroom_cache:
                headroom_cache[cache_key] = estimate_composed_headroom_kw(net, [int(bus_a), int(bus_b)], max_probe_kw * 1.4, weights)
            headroom_kw, baseline = headroom_cache[cache_key]
            available_kva = headroom_kw / DEFAULT_PF
            capacity_status, ratio = classify_capacity(available_kva, float(row["depot_max_capacity_kva"]))
            bus_a_row = buses[buses["bus_idx"] == bus_a].iloc[0]
            bus_b_row = buses[buses["bus_idx"] == bus_b].iloc[0]
            placement_score = 0.58 * min(max(ratio, 0.0), 1.55) / 1.55 + 0.18 * float(np.mean([bus_a_row["support_score"], bus_b_row["support_score"]])) + 0.12 * float(np.mean([voltage_preference(float(row["depot_max_capacity_kva"]), float(bus_a_row["vn_kv"])), voltage_preference(float(row["depot_max_capacity_kva"]), float(bus_b_row["vn_kv"]))])) + 0.12
            pair_rows.append(
                {
                    "candidate_mode": "composed_pair",
                    "primary_injection_node": bus_a_row["name"],
                    "secondary_injection_node": bus_b_row["name"],
                    "primary_bus_idx": int(bus_a),
                    "secondary_bus_idx": int(bus_b),
                    "primary_share": weights[0],
                    "secondary_share": weights[1],
                    "node_rated_capacity_kva": float(bus_a_row["node_rated_capacity_kva"]) + float(bus_b_row["node_rated_capacity_kva"]),
                    "secondary_node_rated_capacity_kva": float(bus_b_row["node_rated_capacity_kva"]),
                    "available_headroom_kva": available_kva,
                    "capacity_headroom_percent": (available_kva - float(row["depot_max_capacity_kva"])) / max(float(row["depot_max_capacity_kva"]), 1.0) * 100.0,
                    "capacity_plausibility_status": capacity_status,
                    "placement_score": placement_score,
                    "baseline_ok": bool(baseline.get("baseline_ok", False)),
                    "composition_used": True,
                }
            )
        placement_candidates = pd.concat([single_df, pd.DataFrame(pair_rows)], ignore_index=True, sort=False)
        placement_candidates["status_rank"] = placement_candidates["capacity_plausibility_status"].map(status_rank)
        placement_candidates["confidence"] = placement_candidates.apply(
            lambda cand: placement_confidence_v3(row, float(cand["placement_score"]), str(cand["capacity_plausibility_status"]), bool(cand["composition_used"])),
            axis=1,
        )
        placement_candidates["review_status"] = np.where(
            (~placement_candidates["baseline_ok"])
            | (placement_candidates["capacity_plausibility_status"].isin(["risky", "exceeds"]))
            | (placement_candidates["confidence"] < 0.74)
            | ((placement_candidates["composition_used"]) & (placement_candidates["capacity_plausibility_status"] != "ok")),
            "manual_review",
            "accepted",
        )
        placement_candidates["notes"] = placement_candidates.apply(
            lambda cand: (
                f"v3 {cand['candidate_mode']} candidate in {network_id} from {source_mode}; "
                f"available headroom {float(cand['available_headroom_kva']):.1f} kVA for depot {float(row['depot_max_capacity_kva']):.1f} kVA"
                + ("; surrogate load split across two injection nodes" if bool(cand["composition_used"]) else "")
            ),
            axis=1,
        )
        placement_candidates = placement_candidates.sort_values(
            ["status_rank", "confidence", "placement_score", "available_headroom_kva", "composition_used"],
            ascending=[False, False, False, False, True],
        ).reset_index(drop=True)
        placement_candidates["rank"] = placement_candidates.index + 1
        placement_candidates["depot_name"] = row["depot_name"]
        placement_candidates["depot_id"] = row["depot_id"]
        placement_candidates["power_meter_site_id"] = row["power_meter_site_id"]
        placement_candidates["ukpn_context_id"] = row["ukpn_context_id"]
        placement_candidates["ukpn_site_id"] = row["ukpn_site_id"]
        placement_candidates["depot_max_capacity_kva"] = float(row["depot_max_capacity_kva"])
        placement_candidates["simbench_network_id"] = network_id
        placement_candidates["similarity_score"] = float(row["similarity_score"])
        placement_candidates["selection_score"] = float(row["selection_score"])
        placement_candidates["network_selection_rank"] = int(row["selection_rank"])
        placement_candidates["network_raw_rank"] = int(row["rank"])
        placement_candidates["topology_size_proxy"] = float(row["topology_size_proxy"])
        placement_candidates["candidate_voltage_class"] = row["voltage_class"]
        placement_candidates["transformer_capacity_total_kva"] = float(row["transformer_capacity_total_kva"])
        placement_candidates["raw_top_margin"] = float(row["simbench_raw_top_margin"]) if pd.notna(row["simbench_raw_top_margin"]) else np.nan
        placement_candidates["selection_top_margin"] = float(row["simbench_selection_top_margin"]) if pd.notna(row["simbench_selection_top_margin"]) else np.nan
        candidate_rows.extend(placement_candidates.to_dict(orient="records"))

    candidates = pd.DataFrame(candidate_rows)
    candidates = candidates.sort_values(
        ["depot_name", "status_rank", "confidence", "selection_score", "available_headroom_kva"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)
    candidates["final_rank"] = candidates.groupby("depot_name").cumcount() + 1
    final = candidates[candidates["final_rank"] == 1].copy()
    return candidates, final


def place_depots_on_nodes(ukpn_context: pd.DataFrame, simbench_final: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    context = ukpn_context.merge(
        simbench_final[
            [
                "ukpn_context_id",
                "simbench_network_id",
                "similarity_score",
                "review_status",
            ]
        ].rename(columns={"review_status": "simbench_review_status"}),
        on="ukpn_context_id",
        how="left",
    )
    network_cache: dict[str, Any] = {}
    bus_cache: dict[str, pd.DataFrame] = {}
    headroom_cache: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
    candidate_rows: list[dict[str, Any]] = []

    for _, row in context.sort_values(["depot_max_capacity_kva", "depot_name"], ascending=[False, True]).iterrows():
        network_id = row["simbench_network_id"]
        if pd.isna(network_id):
            continue
        if network_id not in network_cache:
            network_cache[network_id] = build_net_for_network(str(network_id))
            bus_cache[network_id] = build_bus_features(network_cache[network_id][0])
        net, _, source_mode, _ = network_cache[network_id]
        buses = bus_cache[network_id].copy()
        if row["target_voltage_class"] == "LV":
            buses = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 1.0)].copy()
        else:
            buses = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 35.0)].copy()
        if buses.empty:
            buses = bus_cache[network_id][~bus_cache[network_id]["is_ext_grid_bus"]].copy()
        shortlist = buses.sort_values(["structural_fit", "node_rated_capacity_kva", "connected_load_kva"], ascending=[False, False, False]).head(max(TOP_K_BUSES * 2, 8))
        for _, bus in shortlist.iterrows():
            cache_key = (str(network_id), int(bus["bus_idx"]))
            if cache_key not in headroom_cache:
                headroom_cache[cache_key] = estimate_headroom_kw(net, int(bus["bus_idx"]), max(4000.0, float(row["depot_max_capacity_kva"]) * 1.5))
            headroom_kw, baseline = headroom_cache[cache_key]
            available_kva = headroom_kw / DEFAULT_PF
            capacity_status, ratio = classify_capacity(available_kva, float(row["depot_max_capacity_kva"]))
            headroom_pct = (available_kva - float(row["depot_max_capacity_kva"])) / max(float(row["depot_max_capacity_kva"]), 1.0) * 100.0
            headroom_score = min(max(ratio, 0.0), 1.25) / 1.25
            volt_score = voltage_preference(float(row["depot_max_capacity_kva"]), float(bus["vn_kv"]))
            placement_score = 0.55 * headroom_score + 0.25 * volt_score + 0.20 * float(bus["structural_fit"])
            confidence = 0.30 * float(row["confidence"]) + 0.35 * float(row["similarity_score"]) + 0.35 * placement_score
            review_status = "manual_review" if (capacity_status in {"risky", "exceeds"}) or (confidence < 0.72) or (not baseline.get("baseline_ok", False)) else "accepted"
            candidate_rows.append(
                {
                    "depot_name": row["depot_name"],
                    "depot_id": row["depot_id"],
                    "power_meter_site_id": row["power_meter_site_id"],
                    "ukpn_context_id": row["ukpn_context_id"],
                    "simbench_network_id": network_id,
                    "candidate_node": bus["name"],
                    "bus_idx": int(bus["bus_idx"]),
                    "node_rated_capacity_kva": float(bus["node_rated_capacity_kva"]),
                    "available_headroom_kva": available_kva,
                    "depot_max_capacity_kva": float(row["depot_max_capacity_kva"]),
                    "capacity_headroom_percent": headroom_pct,
                    "capacity_plausibility_status": capacity_status,
                    "placement_score": placement_score,
                    "rank": 0,
                    "confidence": confidence,
                    "review_status": review_status,
                    "notes": f"SimBench node candidate from {source_mode}; available headroom {available_kva:.1f} kVA vs depot demand {float(row['depot_max_capacity_kva']):.1f} kVA",
                }
            )
    candidates = pd.DataFrame(candidate_rows).sort_values(["depot_name", "placement_score", "confidence", "available_headroom_kva"], ascending=[True, False, False, False]).reset_index(drop=True)
    if not candidates.empty:
        candidates["rank"] = candidates.groupby("depot_name").cumcount() + 1
    final = candidates[candidates["rank"] == 1].copy()
    final = final.rename(columns={"candidate_node": "primary_injection_node"})
    return candidates, final


def build_final_archetype_v3(simbench_candidates: pd.DataFrame, node_final: pd.DataFrame) -> pd.DataFrame:
    final = simbench_candidates.merge(
        node_final[
            [
                "depot_name",
                "depot_id",
                "simbench_network_id",
                "network_selection_rank",
                "capacity_plausibility_status",
                "review_status",
            ]
        ],
        on=["depot_name", "depot_id", "simbench_network_id"],
        how="inner",
        suffixes=("", "_node"),
    ).copy()
    final["selection_reason"] = np.where(
        final["selection_rank"] == 1,
        "top_rank_survived_headroom_screen",
        "placement_informed_override_from_topk",
    )
    final["notes"] = final.apply(
        lambda row: (
            f"v3 final surrogate for {row['depot_name']} chosen after matching plus placement screen; "
            f"node status {row['capacity_plausibility_status']}"
        ),
        axis=1,
    )
    final["review_status"] = np.where(
        (final["review_status_node"] == "manual_review")
        | (final["selection_top_margin"].fillna(0.0) < 0.03)
        | (final["network_selection_rank"] > 1),
        "manual_review",
        "accepted",
    )
    cols = [
        "ukpn_context_id",
        "depot_name",
        "depot_id",
        "power_meter_site_id",
        "ukpn_site_id",
        "ukpn_class",
        "simbench_network_id",
        "family_bucket",
        "rank",
        "selection_rank",
        "network_selection_rank",
        "similarity_score",
        "base_similarity_score",
        "selection_score",
        "raw_top_margin",
        "selection_top_margin",
        "voltage_class",
        "transformer_capacity_total_kva",
        "connected_load_total_kw",
        "topology_size_proxy",
        "matching_method",
        "selection_reason",
        "review_status",
        "notes",
    ]
    return final[cols].sort_values("depot_name").reset_index(drop=True)


def write_phase3_reports(
    ukpn_context: pd.DataFrame,
    simbench_features: pd.DataFrame,
    simbench_final: pd.DataFrame,
    node_final: pd.DataFrame,
) -> None:
    report_1 = "\n".join(
        [
            "# UKPN to SimBench Bridge Report v2",
            "",
            "This is a representative surrogate bridge from the repaired depot-to-UKPN mapping into executable SimBench archetypes. It is not exact feeder truth.",
            "",
            "## Final UKPN -> SimBench picks",
            "",
            markdown_table(
                simbench_final[
                    [
                        "depot_name",
                        "ukpn_site_id",
                        "simbench_network_id",
                        "similarity_score",
                        "raw_top_margin",
                        "review_status",
                    ]
                ].round(3)
            ),
            "",
            "## Context summary",
            "",
            f"- UKPN contexts: `{len(ukpn_context)}`",
            f"- SimBench candidate networks considered: `{simbench_features['simbench_network_id'].nunique()}`",
        ]
    )
    write_text(REPO_ROOT / "reports" / "ukpn_to_simbench_bridge_report_v2.md", report_1)

    report_2 = "\n".join(
        [
            "# Depot to SimBench Node Report v2",
            "",
            "Each row below is the selected surrogate injection node for a depot inside the chosen SimBench network.",
            "",
            markdown_table(
                node_final[
                    [
                        "depot_name",
                        "simbench_network_id",
                        "primary_injection_node",
                        "node_rated_capacity_kva",
                        "depot_max_capacity_kva",
                        "available_headroom_kva",
                        "capacity_headroom_percent",
                        "capacity_plausibility_status",
                        "confidence",
                        "review_status",
                    ]
                ].round(3)
            ),
        ]
    )
    write_text(REPO_ROOT / "reports" / "depot_to_simbench_node_report_v2.md", report_2)

    report_3 = "\n".join(
        [
            "# Phase 3 Completion Status v2",
            "",
            "Phase 3 is now complete under the representative hybrid twin scope.",
            "",
            "## What is complete",
            "",
            "- repaired depot identity crosswalk",
            "- repaired depot -> UKPN bridge",
            "- UKPN -> SimBench surrogate archetype mapping",
            "- depot -> SimBench node placement with power-flow-based headroom checks",
            "",
            "## What remains approximate",
            "",
            "- SimBench remains a surrogate executable network, not exact UKPN feeder truth",
            "- low-margin dense urban matches remain reviewable even when physically plausible",
            "",
            "## Final counts",
            "",
            f"- final archetype rows: `{len(simbench_final)}`",
            f"- final node placement rows: `{len(node_final)}`",
            f"- node placements needing review: `{int((node_final['review_status'] == 'manual_review').sum())}`",
        ]
    )
    write_text(REPO_ROOT / "reports" / "phase3_completion_status_v2.md", report_3)


def write_phase3_notebooks() -> None:
    nb1 = nbf.v4.new_notebook()
    nb1.cells = [
        nbf.v4.new_markdown_cell("# UKPN to SimBench Bridge v2"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "simbench_features = pd.read_csv(root/'canonical'/'simbench'/'simbench_network_features_v2.csv')\n"
            "ukpn_context = pd.read_csv(root/'bridge'/'ukpn_context_features_v2.csv')\n"
            "candidates = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_candidates_v2.csv')\n"
            "final = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_final_v2.csv')\n"
            "display(ukpn_context)\n"
            "display(simbench_features.head(20))\n"
            "display(candidates)\n"
            "display(final)"
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "06_ukpn_to_simbench_bridge_v2.ipynb", nbf.writes(nb1))

    nb2 = nbf.v4.new_notebook()
    nb2.cells = [
        nbf.v4.new_markdown_cell("# Phase 3 SimBench Visualization v2"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "ukpn = pd.read_csv(root/'bridge'/'depot_to_ukpn_final_v2.csv')\n"
            "node = pd.read_csv(root/'bridge'/'depot_to_simbench_node_final_v2.csv')\n"
            "summary = ukpn.merge(node, on=['depot_name','depot_id','power_meter_site_id'], how='left')\n"
            "display(summary[['depot_name','chosen_ukpn_candidate','simbench_network_id','primary_injection_node','review_status_x','review_status_y']])\n"
            "coords = ukpn['candidate_geo_text'].str.split(',', expand=True)\n"
            "ukpn['ukpn_lat'] = coords[0].astype(float)\n"
            "ukpn['ukpn_lon'] = coords[1].astype(float)\n"
            "fig, ax = plt.subplots(figsize=(7,7))\n"
            "ax.scatter(ukpn['lon'], ukpn['lat'], c='tab:red', label='Depot')\n"
            "ax.scatter(ukpn['ukpn_lon'], ukpn['ukpn_lat'], c='tab:blue', label='UKPN anchor')\n"
            "for _, row in ukpn.iterrows():\n"
            "    ax.plot([row['lon'], row['ukpn_lon']], [row['lat'], row['ukpn_lat']], color='gray', alpha=0.5)\n"
            "    ax.text(row['lon'], row['lat'], row['depot_name'], fontsize=8)\n"
            "ax.legend()\n"
            "ax.set_title('Depot to UKPN anchor')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 Completion Status\n\n"
            "- What is now complete: the repaired bridge now reaches SimBench archetypes and explicit injection nodes.\n"
            "- What remains approximate: the selected SimBench feeder is still a surrogate archetype.\n"
            "- Why this is surrogate only: UKPN public data gives anchor context, not exact public feeder topology."
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "07_phase3_simbench_visualization_v2.ipynb", nbf.writes(nb2))


def write_phase3_reports_v3(
    ukpn_context: pd.DataFrame,
    simbench_features: pd.DataFrame,
    simbench_candidates: pd.DataFrame,
    simbench_final: pd.DataFrame,
    node_final: pd.DataFrame,
) -> None:
    weak_networks = node_final[node_final["capacity_plausibility_status"] == "exceeds"][
        ["depot_name", "simbench_network_id", "available_headroom_kva", "depot_max_capacity_kva", "capacity_plausibility_status"]
    ].round(2)
    report_0 = "\n".join(
        [
            "# SimBench Realization Failure Analysis v1",
            "",
            "The v2 realization was under-sized for presentation quality and engineering plausibility.",
            "",
            "## Root causes found in the v2 outputs",
            "",
            "- repeated selection of tiny LV surrogate families (`LV4`, `LV6`) caused sparse and repetitive visual graphs",
            "- UKPN -> SimBench top margins were effectively zero for almost every depot, so tie-breaking rather than engineering richness drove the final archetypes",
            "- seven of nine v2 depot placements landed in `exceeds`, meaning the chosen injection bus could not plausibly host the depot demand",
            "- the Phase 4 v2 batch produced only `safe` and `near` scenarios, so the dashboard never showed a true overload case",
            "",
            "## Under-sized v2 placements",
            "",
            markdown_table(weak_networks if not weak_networks.empty else pd.DataFrame(columns=["depot_name", "simbench_network_id", "available_headroom_kva", "depot_max_capacity_kva", "capacity_plausibility_status"])),
            "",
            "## Why the visuals looked too small",
            "",
            "- the dashboard already exported the full chosen surrogate geometry, but the chosen networks themselves were often tiny LV archetypes",
            "- repeated use of the same small families made multiple depots render as near-duplicate mini-feeders",
            "",
            "## Why the v2 scenario mix was too soft",
            "",
            "- v2 ran 100 scenarios with no true violations",
            "- that made the presentation look sanitized even when the bridge itself was still reviewable",
        ]
    )
    write_text(REPO_ROOT / "reports" / "simbench_realization_failure_analysis_v1.md", report_0)

    report_1 = "\n".join(
        [
            "# UKPN to SimBench Bridge Report v3",
            "",
            "This v3 realization uses the full mixed-all SimBench candidate pool and adds explicit engineering penalties for under-sized LV surrogates, weak transformer support, low topology richness, and duplicate tiny families.",
            "",
            "## Final UKPN -> SimBench picks",
            "",
            markdown_table(
                simbench_final[
                    [
                        "depot_name",
                        "ukpn_site_id",
                        "simbench_network_id",
                        "family_bucket",
                        "selection_rank",
                        "network_selection_rank",
                        "similarity_score",
                        "selection_top_margin",
                        "selection_reason",
                        "review_status",
                    ]
                ].round(3)
            ),
            "",
            "## Feature pool summary",
            "",
            f"- total SimBench candidates scored: `{len(simbench_features)}`",
            f"- UKPN contexts matched: `{len(ukpn_context)}`",
            f"- raw candidate rows kept: `{len(simbench_candidates)}`",
            "",
            "## Engineering rules added in v3",
            "",
            "- voltage compatibility is still preserved, but larger MV surrogates are allowed to win for bigger LV depots when they are much more plausible",
            "- topology richness is scored explicitly so tiny networks stop winning dense urban cases by accident",
            "- transformer capacity and headroom proxy both matter before node placement begins",
            "- global consistency penalties reduce repeated collapse into the same small family",
            "",
            "## Notes",
            "",
            "- this remains a representative hybrid twin bridge, not exact feeder truth",
            "- if a final surrogate came from a placement-informed override instead of raw rank 1, that is recorded explicitly",
        ]
    )
    write_text(REPO_ROOT / "reports" / "ukpn_to_simbench_bridge_report_v3.md", report_1)

    report_2 = "\n".join(
        [
            "# Depot to SimBench Node Report v3",
            "",
            "v3 node placement is stricter than v2. It evaluates multiple top-k surrogate networks, screens candidate buses with headroom checks, and allows explicit two-node surrogate composition when that is more plausible than forcing a bad single-bus placement.",
            "",
            "## Final depot -> node placements",
            "",
            markdown_table(
                node_final[
                    [
                        "depot_name",
                        "simbench_network_id",
                        "primary_injection_node",
                        "secondary_injection_node",
                        "candidate_mode",
                        "available_headroom_kva",
                        "depot_max_capacity_kva",
                        "capacity_headroom_percent",
                        "capacity_plausibility_status",
                        "confidence",
                        "review_status",
                    ]
                ].round(2)
            ),
            "",
            "## Counts",
            "",
            f"- final node rows: `{len(node_final)}`",
            f"- accepted rows: `{int((node_final['review_status'] == 'accepted').sum())}`",
            f"- manual review rows: `{int((node_final['review_status'] == 'manual_review').sum())}`",
            f"- explicit composed placements: `{int(node_final['composition_used'].fillna(False).sum())}`",
            f"- remaining `exceeds`: `{int((node_final['capacity_plausibility_status'] == 'exceeds').sum())}`",
            "",
            "## Notes",
            "",
            "- any composed pair is marked explicitly as surrogate composition for presentation honesty",
            "- review status is preserved whenever capacity is only tight/risky or when the surrogate remains approximate",
        ]
    )
    write_text(REPO_ROOT / "reports" / "depot_to_simbench_node_report_v3.md", report_2)

    report_3 = "\n".join(
        [
            "# Phase 3 Completion Status v3",
            "",
            "Phase 3 is complete for the representative hybrid twin scope, including the corrected realization pass for presentation.",
            "",
            "## What is complete now",
            "",
            "- repaired depot identity crosswalk (baseline v2 retained)",
            "- repaired depot -> UKPN bridge (baseline v2 retained)",
            "- stronger UKPN -> SimBench surrogate selection using the full mixed-all SimBench pool",
            "- stricter depot -> SimBench placement with single-node and composed-pair screening",
            "- richer full-feeder geometry available for dashboard presentation",
            "",
            "## What remains approximate",
            "",
            "- the chosen SimBench feeder is still a surrogate network anchored to UKPN context",
            "- some depots remain manual-review cases because representative plausibility is not the same as exact feeder truth",
            "",
            "## Final counts",
            "",
            f"- final archetype rows: `{len(simbench_final)}`",
            f"- final node placement rows: `{len(node_final)}`",
            f"- remaining `exceeds` placements: `{int((node_final['capacity_plausibility_status'] == 'exceeds').sum())}`",
            f"- composed surrogate placements: `{int(node_final['composition_used'].fillna(False).sum())}`",
        ]
    )
    write_text(REPO_ROOT / "reports" / "phase3_completion_status_v3.md", report_3)


def write_phase3_notebooks_v3() -> None:
    nb1 = nbf.v4.new_notebook()
    nb1.cells = [
        nbf.v4.new_markdown_cell("# UKPN to SimBench Bridge v3"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "candidates = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_candidates_v3.csv')\n"
            "final = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_final_v3.csv')\n"
            "display(candidates.head(20))\n"
            "display(final)"
        ),
        nbf.v4.new_code_cell(
            "display(candidates[['depot_name','simbench_network_id','family_bucket','selection_rank','similarity_score','selection_top_margin']].sort_values(['depot_name','selection_rank']).head(30))"
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "06_ukpn_to_simbench_bridge_v3.ipynb", nbf.writes(nb1))

    nb2 = nbf.v4.new_notebook()
    nb2.cells = [
        nbf.v4.new_markdown_cell("# Phase 3 SimBench Visualization v3"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "ukpn = pd.read_csv(root/'bridge'/'depot_to_ukpn_final_v2.csv')\n"
            "node = pd.read_csv(root/'bridge'/'depot_to_simbench_node_final_v3.csv')\n"
            "summary = ukpn.merge(node, on=['depot_name','depot_id','power_meter_site_id'], how='left')\n"
            "display(summary[['depot_name','chosen_ukpn_candidate','simbench_network_id','primary_injection_node','secondary_injection_node','candidate_mode','capacity_plausibility_status']])\n"
            "coords = ukpn['candidate_geo_text'].str.split(',', expand=True)\n"
            "ukpn['ukpn_lat'] = coords[0].astype(float)\n"
            "ukpn['ukpn_lon'] = coords[1].astype(float)\n"
            "fig, ax = plt.subplots(figsize=(7,7))\n"
            "ax.scatter(ukpn['lon'], ukpn['lat'], c='tab:red', label='Depot')\n"
            "ax.scatter(ukpn['ukpn_lon'], ukpn['ukpn_lat'], c='tab:orange', label='UKPN anchor')\n"
            "for _, row in ukpn.iterrows():\n"
            "    ax.plot([row['lon'], row['ukpn_lon']], [row['lat'], row['ukpn_lat']], color='gray', alpha=0.5)\n"
            "    ax.text(row['lon'], row['lat'], row['depot_name'], fontsize=8)\n"
            "ax.legend()\n"
            "ax.set_title('Depot to UKPN anchor (v3 realization context)')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 Completion Status\n\n"
            "- What is now complete: the corrected realization selects richer surrogate feeders and stricter injection placements.\n"
            "- What remains approximate: the feeder is still a SimBench surrogate anchored to UKPN public context.\n"
            "- Why this is surrogate only: the public bridge still does not expose exact underground feeder truth."
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "07_phase3_simbench_visualization_v3.ipynb", nbf.writes(nb2))


def main() -> None:
    simbench_features = build_simbench_network_features()
    ukpn_context = build_ukpn_context_features()
    simbench_candidates, _ = score_ukpn_to_simbench_v3(ukpn_context, simbench_features)
    node_candidates, node_final = place_depots_on_nodes_v3(ukpn_context, simbench_candidates)
    simbench_final = build_final_archetype_v3(simbench_candidates, node_final)

    simbench_candidates = simbench_candidates.sort_values(["depot_name", "selection_rank", "rank", "simbench_network_id"]).reset_index(drop=True)
    node_candidates = node_candidates.sort_values(["depot_name", "final_rank", "network_selection_rank", "rank"]).reset_index(drop=True)
    node_final = node_final.sort_values("depot_name").reset_index(drop=True)

    simbench_candidates.to_csv(REPO_ROOT / "bridge" / "ukpn_to_simbench_archetype_candidates_v3.csv", index=False)
    simbench_final.to_csv(REPO_ROOT / "bridge" / "ukpn_to_simbench_archetype_final_v3.csv", index=False)
    node_candidates.to_csv(REPO_ROOT / "bridge" / "depot_to_simbench_node_candidates_v3.csv", index=False)
    node_final.to_csv(REPO_ROOT / "bridge" / "depot_to_simbench_node_final_v3.csv", index=False)

    write_phase3_reports_v3(ukpn_context, simbench_features, simbench_candidates, simbench_final, node_final)
    write_phase3_notebooks_v3()

    print(
        json.dumps(
            {
                "ukpn_context_count": int(len(ukpn_context)),
                "simbench_candidate_rows": int(len(simbench_candidates)),
                "simbench_final_rows": int(len(simbench_final)),
                "node_candidate_rows": int(len(node_candidates)),
                "node_final_rows": int(len(node_final)),
                "remaining_exceeds": int((node_final["capacity_plausibility_status"] == "exceeds").sum()),
                "composed_pairs": int(node_final["composition_used"].fillna(False).sum()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
