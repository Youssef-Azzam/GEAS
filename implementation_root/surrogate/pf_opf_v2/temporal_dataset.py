from __future__ import annotations

import hashlib
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .discovery import discover_completed_roots
from .features import build_edge_feature_matrix, build_node_feature_matrix
from .metrics import CLASS_ORDER


V3_ALL48_INCLUDE_PATTERN = (
    "v3b_all48|all48_b50|remaining3446_v3b_all48|eligible4395_v3b_all48|"
    "balanced_all48|balanced_all96|empirical_balanced.*all48|"
    "empirical_balanced_v2_all48|all48_full4395"
)
V3_ALL48_EXCLUDE_PATTERN = "sampled6|critical|canary|smoke|integration20"

TEMPORAL_REQUIRED_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
)

TEMPORAL_SCENARIO_REQUIRED_FILES = (
    "scenario_manifest.parquet",
    "injection_timeseries.parquet",
)

TEMPORAL_TOPOLOGY_REQUIRED_FILES = (
    "electrical_nodes.parquet",
    "electrical_edges.parquet",
)

TEMPORAL_NODE_TARGETS = ["vm_pu"]
TEMPORAL_EDGE_TARGETS = ["loading_percent"]
TEMPORAL_GRAPH_TARGETS = [
    "v_min_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "stress_score",
]


@dataclass(frozen=True)
class TemporalRunMode:
    name: str
    max_roots: int | None
    max_sequences: int | None
    epochs: int


RUN_MODES = {
    "smoke": TemporalRunMode("smoke", max_roots=2, max_sequences=8, epochs=1),
    "canary": TemporalRunMode("canary", max_roots=20, max_sequences=160, epochs=5),
    "cap": TemporalRunMode("cap", max_roots=None, max_sequences=2048, epochs=30),
    "full": TemporalRunMode("full", max_roots=None, max_sequences=None, epochs=30),
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def stable_id(*parts: object) -> str:
    text = "::".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def discover_current_v3_all48_roots(project_root: Path, max_roots: int | None = None) -> pd.DataFrame:
    project_root = Path(project_root)
    data_lake = project_root / "data" / "digital_twin_outputs"
    candidate_roots = [
        data_lake / "v3",
        data_lake / "hf_downloads",
        data_lake / "simulation_jobs",
    ]
    roots = discover_completed_roots(
        project_root,
        candidate_roots,
        accepted_suites=("pf_surrogate_v3",),
        accepted_detail_modes=("all",),
    )
    if roots.empty:
        return roots
    eligible = roots[roots["status"].eq("eligible")].copy()
    root_text = eligible["root_path"].astype(str)
    current = eligible[
        root_text.str.contains(V3_ALL48_INCLUDE_PATTERN, case=False, na=False)
        & ~root_text.str.contains(V3_ALL48_EXCLUDE_PATTERN, case=False, na=False)
    ].copy()
    current = current.sort_values("root_path").reset_index(drop=True)
    if max_roots is not None:
        current = current.head(int(max_roots)).copy()
    current["root_id"] = [f"root_{idx:05d}" for idx in range(len(current))]
    return current


def validate_temporal_roots(root_index: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in root_index.to_dict(orient="records"):
        root = Path(row["root_path"])
        scenario_root = Path(row["scenario_root_path"])
        topology_root = Path(row["topology_root_path"])
        missing = [name for name in TEMPORAL_REQUIRED_FILES if not (root / name).exists()]
        missing += [name for name in TEMPORAL_SCENARIO_REQUIRED_FILES if not (scenario_root / name).exists()]
        missing += [name for name in TEMPORAL_TOPOLOGY_REQUIRED_FILES if not (topology_root / name).exists()]
        out = dict(row)
        out["temporal_ready"] = len(missing) == 0
        out["temporal_missing_files"] = ";".join(missing)
        rows.append(out)
    validated = pd.DataFrame(rows)
    ready = validated[validated.get("temporal_ready", False).astype(bool)].copy() if not validated.empty else validated
    report = {
        "root_count": int(len(validated)),
        "temporal_ready_root_count": int(len(ready)),
        "not_ready_root_count": int(len(validated) - len(ready)),
        "missing_file_examples": validated.loc[~validated.get("temporal_ready", False), ["root_path", "temporal_missing_files"]]
        .head(10)
        .to_dict(orient="records")
        if not validated.empty
        else [],
    }
    return validated, report


def build_temporal_sequence_manifest(
    root_index: pd.DataFrame,
    *,
    expected_steps: int = 48,
    allow_incomplete: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root_row in root_index.to_dict(orient="records"):
        root = Path(root_row["root_path"])
        scenario_root = Path(root_row["scenario_root_path"])
        summary_path = root / "per_step_summary.parquet"
        scenario_path = scenario_root / "scenario_manifest.parquet"
        labels_path = root / "labels.parquet"
        if not summary_path.exists() or not scenario_path.exists():
            continue
        summary = pd.read_parquet(
            summary_path,
            columns=[
                "scenario_id",
                "secondary_area_id",
                "time_index",
                "pf_converged",
                "primary_class",
                "v_min_pu",
                "max_line_loading_percent",
                "max_trafo_loading_percent",
                "stress_score",
            ],
        )
        scenarios = pd.read_parquet(
            scenario_path,
            columns=[
                "scenario_id",
                "secondary_area_id",
                "scenario_family",
                "production_proxy",
                "stress_training",
                "synthetic_stress",
                "synthetic_ev_session",
                "timesteps",
            ],
        )
        labels_valid = pd.DataFrame(columns=["scenario_id", "label_valid_for_gnn"])
        if labels_path.exists():
            labels = pd.read_parquet(labels_path, columns=["scenario_id", "label_valid_for_gnn", "pf_converged"])
            labels_valid = labels.groupby("scenario_id", as_index=False).agg(
                label_valid_for_gnn=("label_valid_for_gnn", lambda s: bool(pd.Series(s).fillna(False).astype(bool).all())),
                label_pf_converged=("pf_converged", lambda s: bool(pd.Series(s).fillna(False).astype(bool).all())),
            )
        scenario_meta = scenarios.merge(labels_valid, on="scenario_id", how="left")
        scenario_meta["label_valid_for_gnn"] = scenario_meta["label_valid_for_gnn"].fillna(True).astype(bool)
        scenario_meta["label_pf_converged"] = scenario_meta.get("label_pf_converged", True)
        grouped = summary.groupby("scenario_id")
        meta_by_scenario = scenario_meta.set_index("scenario_id").to_dict(orient="index")
        for scenario_id, part in grouped:
            time_values = sorted(pd.to_numeric(part["time_index"], errors="coerce").dropna().astype(int).unique().tolist())
            missing_steps = sorted(set(range(expected_steps)) - set(time_values))
            meta = meta_by_scenario.get(scenario_id, {})
            is_complete = len(time_values) == expected_steps and not missing_steps
            pf_converged_all = bool(part["pf_converged"].fillna(False).astype(bool).all())
            is_valid = bool(is_complete or allow_incomplete) and pf_converged_all and bool(meta.get("label_valid_for_gnn", True))
            rows.append(
                {
                    "sequence_id": stable_id(root_row.get("root_id"), scenario_id),
                    "root_id": root_row.get("root_id"),
                    "root_path": str(root),
                    "scenario_root_path": str(scenario_root),
                    "topology_root_path": str(root_row["topology_root_path"]),
                    "scenario_id": scenario_id,
                    "secondary_area_id": meta.get("secondary_area_id") or part["secondary_area_id"].iloc[0],
                    "scenario_family": meta.get("scenario_family", ""),
                    "production_proxy": bool(meta.get("production_proxy", False)),
                    "stress_training": bool(meta.get("stress_training", False)),
                    "synthetic_stress": bool(meta.get("synthetic_stress", False)),
                    "synthetic_ev_session": bool(meta.get("synthetic_ev_session", False)),
                    "step_count": int(len(time_values)),
                    "expected_steps": int(expected_steps),
                    "missing_step_count": int(len(missing_steps)),
                    "missing_steps": ",".join(map(str, missing_steps)),
                    "pf_converged_all": pf_converged_all,
                    "label_valid_for_gnn": bool(meta.get("label_valid_for_gnn", True)),
                    "sequence_valid_for_training": is_valid,
                    "worst_primary_class": _worst_class(part["primary_class"].astype(str).tolist()),
                    "max_stress_score": float(pd.to_numeric(part["stress_score"], errors="coerce").max()),
                }
            )
    manifest = pd.DataFrame(rows)
    report = {
        "sequence_count": int(len(manifest)),
        "valid_sequence_count": int(manifest["sequence_valid_for_training"].sum()) if not manifest.empty else 0,
        "area_count": int(manifest["secondary_area_id"].nunique()) if not manifest.empty else 0,
        "expected_steps": expected_steps,
        "allow_incomplete": allow_incomplete,
    }
    return manifest, report


def _worst_class(classes: list[str]) -> str:
    rank = {"SAFE": 0, "NEAR": 1, "VIOLATION": 2, "INFEASIBLE": 3}
    values = [cls if cls in rank else "VIOLATION" for cls in classes]
    return max(values, key=lambda item: rank[item]) if values else "VIOLATION"


def assign_area_splits(
    manifest: pd.DataFrame,
    *,
    seed: int = 20260527,
    ratios: dict[str, float] | None = None,
) -> pd.DataFrame:
    if manifest.empty:
        out = manifest.copy()
        out["split"] = []
        return out
    ratios = ratios or {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10}
    areas = manifest[["secondary_area_id", "worst_primary_class"]].drop_duplicates("secondary_area_id").copy()
    areas = areas.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(areas)
    n_train = max(1, int(round(n * ratios["train"])))
    n_val = max(1, int(round(n * ratios["validation"]))) if n >= 4 else 0
    n_cal = max(1, int(round(n * ratios["calibration"]))) if n >= 5 else 0
    split_values = ["train"] * n
    for idx in range(n_train, min(n_train + n_val, n)):
        split_values[idx] = "validation"
    for idx in range(n_train + n_val, min(n_train + n_val + n_cal, n)):
        split_values[idx] = "calibration"
    for idx in range(n_train + n_val + n_cal, n):
        split_values[idx] = "test"
    areas["split"] = split_values
    split_map = areas.set_index("secondary_area_id")["split"].to_dict()
    out = manifest.copy()
    out["split"] = out["secondary_area_id"].map(split_map).fillna("train")
    return out


def leakage_report(manifest: pd.DataFrame) -> dict[str, Any]:
    if manifest.empty or "split" not in manifest:
        return {"passed": False, "reason": "empty manifest or missing split"}
    area_split_count = manifest.groupby("secondary_area_id")["split"].nunique()
    return {
        "passed": bool(area_split_count.max() == 1),
        "area_count": int(area_split_count.size),
        "split_sequence_counts": manifest["split"].value_counts().to_dict(),
        "split_area_counts": manifest.groupby("split")["secondary_area_id"].nunique().to_dict(),
        "leaking_area_examples": area_split_count[area_split_count > 1].head(10).to_dict(),
    }


def build_temporal_cache(
    manifest: pd.DataFrame,
    cache_dir: Path,
    *,
    max_sequences: int | None = None,
    expected_steps: int = 48,
    force_rebuild: bool = False,
    progress_every: int = 100,
    checkpoint_every: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:

    cache_dir = Path(cache_dir)
    graph_dir = cache_dir / "sequences"
    graph_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "temporal_sequence_cache_manifest.csv"
    checkpoint_path = cache_dir / "temporal_sequence_cache_manifest.partial.csv"
    selected = manifest[manifest["sequence_valid_for_training"].astype(bool)].copy()
    if max_sequences is not None:
        selected = _limit_manifest_balanced(selected, int(max_sequences))
    if checkpoint_every is None:
        checkpoint_every = max(int(progress_every or 0), 250)
    manifest_candidates = [manifest_path, checkpoint_path]
    existing_manifest = next((path for path in manifest_candidates if path.exists()), None)
    if not force_rebuild and existing_manifest is not None:
        existing = pd.read_csv(existing_manifest)
        if "sequence_id" in existing and "cache_path" in existing:
            selected_ids = set(selected["sequence_id"].astype(str))
            existing = existing[existing["sequence_id"].astype(str).isin(selected_ids)].copy()
            existing["cache_exists"] = existing["cache_path"].map(_cache_file_usable)
            selected = selected[~selected["sequence_id"].astype(str).isin(set(existing.loc[existing["cache_exists"], "sequence_id"].astype(str)))].copy()
            if selected.empty and not existing.empty and bool(existing["cache_exists"].all()):
                existing = existing.drop(columns=["cache_exists"], errors="ignore")
                report = {
                    "built": True,
                    "reused_existing_cache": True,
                    "requested_sequence_count": int(len(existing)),
                    "cached_sequence_count": int(len(existing)),
                    "skipped_sequence_count": 0,
                    "skipped_examples": [],
                    "expected_steps": expected_steps,
                    "manifest_source": str(existing_manifest),
                }
                write_json(cache_dir / "temporal_sequence_cache_reuse_report.json", report)
                return existing, report
            cached_existing = existing.loc[existing["cache_exists"]].drop(columns=["cache_exists"], errors="ignore")
            if not selected.empty:
                reusable_remaining = _reuse_sibling_temporal_cache(selected, cache_dir, expected_steps=expected_steps)
                if reusable_remaining is not None:
                    reusable_frame, _ = reusable_remaining
                    cached_existing = pd.concat([cached_existing, reusable_frame], ignore_index=True, sort=False)
                    selected = selected[
                        ~selected["sequence_id"].astype(str).isin(set(reusable_frame["sequence_id"].astype(str)))
                    ].copy()
        else:
            cached_existing = pd.DataFrame()
    else:
        cached_existing = _recover_orphan_temporal_cache(selected, cache_dir, expected_steps=expected_steps)
        if not cached_existing.empty:
            selected = selected[
                ~selected["sequence_id"].astype(str).isin(set(cached_existing["sequence_id"].astype(str)))
            ].copy()
        if not selected.empty:
            reusable = _reuse_sibling_temporal_cache(selected, cache_dir, expected_steps=expected_steps)
            if reusable is not None:
                reusable_frame, reusable_report = reusable
                if len(reusable_frame) == len(selected):
                    cache_manifest = pd.concat([cached_existing, reusable_frame], ignore_index=True, sort=False)
                    report = dict(reusable_report)
                    report["cached_sequence_count"] = int(len(cache_manifest))
                    report["recovered_orphan_cache_count"] = int(len(cached_existing))
                    cache_manifest.to_csv(manifest_path, index=False)
                    write_json(cache_dir / "temporal_sequence_cache_report.json", report)
                    return cache_manifest, report
                cached_existing = pd.concat([cached_existing, reusable_frame], ignore_index=True, sort=False)
                selected = selected[
                    ~selected["sequence_id"].astype(str).isin(set(reusable_frame["sequence_id"].astype(str)))
                ].copy()
        elif cached_existing.empty:
            cached_existing = pd.DataFrame()
    cache_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    total = int(len(selected))
    processed = 0
    started = time.time()
    if total:
        print(f"Temporal cache build: {total} new sequences; existing reused={len(cached_existing)}")
    for root_path, root_part in selected.groupby("root_path", sort=False):
        root = Path(root_path)
        print(f"Loading root for cache: {root.name} ({len(root_part)} sequences)")
        scenario_root = Path(root_part["scenario_root_path"].iloc[0])
        topology_root = Path(root_part["topology_root_path"].iloc[0])
        topo_nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
        topo_edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
        node_labels = pd.read_parquet(root / "pf_node_labels.parquet")
        edge_labels = pd.read_parquet(root / "pf_edge_labels.parquet")
        summary = pd.read_parquet(root / "per_step_summary.parquet")
        injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
        for record in root_part.to_dict(orient="records"):
            try:
                cache_row = _write_one_sequence(
                    record,
                    topo_nodes,
                    topo_edges,
                    node_labels,
                    edge_labels,
                    summary,
                    injections,
                    graph_dir,
                    expected_steps=expected_steps,
                )
                cache_rows.append(cache_row)
            except Exception as exc:  # pragma: no cover - diagnostic path.
                skipped.append(
                    {
                        "sequence_id": record.get("sequence_id"),
                        "scenario_id": record.get("scenario_id"),
                        "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                    }
                )
            processed += 1
            if progress_every and (processed % int(progress_every) == 0 or processed == total):
                print(_eta_message("temporal cache", processed, total, started))
            if checkpoint_every and (len(cache_rows) % int(checkpoint_every) == 0) and cache_rows:
                partial = pd.concat([cached_existing, pd.DataFrame(cache_rows)], ignore_index=True, sort=False)
                partial.to_csv(checkpoint_path, index=False)
    cache_manifest = pd.concat([cached_existing, pd.DataFrame(cache_rows)], ignore_index=True, sort=False)
    report = {
        "built": True,
        "reused_existing_cache": bool(len(cached_existing)),
        "requested_sequence_count": int(len(selected)),
        "cached_sequence_count": int(len(cache_manifest)),
        "skipped_sequence_count": int(len(skipped)),
        "skipped_examples": skipped[:20],
        "expected_steps": expected_steps,
    }
    cache_manifest.to_csv(manifest_path, index=False)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    write_json(cache_dir / "temporal_sequence_cache_report.json", report)
    return cache_manifest, report


def _reuse_sibling_temporal_cache(
    selected: pd.DataFrame,
    cache_dir: Path,
    *,
    expected_steps: int,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Reuse a completed cache from another run when a notebook points at a new run cache."""

    if selected.empty:
        return None
    candidates = _candidate_cache_manifests(cache_dir)
    selected_ids = set(selected["sequence_id"].astype(str))
    selected_keys = set(_sequence_keys(selected))
    reusable_frames: list[pd.DataFrame] = []
    used_manifests: list[str] = []
    reused_ids: set[str] = set()
    reused_keys: set[str] = set()
    for candidate in candidates:
        try:
            existing = pd.read_csv(candidate)
        except Exception:
            continue
        if "cache_path" not in existing:
            continue
        remaining_ids = selected_ids - reused_ids
        remaining_keys = selected_keys - reused_keys
        if not remaining_ids and not remaining_keys:
            break
        reusable_parts: list[pd.DataFrame] = []
        if "sequence_id" in existing:
            by_id = existing[existing["sequence_id"].astype(str).isin(remaining_ids)].copy()
            if not by_id.empty:
                reusable_parts.append(by_id)
        if {"root_path", "scenario_id"}.issubset(existing.columns):
            existing_with_keys = existing.copy()
            existing_with_keys["__sequence_key"] = _sequence_keys(existing_with_keys)
            by_key = existing_with_keys[existing_with_keys["__sequence_key"].isin(remaining_keys)].copy()
            if not by_key.empty:
                reusable_parts.append(by_key.drop(columns=["__sequence_key"], errors="ignore"))
        reusable = (
            pd.concat(reusable_parts, ignore_index=True, sort=False).drop_duplicates("cache_path", keep="first")
            if reusable_parts
            else pd.DataFrame()
        )
        if reusable.empty:
            continue
        reusable["cache_exists"] = reusable["cache_path"].map(_cache_file_usable)
        reusable = reusable.loc[reusable["cache_exists"]].drop(columns=["cache_exists"], errors="ignore").copy()
        if reusable.empty:
            continue
        reusable = _overlay_reused_cache_metadata(reusable, selected)
        reusable_frames.append(reusable)
        used_manifests.append(str(candidate))
        if "sequence_id" in reusable:
            reused_ids.update(reusable["sequence_id"].astype(str).tolist())
        if {"root_path", "scenario_id"}.issubset(reusable.columns):
            reused_keys.update(_sequence_keys(reusable).astype(str).tolist())
        if len(reused_ids) >= len(selected_ids):
            break
    if reusable_frames:
        reusable = pd.concat(reusable_frames, ignore_index=True, sort=False)
        if "sequence_id" in reusable:
            reusable = reusable.drop_duplicates("sequence_id", keep="first")
        else:
            reusable = reusable.drop_duplicates("cache_path", keep="first")
        report = {
            "built": True,
            "reused_existing_cache": True,
            "reused_external_cache": True,
            "reused_external_cache_partial": bool(len(reusable) != len(selected)),
            "external_cache_manifest": used_manifests[0],
            "external_cache_manifests": used_manifests,
            "requested_sequence_count": int(len(selected)),
            "cached_sequence_count": int(len(reusable)),
            "skipped_sequence_count": 0,
            "skipped_examples": [],
            "expected_steps": expected_steps,
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        write_json(cache_dir / "temporal_sequence_cache_reuse_report.json", report)
        print(f"Temporal cache reuse: {len(reusable)} sequences from {len(used_manifests)} cache manifest(s)")
        return reusable, report
    return None


def _recover_orphan_temporal_cache(
    selected: pd.DataFrame,
    cache_dir: Path,
    *,
    expected_steps: int,
) -> pd.DataFrame:
    """Recover cache rows when .pt files exist but the final cache manifest was lost.

    This handles interrupted notebook runs: tensor files are written one by one, but
    older versions only wrote the manifest at the end. We can safely reconstruct the
    manifest from selected sequence IDs and existing `<sequence_id>.pt` files.
    """

    if selected.empty or "sequence_id" not in selected:
        return pd.DataFrame()
    selected = selected.copy()
    selected_ids = selected["sequence_id"].astype(str).tolist()
    selected_id_set = set(selected_ids)
    best_graph_dir: Path | None = None
    best_found_paths: dict[str, Path] = {}
    for graph_dir in _candidate_orphan_sequence_dirs(cache_dir):
        found_paths = {
            sequence_id: graph_dir / f"{sequence_id}.pt"
            for sequence_id in selected_ids
            if _cache_file_usable(graph_dir / f"{sequence_id}.pt")
        }
        if not found_paths:
            continue
        if len(found_paths) > len(best_found_paths):
            best_graph_dir = graph_dir
            best_found_paths = found_paths
        if len(best_found_paths) == len(selected_id_set):
            break
    if not best_found_paths or best_graph_dir is None:
        return pd.DataFrame()
    recovered = selected[selected["sequence_id"].astype(str).isin(best_found_paths)].copy()
    recovered["cache_path"] = recovered["sequence_id"].astype(str).map(lambda value: str(best_found_paths[value]))
    shape_info = _infer_temporal_cache_shape(next(iter(best_found_paths.values())), expected_steps=expected_steps)
    for key, value in shape_info.items():
        recovered[key] = value
    recovered["recovered_orphan_cache"] = True
    print(
        "Temporal orphan cache recovery: "
        f"{len(recovered)}/{len(selected_id_set)} selected sequences from {best_graph_dir}"
    )
    return recovered


def _candidate_orphan_sequence_dirs(cache_dir: Path) -> list[Path]:
    cache_dir = Path(cache_dir).resolve()
    candidates: list[Path] = [cache_dir / "sequences"]
    for parent in cache_dir.parents:
        if parent.name == "runs":
            candidates.extend(parent.glob("*/cache/sequences"))
            break
        if parent.name == "temporal_pf_opf":
            candidates.extend((parent / "runs").glob("*/cache/sequences"))
            candidates.extend((parent / "cache").glob("*/sequences"))
            break
    unique: dict[str, Path] = {}
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except Exception:
            continue
        if resolved.exists():
            unique[str(resolved)] = resolved
    return sorted(unique.values(), key=lambda path: path.stat().st_mtime, reverse=True)


def _infer_temporal_cache_shape(path: Path, *, expected_steps: int) -> dict[str, int]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    x = payload.get("x")
    edge_attr = payload.get("edge_attr")
    return {
        "node_count": int(x.shape[1]) if x is not None and getattr(x, "ndim", 0) >= 2 else 0,
        "edge_count": int(edge_attr.shape[0]) if edge_attr is not None and getattr(edge_attr, "ndim", 0) >= 1 else 0,
        "node_feature_count": int(x.shape[-1]) if x is not None and getattr(x, "ndim", 0) >= 1 else 0,
        "edge_feature_count": int(edge_attr.shape[-1]) if edge_attr is not None and getattr(edge_attr, "ndim", 0) >= 1 else 0,
        "time_steps": int(x.shape[0]) if x is not None and getattr(x, "ndim", 0) >= 1 else int(expected_steps),
    }


def _overlay_reused_cache_metadata(reusable: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Keep tensor cache paths from a reused run but use the current run's manifest metadata."""

    cache_columns = [
        col
        for col in reusable.columns
        if col not in selected.columns
        or col
        in {
            "cache_path",
            "node_count",
            "edge_count",
            "node_feature_count",
            "edge_feature_count",
            "time_steps",
        }
    ]
    if "sequence_id" in reusable and "sequence_id" in selected:
        right_cols = list(dict.fromkeys(["sequence_id", *cache_columns]))
        right = reusable[right_cols].drop_duplicates("sequence_id")
        merged = selected.merge(right, on="sequence_id", how="inner")
        if not merged.empty:
            return merged
    if {"root_path", "scenario_id"}.issubset(reusable.columns) and {"root_path", "scenario_id"}.issubset(selected.columns):
        left = selected.copy()
        right = reusable.copy()
        left["__sequence_key"] = _sequence_keys(left)
        right["__sequence_key"] = _sequence_keys(right)
        right_cols = list(dict.fromkeys(["__sequence_key", *cache_columns]))
        right = right[right_cols].drop_duplicates("__sequence_key")
        merged = left.merge(right, on="__sequence_key", how="inner").drop(columns=["__sequence_key"], errors="ignore")
        if not merged.empty:
            return merged
    return reusable


def _candidate_cache_manifests(cache_dir: Path) -> list[Path]:
    cache_dir = Path(cache_dir).resolve()
    cache_filename = "temporal_sequence_cache_manifest.csv"
    candidates: list[Path] = []
    for parent in cache_dir.parents:
        if parent.name == "runs":
            candidates.extend(parent.glob(f"*/cache/{cache_filename}"))
            break
        if parent.name == "temporal_pf_opf":
            candidates.extend((parent / "runs").glob(f"*/cache/{cache_filename}"))
            candidates.extend((parent / "cache").glob(f"*/{cache_filename}"))
            break
    candidates = [
        path.resolve()
        for path in candidates
        if path.exists() and path.resolve() != (cache_dir / cache_filename).resolve()
    ]
    return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)


def _cache_file_usable(value: Any) -> bool:
    try:
        path = Path(str(value))
        return path.exists() and path.is_file() and path.stat().st_size > 0 and zipfile.is_zipfile(path)
    except Exception:
        return False


def _sequence_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["root_path"].astype(str) + "||" + frame["scenario_id"].astype(str)


def _limit_manifest_balanced(manifest: pd.DataFrame, max_sequences: int) -> pd.DataFrame:
    if len(manifest) <= max_sequences:
        return manifest.copy()
    if "split" not in manifest:
        return manifest.head(max_sequences).copy()
    split_order = ["train", "validation", "calibration", "test"]
    minimum_parts = []
    remaining_parts = []
    for split in split_order:
        part = manifest[manifest["split"].astype(str).eq(split)]
        if not part.empty and len(minimum_parts) < max_sequences:
            minimum_parts.append(part.head(1))
            remaining_parts.append(part.iloc[1:])
    selected = pd.concat(minimum_parts, ignore_index=False) if minimum_parts else manifest.iloc[0:0].copy()
    remaining_count = max_sequences - len(selected)
    if remaining_count > 0:
        remaining = pd.concat(remaining_parts + [manifest[~manifest.index.isin(selected.index)]], ignore_index=False)
        remaining = remaining[~remaining.index.duplicated(keep="first")]
        selected = pd.concat([selected, remaining.head(remaining_count)], ignore_index=False)
    return selected.sort_index().copy()


def _eta_message(label: str, done: int, total: int, started: float) -> str:
    elapsed = max(time.time() - started, 1e-9)
    rate = done / elapsed
    remaining = max(total - done, 0)
    eta_seconds = remaining / max(rate, 1e-9)
    return (
        f"{label}: {done}/{total} "
        f"({done / max(total, 1):.1%}), elapsed={elapsed / 60:.1f} min, "
        f"rate={rate:.2f}/s, eta={eta_seconds / 60:.1f} min"
    )


def _write_one_sequence(
    record: dict[str, Any],
    topo_nodes: pd.DataFrame,
    topo_edges: pd.DataFrame,
    node_labels: pd.DataFrame,
    edge_labels: pd.DataFrame,
    summary: pd.DataFrame,
    injections: pd.DataFrame,
    graph_dir: Path,
    *,
    expected_steps: int,
) -> dict[str, Any]:
    import torch

    scenario_id = str(record["scenario_id"])
    str(record["secondary_area_id"])
    seq_nodes = node_labels[node_labels["scenario_id"].astype(str).eq(scenario_id)].copy()
    seq_edges = edge_labels[edge_labels["scenario_id"].astype(str).eq(scenario_id)].copy()
    seq_summary = summary[summary["scenario_id"].astype(str).eq(scenario_id)].copy()
    seq_injections = injections[injections["scenario_id"].astype(str).eq(scenario_id)].copy()
    if seq_nodes.empty or seq_edges.empty or seq_summary.empty:
        raise ValueError("missing node/edge/summary rows")
    node_ids = sorted(seq_nodes["node_id"].astype(str).unique().tolist())
    edge_ids = sorted(seq_edges["edge_id"].astype(str).unique().tolist())
    if not node_ids or not edge_ids:
        raise ValueError("empty node or edge ids")
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    edge_index_map = {edge_id: idx for idx, edge_id in enumerate(edge_ids)}
    first_edges = seq_edges.sort_values(["time_index", "edge_id"]).drop_duplicates("edge_id").copy()
    src = first_edges["from_node_id"].astype(str).map(node_index)
    dst = first_edges["to_node_id"].astype(str).map(node_index)
    edge_mask = src.notna() & dst.notna()
    first_edges = first_edges.loc[edge_mask].copy()
    src = src.loc[edge_mask].astype(int).to_numpy()
    dst = dst.loc[edge_mask].astype(int).to_numpy()
    if len(src) == 0:
        raise ValueError("no edge endpoints map to nodes")
    edge_index_np = np.vstack([src, dst])
    edge_index_np = np.concatenate([edge_index_np, edge_index_np[[1, 0], :]], axis=1)
    first_nodes = seq_nodes.sort_values(["time_index", "node_id"]).drop_duplicates("node_id").copy()
    topo_node_cols = [col for col in ["electrical_node_id", "node_type", "feeder_id"] if col in topo_nodes.columns]
    if topo_node_cols and "electrical_node_id" in topo_node_cols:
        first_nodes = first_nodes.merge(
            topo_nodes[topo_node_cols].rename(columns={"electrical_node_id": "node_id"}),
            on="node_id",
            how="left",
            suffixes=("", "_topology"),
        )
        for col in ("node_type", "feeder_id"):
            top_col = f"{col}_topology"
            if top_col in first_nodes:
                first_nodes[col] = first_nodes.get(col, pd.Series("", index=first_nodes.index)).fillna(first_nodes[top_col])
    node_feature_frames: list[pd.DataFrame] = []
    node_targets: list[np.ndarray] = []
    for time_idx in range(expected_steps):
        step_nodes = seq_nodes[seq_nodes["time_index"].astype(int).eq(time_idx)].copy()
        step_nodes = pd.DataFrame({"node_id": node_ids}).merge(step_nodes, on="node_id", how="left")
        step_nodes["node_type"] = step_nodes.get("node_type", "").fillna("")
        step_nodes["feeder_id"] = step_nodes.get("feeder_id", "").fillna("")
        matrix, node_cols = build_node_feature_matrix(step_nodes)
        node_feature_frames.append(matrix)
        node_targets.append(pd.to_numeric(step_nodes["vm_pu"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32))
    edge_matrix, edge_cols = build_edge_feature_matrix(first_edges)
    edge_attr_np = edge_matrix.to_numpy(dtype=np.float32)
    edge_attr_np = np.concatenate([edge_attr_np, edge_attr_np], axis=0)
    edge_targets: list[np.ndarray] = []
    directed_edge_ids = first_edges["edge_id"].astype(str).tolist()
    for time_idx in range(expected_steps):
        step_edges = seq_edges[seq_edges["time_index"].astype(int).eq(time_idx)].copy()
        step_edges["_edge_order"] = step_edges["edge_id"].astype(str).map(edge_index_map)
        step_edges = pd.DataFrame({"edge_id": directed_edge_ids}).merge(step_edges, on="edge_id", how="left")
        values = pd.to_numeric(step_edges["loading_percent"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        edge_targets.append(np.concatenate([values, values], axis=0))
    seq_summary = seq_summary.sort_values("time_index")
    graph_y = seq_summary[TEMPORAL_GRAPH_TARGETS].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    if graph_y.shape[0] != expected_steps:
        raise ValueError(f"expected {expected_steps} graph target steps, got {graph_y.shape[0]}")
    class_values = seq_summary["primary_class"].astype(str).tolist()
    class_idx = np.array([CLASS_ORDER.index(cls) if cls in CLASS_ORDER else CLASS_ORDER.index("VIOLATION") for cls in class_values], dtype=np.int64)
    x = np.stack([frame.to_numpy(dtype=np.float32) for frame in node_feature_frames], axis=0)
    y_node = np.stack(node_targets, axis=0)[..., None]
    y_edge = np.stack(edge_targets, axis=0)[..., None]
    injection_summary = _injection_summary(seq_injections, expected_steps)
    payload = {
        "x": torch.tensor(x, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index_np, dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr_np, dtype=torch.float32),
        "y_node": torch.tensor(y_node, dtype=torch.float32),
        "y_edge": torch.tensor(y_edge, dtype=torch.float32),
        "y_graph": torch.tensor(graph_y, dtype=torch.float32),
        "y_class": torch.tensor(class_idx, dtype=torch.long),
        "injection_summary": torch.tensor(injection_summary, dtype=torch.float32),
        "node_ids": node_ids,
        "edge_ids": directed_edge_ids,
        "node_feature_columns": node_cols,
        "edge_feature_columns": edge_cols,
        "record": dict(record),
    }
    path = graph_dir / f"{record['sequence_id']}.pt"
    torch.save(payload, path)
    return {
        **record,
        "cache_path": str(path),
        "node_count": int(len(node_ids)),
        "edge_count": int(len(directed_edge_ids)),
        "node_feature_count": int(x.shape[-1]),
        "edge_feature_count": int(edge_attr_np.shape[-1]),
        "time_steps": int(expected_steps),
    }


def _injection_summary(injections: pd.DataFrame, expected_steps: int) -> np.ndarray:
    if injections.empty:
        return np.zeros((expected_steps, 6), dtype=np.float32)
    pivot = (
        injections.assign(
            p_kw=pd.to_numeric(injections.get("p_kw", 0.0), errors="coerce").fillna(0.0),
            q_kvar=pd.to_numeric(injections.get("q_kvar", 0.0), errors="coerce").fillna(0.0),
        )
        .groupby(["time_index", "injection_type"])[["p_kw", "q_kvar"]]
        .sum()
        .reset_index()
    )
    rows: list[list[float]] = []
    for time_idx in range(expected_steps):
        part = pivot[pivot["time_index"].astype(int).eq(time_idx)]
        base = part[part["injection_type"].astype(str).str.contains("base", case=False, na=False)]
        ev = part[part["injection_type"].astype(str).str.contains("ev", case=False, na=False)]
        rows.append(
            [
                float(base["p_kw"].sum()),
                float(base["q_kvar"].sum()),
                float(ev["p_kw"].sum()),
                float(ev["q_kvar"].sum()),
                float(part["p_kw"].sum()),
                float(part["q_kvar"].sum()),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def validate_cache_manifest(cache_manifest: pd.DataFrame) -> dict[str, Any]:
    if cache_manifest.empty:
        return {"schema_consistent": False, "reason": "empty cache manifest"}
    node_widths = sorted(cache_manifest["node_feature_count"].dropna().astype(int).unique().tolist())
    edge_widths = sorted(cache_manifest["edge_feature_count"].dropna().astype(int).unique().tolist())
    time_steps = sorted(cache_manifest["time_steps"].dropna().astype(int).unique().tolist())
    cache_paths = cache_manifest.get("cache_path", pd.Series(dtype=str)).astype(str)
    missing_or_empty = [path for path in cache_paths if not _cache_file_usable(path)]
    report = {
        "schema_consistent": len(node_widths) == 1 and len(edge_widths) == 1 and len(time_steps) == 1 and not missing_or_empty,
        "node_feature_widths": node_widths,
        "edge_feature_widths": edge_widths,
        "time_steps": time_steps,
        "sequence_count": int(len(cache_manifest)),
        "missing_or_empty_cache_file_count": int(len(missing_or_empty)),
        "missing_or_empty_cache_file_examples": missing_or_empty[:10],
    }
    if not report["schema_consistent"]:
        raise ValueError(f"Inconsistent temporal cache schema: {report}")
    return report
