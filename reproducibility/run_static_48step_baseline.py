#!/usr/bin/env python
"""Static per-step tabular baselines evaluated on the same 48-step worst-case protocol as EdgeTemporalPFNet.

Stages
------
1. One-pass, resumable, streaming feature extraction from the cached ``<sequence_id>.pt`` tensors
   (train 39,367 / calibration 5,767 / test 6,028 sequences, 48 rows per sequence, float32).
   Two feature tiers are produced per time step:
     Tier A  (9)  : injection_summary (6) + step index + sin/cos(2*pi*t/48)
     Tier B  (A+) : leakage-free static topology + spatial load summary derived from ``x`` and ``edge_attr``
   Targets per step: y_graph[:, :3] = [v_min_pu, max_line_loading_percent, max_trafo_loading_percent]
   and the true step class under ``class_policy_v1_2026_05_28``.
   Also writes ``train_ev_peak_envelope.json`` (train-only area list + SHA-256 + EV peak statistics).
2. Train static per-step models (HistGradientBoosting regressor + classifier, optional RandomForest).
3. Matched evaluation: worst-case aggregation (VIOLATION > NEAR > SAFE) over the 48 steps -> one schedule
   verdict, side-by-side vs EdgeTemporalPFNet, honest calibration quantiles + UQ/Physics gates,
   sequence-cluster bootstrap CIs and paired McNemar / sign-flip tests.

Nothing under the repository source tree, extra/ or the paper folder is modified (they are only read).

Usage
-----
  python reproducibility/run_static_48step_baseline.py --smoke            # tiny end-to-end check -> revision_outputs/smoke_static/
  python reproducibility/run_static_48step_baseline.py                    # full run (extraction resumes automatically)
  python reproducibility/run_static_48step_baseline.py --skip-extract     # reuse revision_outputs/static_features_cache/
  python reproducibility/run_static_48step_baseline.py --skip-extract --include-rf
  python reproducibility/run_static_48step_baseline.py --eval-only        # Stage 3 only, from saved revision_outputs predictions
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.dont_write_bytecode = True  # never drop __pycache__ into the repository when importing its policy modules

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = Path(os.environ.get("GEAS_REPRO_BUNDLE_DIR") or (ROOT / "extra")).expanduser().resolve()
MANIFEST_RUN = BUNDLE_ROOT / "runs" / "temporal_pf_opf_full_20260604T030957Z"
MANIFEST_CSV = MANIFEST_RUN / "temporal_sequence_manifest.csv"
EDGE_CSV = MANIFEST_RUN / "temporal_torch_model_predictions.csv"
SEQ_DIR = BUNDLE_ROOT / "runs" / "temporal_pf_opf_full_20260531T194317Z" / "cache" / "sequences"
GEAS_ROOT = ROOT
REV_OUT = Path(os.environ.get("GEAS_REVISION_OUTPUTS_DIR") or (ROOT / "revision_outputs")).expanduser().resolve()
EDGE_FULL_PARQUET = REV_OUT / "test_predictions_full.parquet"
HONEST_CAL_JSON = REV_OUT / "honest_calibration.json"

def _disp(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

N_STEPS = 48
SEED_MODEL = 20260604
SEED_SUBSAMPLE = 20260528
SUBSAMPLE_N = 1024
EXPECTED_COUNTS = {"train": 39367, "calibration": 5767, "test": 6028}
EXPECTED_TRAIN_AREAS = 2629
REGISTRY_ALL_AREAS_SHA256 = "2ae202d5d70effc22a95dc3272aa40a14359cfee1b176a56c0877de0584d7165"
REGISTRY_VOLTAGE_Q = 0.02572793960571301  # released (test-fit, leaky) quantiles; used only for matched comparison
REGISTRY_LOADING_Q = 25.092823863029473
CLASS_NAMES = ["SAFE", "NEAR", "VIOLATION"]
CLASS_POLICY_VERSION = "class_policy_v1_2026_05_28"
FEATURE_SCHEMA_VERSION = "static_tabular_v1"
EDGE_MODEL = "edge_temporal_pfnet"
TARGET_NAMES = ["v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent"]
SPLITS = ("train", "calibration", "test")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Read-only imports of the project's feature / class policy modules
# ----------------------------------------------------------------------------------------------------------------
def load_project_policy() -> tuple[Any, Any]:
    """Return (features_module, class_policy_module) imported read-only from the repository."""
    if str(GEAS_ROOT) not in sys.path:
        sys.path.insert(0, str(GEAS_ROOT))
    from implementation_root.surrogate.pf_opf_v2 import class_policy, features  # type: ignore

    return features, class_policy


FEATURES_MOD, POLICY_MOD = load_project_policy()
FORBIDDEN = list(FEATURES_MOD.FORBIDDEN_FEATURES)
assert POLICY_MOD.CLASS_POLICY_VERSION == CLASS_POLICY_VERSION, POLICY_MOD.CLASS_POLICY_VERSION


def step_class_codes(v_min: Any, line: Any, trafo: Any) -> np.ndarray:
    """Vectorised class_policy_v1_2026_05_28 (v_max defaults to 1.0 exactly as classes_from_pf_targets does).

    0=SAFE, 1=NEAR, 2=VIOLATION.  Voltage: <0.95 violation, <0.97 near.  Thermal: max(line,trafo) >=100 violation,
    >=90 near.  Non-finite v_min -> violation, non-finite loading -> 0 (same as stress_score.py).
    """
    v = np.asarray(v_min, dtype=np.float64)
    ln = np.nan_to_num(np.asarray(line, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tr = np.nan_to_num(np.asarray(trafo, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vrank = np.where(~np.isfinite(v) | (v < 0.95), 2, np.where(v < 0.97, 1, 0))
    worst = np.maximum(ln, tr)
    trank = np.where(worst >= 100.0, 2, np.where(worst >= 90.0, 1, 0))
    return np.maximum(vrank, trank).astype(np.int8)


def verify_vectorised_policy(n: int = 4000, seed: int = 7) -> None:
    """Cross-check the vectorised policy against the official repository implementation (incl. boundary values)."""
    rng = np.random.default_rng(seed)
    v = np.concatenate([rng.uniform(0.85, 1.08, n), [0.95, 0.97, 0.9499999, 0.9700001, 0.0, np.nan, 1.0]])
    line = np.concatenate([rng.uniform(0, 160, n), [90.0, 100.0, 89.999, 99.999, 0.0, 120.0, np.nan]])
    trafo = np.concatenate([rng.uniform(0, 160, n), [0.0, 0.0, 90.0, 100.0, 0.0, 0.0, 0.0]])
    official = POLICY_MOD.classes_from_pf_targets(v, line, trafo)
    mine = np.array(CLASS_NAMES)[step_class_codes(v, line, trafo)]
    bad = int((official != mine).sum())
    if bad:
        raise AssertionError(f"vectorised class policy disagrees with official policy on {bad}/{len(v)} rows")
    log(f"class policy check: vectorised == official on {len(v)} rows ({CLASS_POLICY_VERSION})")


# ----------------------------------------------------------------------------------------------------------------
# Feature definitions
# ----------------------------------------------------------------------------------------------------------------
TIER_A_NAMES = [
    "inj_base_p_kw",
    "inj_base_q_kvar",
    "inj_ev_p_kw",
    "inj_ev_q_kvar",
    "inj_total_p_kw",
    "inj_total_q_kvar",
    "step_index",
    "sin_2pi_t_48",
    "cos_2pi_t_48",
]
N_A = len(TIER_A_NAMES)
EV_PEAK_COL = TIER_A_NAMES.index("inj_ev_p_kw")  # == injection_summary[:, 2]

NODE_TYPES = ["backbone_node", "branch_node", "public_ev", "service_terminal", "transformer", "missing", "other"]
EDGE_TYPES = [
    "lv_backbone_road_segment",
    "lv_branch_road_segment",
    "public_ev_lateral",
    "service_lateral",
    "transformer_link",
    "missing",
    "other",
]
STATIC_B_NAMES = (
    ["n_nodes", "n_edges", "n_feeders"]
    + [f"{c}_{s}" for c in ("depth", "path_r_ohm", "path_x_ohm") for s in ("max", "mean", "p95")]
    + ["max_i_ka_min", "max_i_ka_mean", "r_ohm_per_km_max", "r_ohm_per_km_mean", "x_ohm_per_km_max", "x_ohm_per_km_mean"]
    + ["length_km_max", "length_km_mean", "length_km_sum"]
    + [f"n_node_{t}" for t in NODE_TYPES]
    + [f"n_edge_{t}" for t in EDGE_TYPES]
)
STEP_B_NAMES = [
    "ev_p_kw_max",
    "ev_p_kw_std",
    "ev_p_kw_top1_share",
    "ev_p_kw_active_nodes",
    "total_p_kw_max",
    "total_p_kw_std",
    "total_p_kw_top1_share",
    "base_p_kw_max",
    "total_q_kvar_max",
    "vdrop_proxy_total",  # sum_i (P_i*R_i + Q_i*X_i) with path R/X to root (inputs only)
    "vdrop_proxy_ev",
    "load_to_min_cap",  # sum total P / (0.4 kV * sqrt(3) * min max_i_ka)
]
TIER_B_EXTRA_NAMES = STATIC_B_NAMES + STEP_B_NAMES
FEATURE_NAMES = TIER_A_NAMES + TIER_B_EXTRA_NAMES
N_F = len(FEATURE_NAMES)
SCHEMA_HASH = hashlib.sha256(
    json.dumps({"v": FEATURE_SCHEMA_VERSION, "names": FEATURE_NAMES, "policy": CLASS_POLICY_VERSION}).encode()
).hexdigest()[:16]


def assert_no_leakage(feature_names: list[str]) -> None:
    present = sorted(set(feature_names) & set(FORBIDDEN))
    if present:
        raise ValueError(f"Forbidden leakage features among tabular features: {present}")
    for name in feature_names:
        for token in FORBIDDEN:
            if len(token) >= 6 and token in name:
                raise ValueError(f"Feature {name!r} contains forbidden token {token!r}")
    FEATURES_MOD.assert_no_forbidden_features(list(feature_names), "static tabular feature matrix")
    # target-like names must never appear
    for tgt in TARGET_NAMES + ["stress_score", "primary_class", "y_graph", "y_class", "y_node", "y_edge"]:
        if any(tgt == n or n.startswith(tgt) for n in feature_names):
            raise ValueError(f"Target-like feature present: {tgt}")


def _check_payload_columns(node_cols: list[str], edge_cols: list[str]) -> None:
    allowed_n = set(FEATURES_MOD.ALLOWED_NODE_FEATURES) | set(FEATURES_MOD.COMMON_NODE_NUMERIC_FEATURES)
    allowed_e = set(FEATURES_MOD.ALLOWED_EDGE_FEATURES) | set(FEATURES_MOD.COMMON_EDGE_NUMERIC_FEATURES)
    for c in node_cols:
        if c not in allowed_n and not c.startswith(("node_node_type_", "node_feeder_id_")):
            raise ValueError(f"Unexpected node feature column in cache: {c}")
    for c in edge_cols:
        if c not in allowed_e and not c.startswith(("edge_edge_type_", "edge_feeder_id_")):
            raise ValueError(f"Unexpected edge feature column in cache: {c}")
    assert_no_leakage(list(node_cols) + list(edge_cols))


def _top1_share(p: np.ndarray) -> np.ndarray:
    a = np.abs(p)
    return a.max(axis=1) / (a.sum(axis=1) + 1e-9)


def extract_sequence(path: Path) -> dict[str, np.ndarray]:
    """Load one cached sequence and return Tier A+B per-step features and targets (all float32)."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    x = payload["x"].numpy()  # (48, N, 31)
    edge_attr = payload["edge_attr"].numpy()  # (2E, 26): the first E rows are the undirected edges, repeated once
    inj = payload["injection_summary"].numpy().astype(np.float32)  # (48, 6)
    y_graph = payload["y_graph"].numpy()
    ncols = list(payload["node_feature_columns"])
    ecols = list(payload["edge_feature_columns"])
    _check_payload_columns(ncols, ecols)
    if x.shape[0] != N_STEPS or inj.shape[0] != N_STEPS or y_graph.shape[0] != N_STEPS:
        raise ValueError(f"{path.name}: expected {N_STEPS} steps, got x={x.shape} inj={inj.shape} y={y_graph.shape}")
    ni = {c: i for i, c in enumerate(ncols)}
    ei = {c: i for i, c in enumerate(ecols)}
    n_nodes = x.shape[1]
    n_dir = edge_attr.shape[0]
    n_edges = n_dir // 2
    e = edge_attr[:n_edges]  # undirected edges (the stored second half only duplicates them)

    t = np.arange(N_STEPS, dtype=np.float32)
    tier_a = np.concatenate(
        [inj, t[:, None], np.sin(2 * np.pi * t / N_STEPS)[:, None], np.cos(2 * np.pi * t / N_STEPS)[:, None]], axis=1
    ).astype(np.float32)

    # ---- static topology (node/edge attributes that do not change with t) ----
    x0 = x[0]
    depth, pr, px = x0[:, ni["depth_to_root"]], x0[:, ni["path_r_ohm_to_root"]], x0[:, ni["path_x_ohm_to_root"]]
    cap = e[:, ei["max_i_ka"]]
    cap_pos = cap[cap > 0]
    min_cap = float(cap_pos.min()) if cap_pos.size else 1.0
    feeders = sum(
        1 for c in ncols if c.startswith("node_feeder_id_feeder_") and float(x0[:, ni[c]].sum()) > 0.0
    )
    static: list[float] = [float(n_nodes), float(n_edges), float(feeders)]
    for arr in (depth, pr, px):
        static += [float(arr.max()), float(arr.mean()), float(np.percentile(arr, 95))]
    static += [
        float(cap.min()),
        float(cap.mean()),
        float(e[:, ei["r_ohm_per_km"]].max()),
        float(e[:, ei["r_ohm_per_km"]].mean()),
        float(e[:, ei["x_ohm_per_km"]].max()),
        float(e[:, ei["x_ohm_per_km"]].mean()),
        float(e[:, ei["length_km"]].max()),
        float(e[:, ei["length_km"]].mean()),
        float(e[:, ei["length_km"]].sum()),
    ]
    static += [float(x0[:, ni[f"node_node_type_{tn}"]].sum()) if f"node_node_type_{tn}" in ni else 0.0 for tn in NODE_TYPES]
    static += [float(e[:, ei[f"edge_edge_type_{tn}"]].sum()) if f"edge_edge_type_{tn}" in ei else 0.0 for tn in EDGE_TYPES]
    static_arr = np.broadcast_to(np.asarray(static, dtype=np.float32), (N_STEPS, len(static)))

    # ---- per-step spatial load summary ----
    ev_p = x[:, :, ni["ev_p_kw"]]
    ev_q = x[:, :, ni["ev_q_kvar"]]
    tot_p = x[:, :, ni["total_p_kw"]]
    tot_q = x[:, :, ni["total_q_kvar"]]
    base_p = x[:, :, ni["base_p_kw"]]
    step_feats = np.stack(
        [
            ev_p.max(axis=1),
            ev_p.std(axis=1),
            _top1_share(ev_p),
            (ev_p > 0.01).sum(axis=1).astype(np.float32),
            tot_p.max(axis=1),
            tot_p.std(axis=1),
            _top1_share(tot_p),
            base_p.max(axis=1),
            tot_q.max(axis=1),
            (tot_p * pr[None, :] + tot_q * px[None, :]).sum(axis=1),
            (ev_p * pr[None, :] + ev_q * px[None, :]).sum(axis=1),
            tot_p.sum(axis=1) / (0.4 * math.sqrt(3.0) * 1000.0 * min_cap),
        ],
        axis=1,
    ).astype(np.float32)

    feats = np.concatenate([tier_a, static_arr, step_feats], axis=1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert feats.shape == (N_STEPS, N_F), feats.shape
    return {
        "X": feats,
        "Y": y_graph[:, :3].astype(np.float32),
        "y_class_file": payload["y_class"].numpy().astype(np.int8),
    }


# ----------------------------------------------------------------------------------------------------------------
# Stage 1 - streaming extraction (chunked, resumable)
# ----------------------------------------------------------------------------------------------------------------
def chunk_path(cache_dir: Path, split: str, idx: int) -> Path:
    return cache_dir / f"{split}_chunk_{idx:05d}.npz"


def chunk_is_valid(path: Path, expected_ids: list[str]) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["schema"]) != SCHEMA_HASH:
                return False
            return list(z["seq_ids"]) == list(expected_ids)
    except Exception:
        return False


def extract_split(
    split: str, ids: list[str], cache_dir: Path, chunk_size: int, resume: bool, workers: int, allow_extract: bool
) -> None:
    n = len(ids)
    n_chunks = math.ceil(n / chunk_size)
    started = time.time()
    done_seq = 0
    for ci in range(n_chunks):
        sub = ids[ci * chunk_size : (ci + 1) * chunk_size]
        p = chunk_path(cache_dir, split, ci)
        if resume and chunk_is_valid(p, sub):
            done_seq += len(sub)
            continue
        if not allow_extract:
            raise FileNotFoundError(
                f"--skip-extract given but cache chunk {p.name} is missing/stale; rerun without --skip-extract"
            )
        paths = [SEQ_DIR / f"{sid}.pt" for sid in sub]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = list(ex.map(extract_sequence, paths))
        X = np.stack([r["X"] for r in results]).astype(np.float32)
        Y = np.stack([r["Y"] for r in results]).astype(np.float32)
        y_file = np.stack([r["y_class_file"] for r in results]).astype(np.int8)
        y_cls = step_class_codes(Y[..., 0], Y[..., 1], Y[..., 2])
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            seq_ids=np.asarray(sub, dtype="U32"),
            X=X,
            Y=Y,
            y_class=y_cls,
            y_class_file=y_file,
            schema=np.asarray(SCHEMA_HASH),
        )
        os.replace(tmp, p)
        done_seq += len(sub)
        el = time.time() - started
        log(f"  [{split}] chunk {ci + 1}/{n_chunks} written ({done_seq}/{n} seq, {done_seq / max(el, 1e-9):.1f} seq/s)")
        del results, X, Y, y_file, y_cls
        gc.collect()


def load_split(split: str, ids: list[str], cache_dir: Path, chunk_size: int) -> dict[str, np.ndarray]:
    n = len(ids)
    X = np.empty((n, N_STEPS, N_F), dtype=np.float32)
    Y = np.empty((n, N_STEPS, 3), dtype=np.float32)
    yc = np.empty((n, N_STEPS), dtype=np.int8)
    yf = np.empty((n, N_STEPS), dtype=np.int8)
    for ci in range(math.ceil(n / chunk_size)):
        lo, hi = ci * chunk_size, min(n, (ci + 1) * chunk_size)
        with np.load(chunk_path(cache_dir, split, ci), allow_pickle=False) as z:
            if list(z["seq_ids"]) != ids[lo:hi]:
                raise ValueError(f"chunk {split}/{ci} id mismatch")
            X[lo:hi], Y[lo:hi], yc[lo:hi], yf[lo:hi] = z["X"], z["Y"], z["y_class"], z["y_class_file"]
    return {"X": X, "Y": Y, "y_class": yc, "y_class_file": yf}


def sha256_lines(values: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def pct_stats(a: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    return {
        "max": float(a.max()),
        "p99": float(np.percentile(a, 99)),
        "p95": float(np.percentile(a, 95)),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "n": int(a.size),
    }


def write_envelope(
    out_path: Path, manifest: pd.DataFrame, train_ids: list[str], cache_dir: Path, chunk_size: int, smoke: bool
) -> dict[str, Any]:
    train_areas = sorted(manifest.loc[manifest["split"] == "train", "secondary_area_id"].astype(str).unique().tolist())
    all_areas = sorted(manifest["secondary_area_id"].astype(str).unique().tolist())
    all_hash = sha256_lines(all_areas)
    peaks, step_ev = [], []
    for ci in range(math.ceil(len(train_ids) / chunk_size)):
        with np.load(chunk_path(cache_dir, "train", ci), allow_pickle=False) as z:
            ev = z["X"][:, :, EV_PEAK_COL]
        peaks.append(ev.max(axis=1))
        step_ev.append(ev.ravel())
    peaks_a, step_a = np.concatenate(peaks), np.concatenate(step_ev)
    seq_stats = pct_stats(peaks_a)
    complete = bool(len(train_ids) == EXPECTED_COUNTS["train"] and not smoke)
    if not smoke and len(train_areas) != EXPECTED_TRAIN_AREAS:
        raise AssertionError(f"expected {EXPECTED_TRAIN_AREAS} train areas, got {len(train_areas)}")
    payload = {
        "schema": "train_ev_peak_envelope_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "complete": complete,
        "smoke_partial_peak_stats": bool(smoke),
        "source_manifest": str(_disp(MANIFEST_CSV)),
        "split": "train",
        "n_train_sequences_used_for_peak_stats": int(len(train_ids)),
        "n_train_areas": len(train_areas),
        "area_hash_method": "sha256(utf-8('\\n'.join(sorted(secondary_area_id))))",
        "secondary_area_ids_sha256": sha256_lines(train_areas),
        "secondary_area_ids": train_areas,
        "all_areas_sha256_check": {
            "n_areas": len(all_areas),
            "sha256": all_hash,
            "matches_released_ood_support_json": bool(all_hash == REGISTRY_ALL_AREAS_SHA256),
            "released_sha256": REGISTRY_ALL_AREAS_SHA256,
        },
        "peak_ev_definition": (
            "per-sequence peak = max over the 48 steps of injection_summary[:, 2] (EV P kW); "
            "statistics are over train sequences. max_ev_kw is what OODGate compares to peak_ev_kw."
        ),
        "max_ev_kw": seq_stats["max"],
        "p99_ev_kw": seq_stats["p99"],
        "p95_ev_kw": seq_stats["p95"],
        "median_ev_kw": seq_stats["median"],
        "peak_ev_kw_per_sequence": seq_stats,
        "ev_kw_per_step_all_train_steps": pct_stats(step_a),
        "ood_gate_rule_reference": "uq_ood.py OODGate: area not in list -> fail; peak > 1.25*max_ev_kw -> fail; peak > max_ev_kw -> warn",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(
        f"envelope saved: {out_path} | train areas={len(train_areas)} sha256={payload['secondary_area_ids_sha256'][:12]}... "
        f"max_ev_kw={seq_stats['max']:.2f} p99={seq_stats['p99']:.2f} p95={seq_stats['p95']:.2f} median={seq_stats['median']:.2f}"
    )
    return payload


# ----------------------------------------------------------------------------------------------------------------
# Stage 2 - models
# ----------------------------------------------------------------------------------------------------------------
MODEL_LABELS = {
    EDGE_MODEL: "EdgeTemporalPFNet",
    "hgb_reg_ab": "HistGB-Regressor (Tier A+B)",
    "hgb_clf_ab": "HistGB-Classifier (Tier A+B)",
    "hgb_reg_a": "HistGB-Regressor (Tier A only)",
    "hgb_clf_a": "HistGB-Classifier (Tier A only)",
    "rf_reg_ab": "RandomForest-Regressor (Tier A+B)",
    "rf_clf_ab": "RandomForest-Classifier (Tier A+B)",
}


def tier_slice(tier: str) -> slice:
    return slice(0, N_A) if tier == "a" else slice(0, N_F)


def rss_gb() -> float:
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


def fit_predict_model(
    key: str,
    kind: str,
    family: str,
    tier: str,
    train: dict[str, np.ndarray],
    eval_X: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fit one model on train (flattened steps) and predict on each eval split. Returns predictions only."""
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )

    sl = tier_slice(tier)
    Xtr = np.ascontiguousarray(train["X"][:, :, sl].reshape(-1, train["X"][:, :, sl].shape[-1]))
    t0 = time.time()
    out: dict[str, Any] = {"key": key, "kind": kind, "family": family, "tier": tier, "pred": {}}
    cw = "balanced" if args.class_weight == "balanced" else None

    if kind == "reg":
        Ytr = train["Y"].reshape(-1, 3)
        if family == "hgb":
            models = []
            for j, name in enumerate(TARGET_NAMES):
                m = HistGradientBoostingRegressor(
                    max_iter=200,
                    max_depth=8,
                    learning_rate=0.08,
                    early_stopping=False,
                    random_state=SEED_MODEL,
                )
                m.fit(Xtr, Ytr[:, j])
                models.append(m)
                log(f"    {key}: fitted target {name} ({time.time() - t0:.0f}s, rss={rss_gb():.2f} GB)")

            def predict(X: np.ndarray) -> np.ndarray:
                return np.stack([m.predict(X) for m in models], axis=1)

        else:
            mu, sd = Ytr.mean(axis=0), Ytr.std(axis=0) + 1e-9
            rf = RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                max_samples=0.25,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=SEED_MODEL,
            )
            rf.fit(Xtr, (Ytr - mu) / sd)  # standardised so the multi-output MSE is not dominated by loadings

            def predict(X: np.ndarray) -> np.ndarray:
                return rf.predict(X) * sd + mu

        for split, X in eval_X.items():
            Xs = np.ascontiguousarray(X[:, :, sl].reshape(-1, X[:, :, sl].shape[-1]))
            out["pred"][split] = {"reg": predict(Xs).reshape(X.shape[0], N_STEPS, 3).astype(np.float32)}
    else:
        ytr = train["y_class"].reshape(-1).astype(np.int64)
        uniq = np.unique(ytr)
        if uniq.size < 2:
            log(f"    {key}: only one class in train ({uniq}); using constant predictor")
            clf = None
        elif family == "hgb":
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=8,
                learning_rate=0.08,
                early_stopping=False,
                class_weight=cw,
                random_state=SEED_MODEL,
            )
            clf.fit(Xtr, ytr)
        else:
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                max_samples=0.25,
                min_samples_leaf=5,
                n_jobs=-1,
                class_weight="balanced_subsample" if cw else None,
                random_state=SEED_MODEL,
            )
            clf.fit(Xtr, ytr)
        for split, X in eval_X.items():
            Xs = np.ascontiguousarray(X[:, :, sl].reshape(-1, X[:, :, sl].shape[-1]))
            proba = np.zeros((Xs.shape[0], 3), dtype=np.float32)
            if clf is None:
                proba[:, int(uniq[0])] = 1.0
            else:
                proba[:, clf.classes_.astype(int)] = clf.predict_proba(Xs)
            out["pred"][split] = {
                "cls": proba.argmax(axis=1).astype(np.int8).reshape(X.shape[0], N_STEPS),
                "proba": proba.reshape(X.shape[0], N_STEPS, 3),
            }
    out["fit_seconds"] = time.time() - t0
    log(f"    {key}: done in {out['fit_seconds']:.0f}s (rss={rss_gb():.2f} GB)")
    del Xtr
    gc.collect()
    return out


# ----------------------------------------------------------------------------------------------------------------
# Gates (same arithmetic as advisory_service UQGate / PhysicsGate / PolicyEngine, OOD excluded)
# ----------------------------------------------------------------------------------------------------------------
def gate_verdicts(pred_reg: np.ndarray, voltage_q: float, loading_q: float) -> np.ndarray:
    """0=OK, 1=CAUTIOUS, 2=REJECT per sequence.

    Physics fail (-> REJECT): min predicted v_min < 0.94 or max predicted loading > 100 %.  (v_max / stress-score checks
    cannot be replayed: neither model predicts v_max.)  UQ warn/fail (-> CAUTIOUS): min(v_min) - voltage_q < 0.955,
    max(loading) + loading_q > 88, or uncertainty_width (= voltage_q scalar) >= 0.05.  Otherwise OK.
    """
    vmin = pred_reg[:, :, 0].min(axis=1)
    load = np.maximum(pred_reg[:, :, 1], pred_reg[:, :, 2]).max(axis=1)
    physics_fail = (vmin < 0.94) | (load > 100.0)
    uq_flag = ((vmin - voltage_q) < 0.955) | ((load + loading_q) > 88.0) | (voltage_q >= 0.05)
    return np.where(physics_fail, 2, np.where(uq_flag, 1, 0)).astype(np.int8)


def calibration_quantiles(pred_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    """95th percentile of |v_min error| and of pooled |line|,|trafo| loading error on the calibration split."""
    err = np.abs(pred_cal - y_cal)
    vq = float(np.quantile(err[:, :, 0].ravel(), 0.95))
    lq = float(np.quantile(np.concatenate([err[:, :, 1].ravel(), err[:, :, 2].ravel()]), 0.95))
    return vq, lq


# ----------------------------------------------------------------------------------------------------------------
# Stage 3 - sufficient statistics, metrics, bootstrap, paired tests
# ----------------------------------------------------------------------------------------------------------------
def build_model_stats(true_cls: np.ndarray, y_true: np.ndarray, entry: dict[str, Any], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Per-sequence additive statistics (counts / abs-error sums) so every metric is a function of column sums."""
    tc = true_cls[idx]
    pc = entry["pred_cls"][idx]
    cols: dict[str, np.ndarray] = {}
    for i in range(3):
        for j in range(3):
            cols[f"sc_{i}{j}"] = ((tc == i) & (pc == j)).sum(axis=1).astype(np.float64)
    if entry.get("pred_reg") is not None:
        ae = np.abs(entry["pred_reg"][idx].astype(np.float64) - y_true[idx].astype(np.float64)).sum(axis=1)
        for j, nm in enumerate(("mae_v", "mae_l", "mae_t")):
            cols[nm] = ae[:, j]
    tcs, pcs = tc.max(axis=1), pc.max(axis=1)
    for i in range(3):
        for j in range(3):
            cols[f"ec_{i}{j}"] = ((tcs == i) & (pcs == j)).astype(np.float64)
    cols["n_seq"] = np.ones(len(idx), dtype=np.float64)
    for cfg, verdict in entry.get("gates", {}).items():
        v = verdict[idx]
        for vv in range(3):
            for i in range(3):
                cols[f"gv_{cfg}_{vv}{i}"] = ((v == vv) & (tcs == i)).astype(np.float64)
    return cols


def _div(num: np.ndarray, den: np.ndarray, nan_if_zero: bool = True) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    if nan_if_zero:
        return np.where(den > 0, out, np.nan)
    return np.where(den > 0, out, 0.0)


def _cls_metrics(C: np.ndarray) -> dict[str, np.ndarray]:
    """C: (..., 3, 3) confusion counts, [true, pred]."""
    tot = C.sum(axis=(-1, -2))
    row = C.sum(axis=-1)
    col = C.sum(axis=-2)
    tp = np.stack([C[..., i, i] for i in range(3)], axis=-1)
    prec = _div(tp, col, nan_if_zero=False)
    rec = _div(tp, row, nan_if_zero=False)
    f1 = _div(2 * prec * rec, prec + rec, nan_if_zero=False)
    present = (row + col) > 0
    macro = (f1 * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)
    nonsafe = row[..., 1] + row[..., 2]
    return {
        "accuracy": _div(tp.sum(axis=-1), tot),
        "macro_f1": macro,
        "violation_recall": _div(tp[..., 2], row[..., 2]),
        "near_recall": _div(tp[..., 1], row[..., 1]),
        "fsr_nonsafe": _div(C[..., 1, 0] + C[..., 2, 0], nonsafe),
        "fsr_violation": _div(C[..., 2, 0], row[..., 2]),
        "ok_coverage": _div(col[..., 0], tot),
    }


def metrics_from_sums(S: np.ndarray, ci: dict[str, int]) -> dict[str, np.ndarray]:
    """S: (B, K) summed statistics; ci: column index of each statistic for ONE model."""
    out: dict[str, np.ndarray] = {}
    for level, prefix in (("step", "sc"), ("sched", "ec")):
        C = np.stack(
            [np.stack([S[:, ci[f"{prefix}_{i}{j}"]] for j in range(3)], axis=-1) for i in range(3)], axis=-2
        )
        for k, v in _cls_metrics(C).items():
            out[f"{level}_{k}"] = v
    if "mae_v" in ci:
        n_steps = S[:, ci["n_seq"]] * N_STEPS
        out["mae_v_min_pu"] = _div(S[:, ci["mae_v"]], n_steps)
        out["mae_max_line_loading"] = _div(S[:, ci["mae_l"]], n_steps)
        out["mae_max_trafo_loading"] = _div(S[:, ci["mae_t"]], n_steps)
    cfgs = sorted({k.split("_")[1] for k in ci if k.startswith("gv_")})
    for cfg in cfgs:
        G = np.stack(
            [np.stack([S[:, ci[f"gv_{cfg}_{v}{i}"]] for i in range(3)], axis=-1) for v in range(3)], axis=-2
        )  # (B, verdict, true)
        n_true = G.sum(axis=-2)
        n = n_true.sum(axis=-1)
        ok = G[..., 0, :]
        out[f"gate_{cfg}_ok_coverage"] = _div(ok.sum(axis=-1), n)
        out[f"gate_{cfg}_cautious_rate"] = _div(G[..., 1, :].sum(axis=-1), n)
        out[f"gate_{cfg}_reject_rate"] = _div(G[..., 2, :].sum(axis=-1), n)
        out[f"gate_{cfg}_fsr_nonsafe"] = _div(ok[..., 1] + ok[..., 2], n_true[..., 1] + n_true[..., 2])
        out[f"gate_{cfg}_fsr_violation"] = _div(ok[..., 2], n_true[..., 2])
        out[f"gate_{cfg}_violation_reject_rate"] = _div(G[..., 2, 2], n_true[..., 2])
    return out


def run_bootstrap(
    S: np.ndarray,
    model_cols: dict[str, dict[str, int]],
    clusters: np.ndarray | None,
    n_boot: int,
    rng: np.random.Generator,
    ref: str | None,
) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, dict[str, tuple[float, float, float]]]]:
    """Cluster bootstrap on additive stats. Returns (estimate+CI per model/metric, paired delta vs ref)."""
    if clusters is not None:
        _, inv = np.unique(clusters, return_inverse=True)
        Sc = np.zeros((inv.max() + 1, S.shape[1]))
        np.add.at(Sc, inv, S)
    else:
        Sc = S
    n_c = Sc.shape[0]
    point = {m: metrics_from_sums(S.sum(axis=0, keepdims=True), ci) for m, ci in model_cols.items()}
    store: dict[str, dict[str, list[np.ndarray]]] = {m: {} for m in model_cols}
    p = np.full(n_c, 1.0 / n_c)
    done = 0
    chunk = max(1, min(500, n_boot))
    while done < n_boot:
        b = min(chunk, n_boot - done)
        W = rng.multinomial(n_c, p, size=b).astype(np.float64)
        Sb = W @ Sc
        for m, ci in model_cols.items():
            for k, v in metrics_from_sums(Sb, ci).items():
                store[m].setdefault(k, []).append(v)
        done += b
    boot = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in store.items()}

    est: dict[str, dict[str, tuple[float, float, float]]] = {}
    delta: dict[str, dict[str, tuple[float, float, float]]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for m in model_cols:
            est[m] = {}
            for k, v in boot[m].items():
                lo, hi = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan)
                est[m][k] = (float(point[m][k][0]), float(lo), float(hi))
        if ref is not None and ref in model_cols:
            for m in model_cols:
                if m == ref:
                    continue
                delta[m] = {}
                for k in boot[m]:
                    if k not in boot[ref]:
                        continue
                    d = boot[m][k] - boot[ref][k]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5]) if np.isfinite(d).any() else (np.nan, np.nan)
                    delta[m][k] = (float(point[m][k][0] - point[ref][k][0]), float(lo), float(hi))
    return est, delta


def mcnemar_exact(b: int, c: int) -> float:
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue)


def sign_flip_p(d: np.ndarray, n_flips: int, rng: np.random.Generator) -> float:
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0 or not np.any(d):
        return 1.0
    obs = abs(d.mean())
    count, done = 0, 0
    while done < n_flips:
        b = min(1000, n_flips - done)
        signs = rng.integers(0, 2, size=(b, d.size)).astype(np.float64) * 2.0 - 1.0
        stat = np.abs(signs @ d) / d.size
        count += int((stat >= obs - 1e-12).sum())
        done += b
    return float((count + 1) / (n_flips + 1))


def paired_tests(
    true_cls: np.ndarray,
    y_idx: np.ndarray,
    cand: dict[str, Any],
    edge: dict[str, Any],
    n_flips: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    tc = true_cls[y_idx].max(axis=1)
    pc_c, pc_e = cand["pred_cls"][y_idx], edge["pred_cls"][y_idx]
    sc_c, sc_e = pc_c.max(axis=1), pc_e.max(axis=1)
    rows = []

    def add(name: str, mask: np.ndarray, ind_c: np.ndarray, ind_e: np.ndarray, better: str) -> None:
        ic, ie = ind_c[mask].astype(np.int64), ind_e[mask].astype(np.int64)
        b = int(((ic == 1) & (ie == 0)).sum())  # candidate has the indicator, edge does not
        c = int(((ic == 0) & (ie == 1)).sum())
        rows.append(
            {
                "test": name,
                "n": int(mask.sum()),
                "candidate_rate": float(ic.mean()) if ic.size else float("nan"),
                "edge_rate": float(ie.mean()) if ie.size else float("nan"),
                "only_candidate": b,
                "only_edge": c,
                "better_direction": better,
                "mcnemar_exact_p": mcnemar_exact(b, c),
                "sign_flip_p": sign_flip_p(ic - ie, n_flips, rng),
            }
        )

    allm = np.ones(len(tc), dtype=bool)
    add("schedule_correct", allm, sc_c == tc, sc_e == tc, "higher")
    add("schedule_false_safe (true non-SAFE predicted SAFE)", tc > 0, sc_c == 0, sc_e == 0, "lower")
    add("schedule_violation_detected (true VIOLATION predicted VIOLATION)", tc == 2, sc_c == 2, sc_e == 2, "higher")
    # step accuracy per sequence (cluster = sequence), sign-flip only
    t_step = true_cls[y_idx]
    d = (pc_c == t_step).mean(axis=1) - (pc_e == t_step).mean(axis=1)
    rows.append(
        {
            "test": "step_accuracy_per_sequence (mean diff)",
            "n": int(len(d)),
            "candidate_rate": float((pc_c == t_step).mean()),
            "edge_rate": float((pc_e == t_step).mean()),
            "only_candidate": np.nan,
            "only_edge": np.nan,
            "better_direction": "higher",
            "mcnemar_exact_p": np.nan,
            "sign_flip_p": sign_flip_p(d, n_flips, rng),
        }
    )
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Edge predictions
# ----------------------------------------------------------------------------------------------------------------
def load_edge_predictions(test_ids: list[str], y_test: np.ndarray, true_cls: np.ndarray) -> dict[str, Any] | None:
    need = ["sequence_id", "time_index"] + [f"graph_{c}_pred" for c in ("v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent")]
    true_cols = [f"graph_{c}_true" for c in ("v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent")]
    df, source = None, None
    if EDGE_FULL_PARQUET.exists():
        try:
            cand = pd.read_parquet(EDGE_FULL_PARQUET)
            if all(c in cand.columns for c in need):
                df, source = cand, str(_disp(EDGE_FULL_PARQUET))
            else:
                log(f"  {EDGE_FULL_PARQUET.name} lacks columns {set(need) - set(cand.columns)}; falling back to CSV")
        except Exception as exc:  # pragma: no cover
            log(f"  could not read {EDGE_FULL_PARQUET.name}: {exc}; falling back to CSV")
    if df is None and EDGE_CSV.exists():
        df = pd.read_csv(EDGE_CSV, usecols=lambda c: c in need + true_cols + ["model_name", "predicted_primary_class", "primary_class"])
        source = str(_disp(EDGE_CSV))
    if df is None:
        return None
    if "model_name" in df.columns:
        df = df[df["model_name"] == EDGE_MODEL]
    id2row = {s: i for i, s in enumerate(test_ids)}
    rows = df["sequence_id"].map(id2row)
    df = df[rows.notna()].copy()
    rows = rows[rows.notna()].astype(int).to_numpy()
    t = df["time_index"].astype(int).to_numpy()
    pred = np.full((len(test_ids), N_STEPS, 3), np.nan, dtype=np.float64)
    for j, c in enumerate(need[2:]):
        pred[rows, t, j] = df[c].to_numpy(dtype=np.float64)
    covered = ~np.isnan(pred).any(axis=(1, 2))
    info: dict[str, Any] = {"source": source, "pred": pred, "covered": covered, "n_covered": int(covered.sum())}
    if covered.any():
        if all(c in df.columns for c in true_cols):
            tru = np.full_like(pred, np.nan)
            for j, c in enumerate(true_cols):
                tru[rows, t, j] = df[c].to_numpy(dtype=np.float64)
            info["max_abs_target_diff"] = float(np.nanmax(np.abs(tru[covered] - y_test[covered].astype(np.float64))))
        pc = step_class_codes(pred[covered][..., 0], pred[covered][..., 1], pred[covered][..., 2])
        info["step_class_agreement_with_file"] = None
        if "predicted_primary_class" in df.columns:
            lab = np.full((len(test_ids), N_STEPS), -1, dtype=np.int8)
            lab[rows, t] = df["predicted_primary_class"].map({c: i for i, c in enumerate(CLASS_NAMES)}).fillna(-1).to_numpy(np.int8)
            info["step_class_agreement_with_file"] = float((lab[covered] == pc).mean())
        if "primary_class" in df.columns:
            lab = np.full((len(test_ids), N_STEPS), -1, dtype=np.int8)
            lab[rows, t] = df["primary_class"].map({c: i for i, c in enumerate(CLASS_NAMES)}).fillna(-1).to_numpy(np.int8)
            info["true_class_agreement_with_file"] = float((lab[covered] == true_cls[covered]).mean())
    return info


# ----------------------------------------------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------------------------------------------
def fmt_ci(t: tuple[float, float, float] | None, nd: int = 3) -> str:
    if t is None or not np.isfinite(t[0]):
        return "n/a"
    lo, hi = t[1], t[2]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{t[0]:.{nd}f}"
    return f"{t[0]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


CORE_METRICS = [
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("violation_recall", "VIOL recall"),
    ("near_recall", "NEAR recall"),
    ("fsr_nonsafe", "FSR_non-safe"),
    ("fsr_violation", "FSR_violation"),
    ("ok_coverage", "OK coverage"),
]
MAE_METRICS = [("mae_v_min_pu", "MAE v_min (pu)"), ("mae_max_line_loading", "MAE line load (%)"), ("mae_max_trafo_loading", "MAE trafo load (%)")]


def level_table(est: dict[str, dict], models: list[str], level: str, with_mae: bool) -> str:
    heads = ["Model"] + [h for _, h in CORE_METRICS] + ([h for _, h in MAE_METRICS] if with_mae else [])
    rows = []
    for m in models:
        r = [MODEL_LABELS.get(m, m)]
        r += [fmt_ci(est[m].get(f"{level}_{k}")) for k, _ in CORE_METRICS]
        if with_mae:
            r += [fmt_ci(est[m].get(k), 4 if "v_min" in k else 3) for k, _ in MAE_METRICS]
        rows.append(r)
    return md_table(heads, rows)


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="20 train + 5 cal + 5 test sequences, --n-boot 200, writes to revision_outputs/smoke_static/")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "skip feature extraction and HistGB/RF training; load "
            "revision_outputs/static_baseline_test_predictions.parquet, "
            "static_baseline_run_meta.json, test_predictions_full.parquet and "
            "honest_calibration.json (when present) and run Stage 3 only"
        ),
    )
    ap.add_argument("--skip-extract", action="store_true", help="never touch .pt files; reuse revision_outputs/static_features_cache/")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="skip valid cached chunks (default on; --no-resume re-extracts)")
    ap.add_argument("--include-rf", action="store_true", help="also train RandomForest regressor + classifier (n_estimators=100, max_depth=16, max_samples=0.25)")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced", help="class weighting for the direct classifiers (default: balanced)")
    ap.add_argument("--skip-ablation", action="store_true", help="skip the Tier-A-only (injection+time) ablation models")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--cluster", choices=["sequence", "area"], default="sequence", help="bootstrap cluster unit (default: sequence)")
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4, help="threads used to read .pt files during extraction")
    ap.add_argument("--out-dir", type=Path, default=None, help="override revision_outputs directory")
    args = ap.parse_args()
    if args.smoke:
        args.n_boot = 200
    if args.eval_only and args.smoke:
        ap.error("--eval-only cannot be combined with --smoke")
    return args


def main() -> None:
    args = parse_args()
    t_start = time.time()
    out_dir = args.out_dir or (REV_OUT / "smoke_static" if args.smoke else REV_OUT)
    cache_dir = out_dir / "static_features_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = 5 if args.smoke and args.chunk_size == 1000 else args.chunk_size
    log(f"mode={'SMOKE' if args.smoke else 'FULL'}{' (--eval-only: Stage 3 only)' if args.eval_only else ''} out_dir={out_dir}")
    log(f"features: {N_F} total ({N_A} Tier A + {N_F - N_A} Tier B extra); schema={SCHEMA_HASH}")
    assert_no_leakage(FEATURE_NAMES)
    log(f"leakage check: 0 of {len(FORBIDDEN)} forbidden names/tokens present in {N_F} feature names")
    verify_vectorised_policy()

    # ---- manifest & split selection -------------------------------------------------------------------------
    log("reading manifest ...")
    man = pd.read_csv(
        MANIFEST_CSV,
        usecols=["sequence_id", "secondary_area_id", "split", "worst_primary_class", "sequence_valid_for_training", "step_count"],
    )
    assert man["sequence_id"].is_unique
    area_split = man.groupby("secondary_area_id")["split"].nunique()
    assert int(area_split.max()) == 1, "area leaks across splits"
    counts = man["split"].value_counts().to_dict()
    for s, n in EXPECTED_COUNTS.items():
        if counts.get(s) != n:
            raise AssertionError(f"manifest split {s}: expected {n}, got {counts.get(s)}")
    test_all = man[man["split"] == "test"].reset_index(drop=True)
    subsample = test_all.sample(n=SUBSAMPLE_N, random_state=SEED_SUBSAMPLE)
    sub_ids_all = set(subsample["sequence_id"])
    assert (man.loc[man["split"].isin(SPLITS), "step_count"] == N_STEPS).all()

    sel: dict[str, pd.DataFrame] = {}
    if args.smoke:
        sel["train"] = man[man["split"] == "train"].sample(n=20, random_state=SEED_MODEL).reset_index(drop=True)
        sel["calibration"] = man[man["split"] == "calibration"].sample(n=5, random_state=SEED_MODEL).reset_index(drop=True)
        sel["test"] = subsample.head(5).reset_index(drop=True)  # inside the EdgeTemporalPFNet 1,024 subsample
    else:
        for s in SPLITS:
            sel[s] = man[man["split"] == s].reset_index(drop=True)
    ids = {s: sel[s]["sequence_id"].tolist() for s in SPLITS}
    log("sequences: " + ", ".join(f"{s}={len(ids[s])}" for s in SPLITS))

    if not args.eval_only:
        # ---- Stage 1 ----------------------------------------------------------------------------------------------
        log("Stage 1: streaming feature extraction (resumable)")
        if not args.skip_extract and not SEQ_DIR.exists():
            raise FileNotFoundError(SEQ_DIR)
        for s in SPLITS:
            extract_split(s, ids[s], cache_dir, chunk_size, args.resume, args.workers, allow_extract=not args.skip_extract)
        meta = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "schema_hash": SCHEMA_HASH,
            "feature_names": FEATURE_NAMES,
            "tier_a_count": N_A,
            "class_policy_version": CLASS_POLICY_VERSION,
            "chunk_size": chunk_size,
            "n_sequences": {s: len(ids[s]) for s in SPLITS},
            "source_sequences_dir": str(_disp(SEQ_DIR)),
            "forbidden_features_checked": len(FORBIDDEN),
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (cache_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        envelope = write_envelope(out_dir / "train_ev_peak_envelope.json", man, ids["train"], cache_dir, chunk_size, args.smoke)

        # ---- Stage 2 ----------------------------------------------------------------------------------------------
        log("Stage 2: loading arrays and training static models")
        data = {s: load_split(s, ids[s], cache_dir, chunk_size) for s in SPLITS}
        for s in SPLITS:
            agree = float((data[s]["y_class"] == data[s]["y_class_file"]).mean())
            log(f"  {s}: X={data[s]['X'].shape} float32; policy-vs-stored y_class agreement={agree:.4f}")
        # time-static columns must be constant across the 48 steps (sanity: Tier-B static block is truly static)
        static_slice = slice(N_A, N_A + len(STATIC_B_NAMES))
        xs = data["train"]["X"][:, :, static_slice]
        assert np.allclose(xs.max(axis=1), xs.min(axis=1)), "static topology block varies with time"
        del xs
        # data audit: how much spatial EV information does the cached node tensor x really carry?
        Xa = data["train"]["X"]
        inj_ev = Xa[:, :, FEATURE_NAMES.index("inj_ev_p_kw")]
        ev_max = Xa[:, :, FEATURE_NAMES.index("ev_p_kw_max")]
        ev_act = Xa[:, :, FEATURE_NAMES.index("ev_p_kw_active_nodes")]
        has_ev = inj_ev > 1.0
        n_ev = int(has_ev.sum())
        ev_audit = {
            "rows_with_injection_ev_gt_1kw": n_ev,
            "frac_x_ev_missing (node max < 50% of injection EV)": float((ev_max[has_ev] < 0.5 * inj_ev[has_ev]).mean()) if n_ev else float("nan"),
            "frac_ev_on_<=1_node": float((ev_act[has_ev] <= 1).mean()) if n_ev else float("nan"),
            "median_active_ev_nodes": float(np.median(ev_act[has_ev])) if n_ev else float("nan"),
        }
        log(f"  EV-in-x audit (train): {ev_audit}")
        del Xa, inj_ev, ev_max, ev_act, has_ev
        true_cls_test = data["test"]["y_class"]
        y_test = data["test"]["Y"]
        log(
            "  step-class mix  train: "
            + ", ".join(f"{c}={float((data['train']['y_class'] == i).mean()):.3f}" for i, c in enumerate(CLASS_NAMES))
        )

        specs: list[tuple[str, str, str, str]] = [("hgb_reg_ab", "reg", "hgb", "ab"), ("hgb_clf_ab", "clf", "hgb", "ab")]
        if not args.skip_ablation:
            specs += [("hgb_reg_a", "reg", "hgb", "a"), ("hgb_clf_a", "clf", "hgb", "a")]
        if args.include_rf:
            specs += [("rf_reg_ab", "reg", "rf", "ab"), ("rf_clf_ab", "clf", "rf", "ab")]
        log(f"  classifier class_weight={args.class_weight!r} (HGB: class_weight={'balanced' if args.class_weight == 'balanced' else None})")
        eval_X = {"calibration": data["calibration"]["X"], "test": data["test"]["X"]}
        preds: dict[str, dict[str, Any]] = {}
        fit_times: dict[str, float] = {}
        for key, kind, family, tier in specs:
            log(f"  training {key} ...")
            res = fit_predict_model(key, kind, family, tier, data["train"], eval_X, args)
            preds[key] = res
            fit_times[key] = res["fit_seconds"]
        train_summary = {
            "n_train_sequences": len(ids["train"]),
            "n_train_step_rows": len(ids["train"]) * N_STEPS,
        }
        del data["train"]
        gc.collect()
    else:
        # Stage 1/2 are skipped completely: no .pt / feature-cache reads, no HistGB / RF training.  Everything the
        # static side of Stage 3 needs is reconstructed from the artefacts a previous full run saved.
        log("Stage 1/2 skipped (--eval-only): reconstructing static predictions from saved artefacts")
        saved_pred_path = out_dir / "static_baseline_test_predictions.parquet"
        saved_meta_path = out_dir / "static_baseline_run_meta.json"
        saved_env_path = out_dir / "train_ev_peak_envelope.json"
        for pth in (saved_pred_path, saved_meta_path, saved_env_path):
            if not pth.exists():
                raise FileNotFoundError(f"--eval-only needs {pth}; run the full pipeline once first")
        saved_meta = json.loads(saved_meta_path.read_text(encoding="utf-8"))
        envelope = json.loads(saved_env_path.read_text(encoding="utf-8"))
        ev_audit = saved_meta["ev_in_x_audit_train"]
        fit_times = {k: float(v) for k, v in saved_meta["fit_seconds"].items()}
        train_args = saved_meta["args"]  # training-time options (class_weight / include_rf) for the report text
        saved_quantiles = {k: v for k, v in saved_meta["quantiles_calibration"].items() if k != EDGE_MODEL}
        quantiles = {k: dict(v) for k, v in saved_quantiles.items()}
        specs = []
        for key in fit_times:
            _fam, _kind, _tier = key.split("_")
            specs.append((key, _kind if _kind in ("reg", "clf") else "reg", _fam, _tier))
        train_summary = {
            "n_train_sequences": len(ids["train"]),
            "n_train_step_rows": len(ids["train"]) * N_STEPS,
        }
        sp = pd.read_parquet(saved_pred_path)
        n_t_saved = sp["sequence_id"].nunique()
        if len(sp) != n_t_saved * N_STEPS:
            raise AssertionError(f"{saved_pred_path.name}: {len(sp)} rows is not {n_t_saved} sequences x {N_STEPS} steps")
        sid_mat = sp["sequence_id"].to_numpy().reshape(n_t_saved, N_STEPS)
        t_mat = sp["time_index"].to_numpy().reshape(n_t_saved, N_STEPS)
        assert (sid_mat == sid_mat[:, :1]).all() and (t_mat == np.arange(N_STEPS)).all(), "saved predictions are not sequence-major / time-ordered"
        ids["test"] = sid_mat[:, 0].astype(str).tolist()
        if set(ids["test"]) != set(sel["test"]["sequence_id"]):
            raise AssertionError("saved static predictions do not cover exactly the manifest test sequences")
        sel["test"] = sel["test"].set_index("sequence_id").loc[ids["test"]].reset_index()
        sub_ids_all = set(sp.loc[sp["in_sub1024"], "sequence_id"].astype(str))
        y_test = np.stack([sp[f"{nm}_true"].to_numpy(np.float32).reshape(n_t_saved, N_STEPS) for nm in TARGET_NAMES], axis=-1)
        cls_code = {c: i for i, c in enumerate(CLASS_NAMES)}
        true_cls_test = sp["true_class"].map(cls_code).to_numpy(np.int8).reshape(n_t_saved, N_STEPS)
        recomputed = step_class_codes(y_test[..., 0], y_test[..., 1], y_test[..., 2])
        if not (recomputed == true_cls_test).all():
            raise AssertionError("saved true_class disagrees with class policy recomputed from saved targets")
        saved_static: dict[str, dict[str, Any]] = {}
        for key, kind, family, tier in specs:
            pcls = sp[f"{key}__pred_class"].map(cls_code).to_numpy(np.int8).reshape(n_t_saved, N_STEPS)
            if kind == "reg":
                reg = np.stack([sp[f"{key}__{nm}_pred"].to_numpy(np.float32).reshape(n_t_saved, N_STEPS) for nm in TARGET_NAMES], axis=-1)
                if not (step_class_codes(reg[..., 0], reg[..., 1], reg[..., 2]) == pcls).all():
                    raise AssertionError(f"{key}: saved pred_class disagrees with class policy applied to saved regression outputs")
                saved_static[key] = {"pred_reg": reg, "pred_cls": pcls}
            else:
                saved_static[key] = {"pred_reg": None, "pred_cls": pcls}
        del sp, sid_mat, t_mat
        gc.collect()
        log(
            f"  loaded {len(ids['test'])} test sequences x {N_STEPS} steps, {len(specs)} static models, "
            f"{len(sub_ids_all)} in sub1024; true classes verified against class policy"
        )

    # ---- Stage 3 ----------------------------------------------------------------------------------------------
    log("Stage 3: matched 48-step evaluation")
    id2row = {s: i for i, s in enumerate(ids["test"])}
    sub_idx = np.array(sorted(id2row[s] for s in ids["test"] if s in sub_ids_all), dtype=np.int64)
    full_idx = np.arange(len(ids["test"]), dtype=np.int64)
    eval_sets = {"full_test": full_idx, "sub1024": sub_idx}
    if len(sub_idx) == len(full_idx):
        eval_sets = {"sub1024": sub_idx}
    log("  eval sets: " + ", ".join(f"{k}={len(v)}" for k, v in eval_sets.items()))

    # honest calibration quantiles (HistGB / RF regressors) on the calibration split
    # (--eval-only: `quantiles` and the static test predictions were restored from the saved artefacts above)
    if not args.eval_only:
        quantiles: dict[str, dict[str, float]] = {}
    entries: dict[str, dict[str, Any]] = {}
    for key, kind, family, tier in specs:
        if args.eval_only:
            saved = saved_static[key]
            if kind == "reg":
                q = quantiles[key]
                entries[key] = {
                    **saved,
                    "gates": {
                        "cal": gate_verdicts(saved["pred_reg"], q["voltage_q"], q["loading_q"]),
                        "registry": gate_verdicts(saved["pred_reg"], REGISTRY_VOLTAGE_Q, REGISTRY_LOADING_Q),
                    },
                }
                log(f"  {key}: saved honest calibration quantiles voltage_q={q['voltage_q']:.6f} loading_q={q['loading_q']:.4f}")
            else:
                entries[key] = {**saved, "gates": {}}
            continue
        p = preds[key]["pred"]
        if kind == "reg":
            reg_test = p["test"]["reg"]
            vq, lq = calibration_quantiles(p["calibration"]["reg"], data["calibration"]["Y"])
            quantiles[key] = {"voltage_q": vq, "loading_q": lq}
            entries[key] = {
                "pred_reg": reg_test,
                "pred_cls": step_class_codes(reg_test[..., 0], reg_test[..., 1], reg_test[..., 2]),
                "gates": {
                    "cal": gate_verdicts(reg_test, vq, lq),
                    "registry": gate_verdicts(reg_test, REGISTRY_VOLTAGE_Q, REGISTRY_LOADING_Q),
                },
            }
            log(f"  {key}: honest calibration quantiles voltage_q={vq:.6f} loading_q={lq:.4f}")
        else:
            entries[key] = {"pred_reg": None, "pred_cls": p["test"]["cls"], "gates": {}}

    # EdgeTemporalPFNet honest calibration-split quantiles (checkpoint run on the calibration split; no test rows used)
    edge_vq = edge_lq = None
    if HONEST_CAL_JSON.exists():
        honest = json.loads(HONEST_CAL_JSON.read_text(encoding="utf-8"))
        edge_vq, edge_lq = float(honest["voltage_q"]), float(honest["loading_q"])
        quantiles[EDGE_MODEL] = {"voltage_q": edge_vq, "loading_q": edge_lq}
        log(
            f"  EdgeTemporalPFNet honest calibration quantiles from {HONEST_CAL_JSON.name}: voltage_q={edge_vq:.6f} "
            f"loading_q={edge_lq:.4f} (fit_split={honest.get('fit_split')}, n_sequences={honest.get('n_sequences')})"
        )
    else:
        quantiles.pop(EDGE_MODEL, None)
        log(f"  {HONEST_CAL_JSON.name} not found: EdgeTemporalPFNet is gated with the released registry quantiles only")

    edge_info = load_edge_predictions(ids["test"], y_test, true_cls_test)
    edge_covered_idx: dict[str, bool] = {}
    if edge_info is not None and edge_info["n_covered"] > 0:
        pe = edge_info["pred"]
        pe_safe = np.nan_to_num(pe, nan=0.0)
        entries[EDGE_MODEL] = {
            "pred_reg": pe_safe.astype(np.float32),
            "pred_cls": step_class_codes(pe_safe[..., 0], pe_safe[..., 1], pe_safe[..., 2]),
            "gates": {"registry": gate_verdicts(pe_safe, REGISTRY_VOLTAGE_Q, REGISTRY_LOADING_Q)},
        }
        if edge_vq is not None:
            entries[EDGE_MODEL]["gates"]["cal"] = gate_verdicts(pe_safe, edge_vq, edge_lq)
        for name, idx in eval_sets.items():
            edge_covered_idx[name] = bool(edge_info["covered"][idx].all())
        log(
            f"  EdgeTemporalPFNet predictions: {edge_info['source']} ({edge_info['n_covered']} test sequences covered); "
            f"covers sets: {edge_covered_idx}; max|target diff|={edge_info.get('max_abs_target_diff')}; "
            f"pred-class agreement={edge_info.get('step_class_agreement_with_file')}; true-class agreement={edge_info.get('true_class_agreement_with_file')}"
        )
        if args.smoke:
            assert edge_info.get("max_abs_target_diff", 0.0) < 1e-3, "edge CSV true targets disagree with cached y_graph"
            assert edge_info.get("true_class_agreement_with_file", 1.0) == 1.0, "true class policy mismatch vs edge CSV"
    else:
        log("  WARNING: no EdgeTemporalPFNet predictions found; comparison will be static-only")

    rng = np.random.default_rng(SEED_MODEL)
    areas_test = sel["test"]["secondary_area_id"].astype(str).to_numpy()
    all_est: dict[str, dict[str, dict]] = {}
    all_delta: dict[str, dict[str, dict]] = {}
    all_tests: dict[str, list[dict[str, Any]]] = {}
    model_order = [EDGE_MODEL] + [k for k, *_ in specs]
    for set_name, idx in eval_sets.items():
        models = [m for m in model_order if m in entries and (m != EDGE_MODEL or edge_covered_idx.get(set_name, False))]
        stats, model_cols, offset = [], {}, 0
        for m in models:
            cols = build_model_stats(true_cls_test, y_test, entries[m], idx)
            names = list(cols)
            stats.append(np.stack([cols[n] for n in names], axis=1))
            model_cols[m] = {n: offset + j for j, n in enumerate(names)}
            offset += len(names)
        S = np.concatenate(stats, axis=1)
        clusters = areas_test[idx] if args.cluster == "area" else None
        log(f"  bootstrap [{set_name}] n={len(idx)} models={len(models)} resamples={args.n_boot} cluster={args.cluster}")
        est, delta = run_bootstrap(S, model_cols, clusters, args.n_boot, rng, EDGE_MODEL if EDGE_MODEL in models else None)
        all_est[set_name], all_delta[set_name] = est, delta
        tests: list[dict[str, Any]] = []
        if EDGE_MODEL in models:
            for m in models:
                if m == EDGE_MODEL:
                    continue
                for row in paired_tests(true_cls_test, idx, entries[m], entries[EDGE_MODEL], args.n_boot, rng):
                    tests.append({"eval_set": set_name, "candidate": m, **row})
        all_tests[set_name] = tests

    # ---- verdict x truth tables (point estimates) -------------------------------------------------------------
    def verdict_table(set_name: str, model: str, cfg: str) -> str:
        idx = eval_sets[set_name]
        v = entries[model]["gates"][cfg][idx]
        tcs = true_cls_test[idx].max(axis=1)
        rows = []
        for vv, vn in enumerate(["OK", "CAUTIOUS", "REJECT"]):
            rows.append([vn] + [str(int(((v == vv) & (tcs == i)).sum())) for i in range(3)] + [str(int((v == vv).sum()))])
        return md_table(["Gate verdict \\ true schedule class"] + CLASS_NAMES + ["Total"], rows)

    # ---- outputs: predictions parquet ------------------------------------------------------------------------
    log("writing outputs ...")
    if args.eval_only:
        pred_path = out_dir / "static_baseline_test_predictions.parquet"
        log(f"  --eval-only: leaving {pred_path.name} untouched")
    else:
        n_t = len(ids["test"])
        pred_df = pd.DataFrame(
            {
                "sequence_id": np.repeat(np.asarray(ids["test"]), N_STEPS),
                "secondary_area_id": np.repeat(areas_test, N_STEPS),
                "split": "test",
                "time_index": np.tile(np.arange(N_STEPS, dtype=np.int16), n_t),
                "in_sub1024": np.repeat(np.array([s in sub_ids_all for s in ids["test"]]), N_STEPS),
            }
        )
        for j, nm in enumerate(TARGET_NAMES):
            pred_df[f"{nm}_true"] = y_test[..., j].reshape(-1)
        pred_df["true_class"] = np.array(CLASS_NAMES)[true_cls_test.reshape(-1)]
        for key, kind, family, tier in specs:
            e = entries[key]
            if kind == "reg":
                for j, nm in enumerate(TARGET_NAMES):
                    pred_df[f"{key}__{nm}_pred"] = e["pred_reg"][..., j].reshape(-1)
            else:
                proba = preds[key]["pred"]["test"]["proba"].reshape(-1, 3)
                for i, cn in enumerate(CLASS_NAMES):
                    pred_df[f"{key}__p_{cn.lower()}"] = proba[:, i].astype(np.float32)
            pred_df[f"{key}__pred_class"] = np.array(CLASS_NAMES)[e["pred_cls"].reshape(-1)]
        pred_path = out_dir / "static_baseline_test_predictions.parquet"
        pred_df.to_parquet(pred_path, index=False)
        del pred_df
        gc.collect()

    # ---- comparison CSV -------------------------------------------------------------------------------------
    rows_csv = []
    for set_name, est in all_est.items():
        n_seq = len(eval_sets[set_name])
        for m, md in est.items():
            for metric, (v, lo, hi) in md.items():
                level = metric.split("_")[0] if metric.split("_")[0] in ("step", "sched", "gate") else "step"
                d = all_delta[set_name].get(m, {}).get(metric)
                rows_csv.append(
                    {
                        "eval_set": set_name,
                        "n_sequences": n_seq,
                        "model": m,
                        "model_label": MODEL_LABELS.get(m, m),
                        "level": {"sched": "schedule", "step": "step", "gate": "schedule_gated"}[level],
                        "metric": metric,
                        "estimate": v,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "delta_vs_edge": d[0] if d else np.nan,
                        "delta_ci95_lo": d[1] if d else np.nan,
                        "delta_ci95_hi": d[2] if d else np.nan,
                        "n_boot": args.n_boot,
                        "cluster": args.cluster,
                    }
                )
    pd.DataFrame(rows_csv).to_csv(out_dir / "static_vs_temporal_comparison.csv", index=False)
    tests_rows = [r for v in all_tests.values() for r in v]
    pd.DataFrame(tests_rows).to_csv(out_dir / "static_vs_temporal_paired_tests.csv", index=False)

    # ---- markdown report -------------------------------------------------------------------------------------
    md_path = (out_dir if (args.smoke or args.out_dir is not None) else ROOT) / "STATIC_BASELINE_48STEP_RESULTS.md"
    train_opts = {"class_weight": args.class_weight, "include_rf": args.include_rf}
    if args.eval_only:
        train_opts = {"class_weight": train_args.get("class_weight", "balanced"), "include_rf": bool(train_args.get("include_rf", False))}
    L: list[str] = []
    L.append("# Static per-step baselines on the matched 48-step worst-case protocol\n")
    if args.smoke:
        L.append("> **SMOKE RUN** - 20 train / 5 calibration / 5 test sequences, 200 bootstrap resamples. Numbers below only verify the pipeline; they are NOT results.\n")
    L.append(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `run_static_48step_baseline.py` "
             f"(python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}).\n")
    L.append("## 1. Protocol\n")
    L.append(f"- Sequences: train {len(ids['train'])}, calibration {len(ids['calibration'])}, test {len(ids['test'])}. Manifest: `{_disp(MANIFEST_CSV)}` (area-disjoint splits asserted).")
    L.append(f"- Every sequence contributes 48 step rows. Targets per step: `{TARGET_NAMES}` from `y_graph`; true step class recomputed with `{CLASS_POLICY_VERSION}` (vectorised policy verified equal to the official `classes_from_pf_targets`).")
    L.append(f"- Features ({N_F}): Tier A = {N_A} (injection_summary x6, step index, sin/cos(2*pi*t/48)); Tier B adds {N_F - N_A} leakage-free static-topology / spatial-load summaries from `x` and `edge_attr`. "
             f"Leakage assertion: 0 of {len(FORBIDDEN)} `FORBIDDEN_FEATURES` (from `features.py`) present; cached node/edge column names verified against the allowed schema.")
    L.append("- Models: HistGradientBoostingRegressor x3 targets (`max_iter=200, max_depth=8, learning_rate=0.08, early_stopping=False, random_state=20260604`) with post-hoc class policy; "
             f"HistGradientBoostingClassifier direct 3-class (`max_iter=200, max_depth=8, learning_rate=0.08`, **class_weight={train_opts['class_weight']}**)"
             + ("; RandomForest regressor/classifier (`n_estimators=100, max_depth=16, max_samples=0.25, min_samples_leaf=5`)." if train_opts["include_rf"] else ".")
             + " The validation split is not used (fixed hyper-parameters).")
    L.append("- Aggregation: schedule verdict = worst of the 48 step classes (VIOLATION > NEAR > SAFE). Schedule truth = worst true step class.")
    if args.eval_only:
        L.append("- Regenerated with `--eval-only`: Stage 1/2 skipped (no `.pt` reads, no retraining); static predictions, fit times, EV audit and envelope were loaded from the saved "
                 "`static_baseline_test_predictions.parquet`, `static_baseline_run_meta.json` and `train_ev_peak_envelope.json`, and Stage 3 was recomputed against "
                 f"`{_disp(EDGE_FULL_PARQUET)}` and `{_disp(HONEST_CAL_JSON)}`.")
    L.append(f"- Evaluation sets: `sub1024` = `test.sample(n=1024, random_state=20260528)` (the exact EdgeTemporalPFNet subsample)" + ("; `full_test` = all 6,028 test sequences." if "full_test" in eval_sets else "."))
    if edge_info is not None:
        L.append(f"- EdgeTemporalPFNet predictions read from `{edge_info['source']}` ({edge_info['n_covered']} test sequences)."
                 + ("" if edge_covered_idx.get("full_test", True) else " It does not cover all 6,028 test sequences, so EdgeTemporalPFNet appears only on `sub1024`; run its full-test inference to fill the `full_test` comparison."))
    L.append(f"- CIs: {args.n_boot}-resample **{args.cluster}-cluster** bootstrap (percentile 95%); deltas are paired (same resamples). Paired tests: exact McNemar on discordant sequences and a {args.n_boot}-flip sign-flip permutation test.")
    L.append("- Metric definitions: FSR_non-safe = P(predicted SAFE | true non-SAFE); FSR_violation = P(predicted SAFE | true VIOLATION); OK coverage (raw) = P(predicted SAFE); "
             "violation/NEAR recall = P(predicted class = true class | true class). Macro-F1 is over the 3 classes (SAFE/NEAR/VIOLATION); the legacy `temporal_torch_model_metrics.csv` macro-F1 "
             "(0.498) averages in an always-empty INFEASIBLE class and is therefore not comparable - it is recomputed here from the prediction rows.\n")

    for set_name, est in all_est.items():
        models = list(est)
        L.append(f"## 2. Results on `{set_name}` (n = {len(eval_sets[set_name])} sequences)\n")
        L.append("### Schedule level (one worst-case verdict per sequence)\n")
        L.append(level_table(est, models, "sched", with_mae=False) + "\n")
        L.append("### Step level (every one of the 48 steps; rows = sequences x 48)\n")
        L.append(level_table(est, models, "step", with_mae=True) + "\n")
        if all_delta[set_name]:
            L.append("### Paired delta vs EdgeTemporalPFNet (model - Edge; schedule level)\n")
            heads = ["Model"] + [h for _, h in CORE_METRICS]
            rr = [[MODEL_LABELS.get(m, m)] + [fmt_ci(d.get(f"sched_{k}")) for k, _ in CORE_METRICS] for m, d in all_delta[set_name].items()]
            L.append(md_table(heads, rr) + "\n")
        L.append("### Gating (UQ + Physics gates, OOD excluded)\n")
        g_rows = []
        for m in models:
            for cfg in ("cal", "registry"):
                if f"gate_{cfg}_ok_coverage" not in est[m]:
                    continue
                q = quantiles.get(m) if cfg == "cal" else {"voltage_q": REGISTRY_VOLTAGE_Q, "loading_q": REGISTRY_LOADING_Q}
                qs = "n/a" if q is None else f"{q['voltage_q']:.4f} / {q['loading_q']:.2f}"
                g_rows.append(
                    [MODEL_LABELS.get(m, m), "calibration split (honest)" if cfg == "cal" else "released registry (test-fit)", qs]
                    + [fmt_ci(est[m][f"gate_{cfg}_{k}"]) for k in ("ok_coverage", "cautious_rate", "reject_rate", "fsr_nonsafe", "fsr_violation", "violation_reject_rate")]
                )
        L.append(md_table(["Model", "Quantile source", "voltage_q / loading_q", "Gated OK coverage", "CAUTIOUS", "REJECT", "Gated FSR_non-safe", "Gated FSR_violation", "VIOL->REJECT"], g_rows) + "\n")
        L.append("Gated OK = physics gate passes (min v_min >= 0.94 pu, max loading <= 100 %) **and** UQ gate passes "
                 "(min v_min - voltage_q >= 0.955, max loading + loading_q <= 88, voltage_q < 0.05), as `PolicyEngine` routes it with an accepted model. "
                 "Gated FSR_non-safe = P(gate verdict OK | true non-SAFE schedule).\n")
        if EDGE_MODEL in models and "cal" in entries[EDGE_MODEL]["gates"]:
            L.append(f"Verdict x truth, EdgeTemporalPFNet, honest calibration-split quantiles ({set_name}):\n")
            L.append(verdict_table(set_name, EDGE_MODEL, "cal") + "\n")
        for m in models:
            if m != EDGE_MODEL and "cal" in entries[m]["gates"]:
                L.append(f"Verdict x truth, {MODEL_LABELS.get(m, m)}, honest calibration quantiles ({set_name}):\n")
                L.append(verdict_table(set_name, m, "cal") + "\n")
                break
        if EDGE_MODEL in models:
            L.append(f"Verdict x truth, EdgeTemporalPFNet, released registry quantiles ({set_name}):\n")
            L.append(verdict_table(set_name, EDGE_MODEL, "registry") + "\n")

    if any(all_tests.values()):
        L.append("## 3. Paired tests vs EdgeTemporalPFNet\n")
        for set_name, tests in all_tests.items():
            if not tests:
                continue
            L.append(f"### `{set_name}`\n")
            L.append(md_table(
                ["Candidate", "Test", "n", "Candidate rate", "Edge rate", "only cand.", "only Edge", "McNemar exact p", "Sign-flip p"],
                [[MODEL_LABELS.get(t["candidate"], t["candidate"]), t["test"], str(t["n"]), f"{t['candidate_rate']:.3f}", f"{t['edge_rate']:.3f}",
                  "-" if pd.isna(t["only_candidate"]) else str(int(t["only_candidate"])), "-" if pd.isna(t["only_edge"]) else str(int(t["only_edge"])),
                  "-" if pd.isna(t["mcnemar_exact_p"]) else f"{t['mcnemar_exact_p']:.4g}", f"{t['sign_flip_p']:.4g}"] for t in tests]) + "\n")

    L.append("## 4. Calibration-split quantiles (95th percentile of absolute residual)\n")
    qrows = [
        [("EdgeTemporalPFNet (honest calibration split)" if k == EDGE_MODEL else MODEL_LABELS.get(k, k)), f"{v['voltage_q']:.6f}", f"{v['loading_q']:.4f}"]
        for k, v in quantiles.items()
    ]
    qrows.append(["Released registry (fit on test rows, leaky)", f"{REGISTRY_VOLTAGE_Q:.6f}", f"{REGISTRY_LOADING_Q:.4f}"])
    L.append(md_table(["Regressor", "voltage_q (pu)", "loading_q (%)"], qrows) + "\n")
    if EDGE_MODEL in quantiles:
        L.append(f"Computed on the {len(ids['calibration'])} calibration sequences ({len(ids['calibration']) * N_STEPS} steps; loading pools line and trafo errors). "
                 f"EdgeTemporalPFNet's row is read from `{_disp(HONEST_CAL_JSON)}` (checkpoint inference on the calibration split only, no test rows); "
                 "it is gated with both these honest quantiles and the released (test-fit) registry quantiles, and the static regressors are shown with both for a like-for-like row.\n")
    else:
        L.append(f"Computed on the {len(ids['calibration'])} calibration sequences ({len(ids['calibration']) * N_STEPS} steps; loading pools line and trafo errors). "
                 "No honest EdgeTemporalPFNet calibration quantiles were available, so it is gated with the released (test-fit) registry quantiles only; "
                 "the static regressors are shown with both for a like-for-like row.\n")

    L.append("## 5. Ablation: injection-only (Tier A) vs injection + topology/spatial load (Tier A+B)\n")
    first_set = next(iter(all_est))
    ab_rows = []
    for m in ("hgb_reg_a", "hgb_reg_ab", "hgb_clf_a", "hgb_clf_ab"):
        if m in all_est[first_set]:
            e = all_est[first_set][m]
            ab_rows.append([MODEL_LABELS[m]] + [fmt_ci(e[f"sched_{k}"]) for k in ("accuracy", "macro_f1", "violation_recall", "near_recall", "fsr_nonsafe")])
    if ab_rows:
        L.append(f"Schedule level, `{first_set}`:\n")
        L.append(md_table(["Model", "Accuracy", "Macro-F1", "VIOL recall", "NEAR recall", "FSR_non-safe"], ab_rows) + "\n")
        L.append("Tier A has no information about *where* load sits on the feeder or about conductor limits, so it cannot separate scenarios that share an aggregate injection but differ in voltage drop / thermal headroom; "
                 "compare the Tier A and Tier A+B rows to quantify how much of the old injection-only FSR is due to missing topology rather than model capacity.\n")

    L.append("## 6. Train-only EV peak envelope (for `run_calibration_and_gate_eval.py`)\n")
    L.append(f"`{_disp((out_dir / 'train_ev_peak_envelope.json'))}`: {envelope['n_train_areas']} train areas, SHA-256 `{envelope['secondary_area_ids_sha256']}`; "
             f"max_ev_kw = {envelope['max_ev_kw']:.3f}, p99 = {envelope['p99_ev_kw']:.3f}, p95 = {envelope['p95_ev_kw']:.3f}, median = {envelope['median_ev_kw']:.3f} kW "
             f"(per-sequence 48-step peak of `injection_summary[:, 2]`, {envelope['n_train_sequences_used_for_peak_stats']} train sequences"
             + (" - SMOKE subset, peak statistics are partial" if args.smoke else "") + "). "
             f"Hash method check on all areas vs released `ood_support.json`: {'MATCH' if envelope['all_areas_sha256_check']['matches_released_ood_support_json'] else 'no match'}.\n")

    L.append("## 7. Caveats\n")
    L.append("- The OOD gate is excluded: every test area is held out from train by construction, so an area-membership OOD gate would reject all of them; the envelope JSON is provided for the dedicated gate evaluation.")
    L.append("- `v_max` and stress score are not predicted by either model, so the physics gate replays only the v_min / loading rules.")
    L.append(
        "- **Spatial EV information in the cache is weak.** Audit of train rows with injection EV > 1 kW: "
        + ", ".join(f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in ev_audit.items())
        + ". The cached node tensor `x` mostly books EV load on the transformer node rather than at charger locations, so the per-step EV spatial features "
        "(`ev_p_kw_top1_share`, `ev_p_kw_active_nodes`, `vdrop_proxy_ev`) are largely redundant with the aggregate injection; the *base/total* load spread (`total_p_kw_*`, `vdrop_proxy_total`) is real. "
        "Tier B therefore tests topology + base-load geometry, not EV placement."
    )
    L.append("- Static models see one step at a time (plus a time encoding); they have no access to neighbouring steps. EdgeTemporalPFNet sees the full graph sequence.")
    L.append("- Step-level rows within a sequence are correlated; all CIs and tests resample/flip whole sequences (or areas if `--cluster area`).")
    L.append(f"- Fit time (s): " + ", ".join(f"{k}={v:.0f}" for k, v in fit_times.items()) + f". Train rows: {train_summary['n_train_step_rows']}.")
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")

    run_meta = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "eval_set_sizes": {k: int(len(v)) for k, v in eval_sets.items()},
        "quantiles_calibration": {k: v for k, v in quantiles.items() if k != EDGE_MODEL},
        "edge_honest_calibration_quantiles": quantiles.get(EDGE_MODEL),
        "ev_in_x_audit_train": ev_audit,
        "fit_seconds": fit_times,
        "edge_source": None if edge_info is None else {k: v for k, v in edge_info.items() if k not in ("pred", "covered")},
        "elapsed_seconds": time.time() - t_start,
        "feature_names": FEATURE_NAMES,
    }
    if args.eval_only:
        # keep the training-time provenance of the saved run; record the Stage-3 rerun separately
        run_meta["args"] = saved_meta["args"]
        run_meta["elapsed_seconds"] = saved_meta.get("elapsed_seconds")
        run_meta["eval_only_rerun"] = {
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "elapsed_seconds": time.time() - t_start,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "honest_calibration_json": str(_disp(HONEST_CAL_JSON)) if HONEST_CAL_JSON.exists() else None,
        }
    (out_dir / "static_baseline_run_meta.json").write_text(json.dumps(run_meta, indent=2, default=str), encoding="utf-8")
    log(f"done in {time.time() - t_start:.0f}s")
    log(f"  report : {md_path}")
    log(f"  preds  : {pred_path}")
    log(f"  compare: {out_dir / 'static_vs_temporal_comparison.csv'}")


if __name__ == "__main__":
    main()
