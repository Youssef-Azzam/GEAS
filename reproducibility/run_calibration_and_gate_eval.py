#!/usr/bin/env python
"""Leakage-free calibration and honest Raw / Threshold-only / Gated pipeline evaluation.

Standalone revision script.  It does NOT modify repository source files,
``extra/`` or the paper folder; it only READS them (the temporal model class is loaded
straight from ``temporal_models.py`` by file path so the exact production architecture is
used).  All outputs go under ``revision_outputs/`` (or ``revision_outputs/smoke_gate_eval/``
for ``--smoke``) plus ``GATE_AND_CALIBRATION_RESULTS.md`` in the workspace root.

Stages
------
1. Resumable CPU inference over the 5,767 calibration and 6,028 test sequences
   (streamed one ``<sequence_id>.pt`` at a time, saved every 250 sequences) plus a numerical
   agreement check against ``temporal_torch_model_predictions.csv`` (1,024 subsample).
2. Leakage-free calibration: 95% absolute-residual quantiles fitted ONLY on the calibration
   split, empirical bound coverage on the untouched test split, ECE/Brier of the derived risk
   score (logic copied from ``build_pf_opf_model_evidence_package.py``).
3. Raw vs Threshold-only vs Gated pipeline (UQ + physics [+ EV-peak OOD envelope]) and the
   live provisional runtime, at schedule level (primary) and step level.
4. Vectorised cluster bootstrap (by sequence and by area), paired McNemar / sign-flip tests.

Usage
-----
    python reproducibility/run_calibration_and_gate_eval.py                  # full run (resumable)
    python reproducibility/run_calibration_and_gate_eval.py --skip-inference # Stages 2-4 from saved parquets
    python reproducibility/run_calibration_and_gate_eval.py --smoke          # 5+5 sequences, n-boot 200
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths (inputs are read-only)
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = Path(os.environ.get("GEAS_REPRO_BUNDLE_DIR") or (ROOT / "extra")).expanduser().resolve()
REG_DIR = ROOT / "outputs/advisory/model_registry/edge_temporal_pfnet_20260604_provisional"
CKPT_PATH = REG_DIR / "edge_temporal_pfnet_best.pt"
LEGACY_CAL_PATH = REG_DIR / "calibration.json"
MODEL_PY = ROOT / "implementation_root/surrogate/pf_opf_v2/temporal_models.py"
MANIFEST_CSV = BUNDLE_ROOT / "runs/temporal_pf_opf_full_20260604T030957Z/temporal_sequence_manifest.csv"
REF_PRED_CSV = BUNDLE_ROOT / "runs/temporal_pf_opf_full_20260604T030957Z/temporal_torch_model_predictions.csv"
SEQ_DIR = BUNDLE_ROOT / "runs/temporal_pf_opf_full_20260531T194317Z/cache/sequences"
REV_DIR = Path(os.environ.get("GEAS_REVISION_OUTPUTS_DIR") or (ROOT / "revision_outputs")).expanduser().resolve()
ENVELOPE_PATH = REV_DIR / "train_ev_peak_envelope.json"

def _disp(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

# --------------------------------------------------------------------------------------
# Constants copied from the production code (repo-relative line references)
# --------------------------------------------------------------------------------------
N_STEPS = 48
SUBSAMPLE_N = 1024
SUBSAMPLE_SEED = 20260528
CLASS_POLICY = "class_policy_v1_2026_05_28"
CLASSES = ("SAFE", "NEAR", "VIOLATION")
# class_policy.classes_from_pf_targets -> stress_score.StressConfig defaults (v_max defaults to 1.0 there)
V_VIOLATION, V_NEAR = 0.95, 0.97
THERMAL_VIOLATION, THERMAL_NEAR = 100.0, 90.0
# uq_ood.UQGate
UQ_V_LOWER_WARN, UQ_LOAD_UPPER_WARN = 0.955, 88.0
UQ_WIDTH_WARN, UQ_WIDTH_FAIL = 0.05, 0.075
# physics_gate.PhysicsGate
PHYS_V_LOWER, PHYS_V_UPPER, PHYS_THERMAL = 0.94, 1.06, 100.0
# uq_ood.OODGate
OOD_WARN_MULT, OOD_FAIL_MULT = 1.0, 1.25
RISK_THRESHOLD = 0.12
THRESHOLD_GRID = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50)
NUM_COLS = [
    "graph_v_min_pu_true", "graph_v_min_pu_pred",
    "graph_max_line_loading_percent_true", "graph_max_line_loading_percent_pred",
    "graph_max_trafo_loading_percent_true", "graph_max_trafo_loading_percent_pred",
    "graph_stress_score_true", "graph_stress_score_pred", "ev_kw_step",
]
VERDICTS = ("OK", "CAUTIOUS", "REJECT")
CI_METRICS = ("fsr_non_safe", "fsr_violation", "ok_coverage", "violation_recall", "macro_f1")


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Manifest / split selection
# --------------------------------------------------------------------------------------
def load_manifest() -> pd.DataFrame:
    cols = ["sequence_id", "secondary_area_id", "scenario_id", "scenario_family", "split",
            "worst_primary_class_canonical"]
    return pd.read_csv(MANIFEST_CSV, usecols=cols, dtype=str)


def select_sequences(manifest: pd.DataFrame, smoke: bool) -> dict[str, Any]:
    cal = manifest[manifest["split"] == "calibration"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    sub = test.sample(n=SUBSAMPLE_N, random_state=SUBSAMPLE_SEED).sort_index()
    sub_ids_full = sub["sequence_id"].tolist()
    out: dict[str, Any] = {
        "cal_full_n": len(cal), "cal_full_areas": cal["secondary_area_id"].nunique(),
        "test_full_n": len(test), "test_full_areas": test["secondary_area_id"].nunique(),
        "sub_ids_full": sub_ids_full,
    }
    if smoke:
        cal = cal.head(5).reset_index(drop=True)
        # Smoke test sequences come from the 1,024 subsample so the CSV agreement check is meaningful.
        test = test.loc[sub.index].head(5).reset_index(drop=True)
        out["sub_ids"] = test["sequence_id"].tolist()
    else:
        out["sub_ids"] = sub_ids_full
    out["cal"], out["test"] = cal, test
    return out


# --------------------------------------------------------------------------------------
# Stage 1: inference
# --------------------------------------------------------------------------------------
def load_sequence(path: Path) -> dict[str, Any]:
    """Same checks/behaviour as temporal_training.load_sequence (read-only)."""
    import torch

    if not path.exists():
        raise FileNotFoundError(f"Temporal cache tensor does not exist: {path}")
    size = path.stat().st_size
    if size <= 0 or not zipfile.is_zipfile(path):
        raise OSError(f"Temporal cache tensor is empty/corrupt: {path} (size={size} bytes)")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_model(sample_path: Path):
    """Mirror of train_final_advisory_surrogate._load_checkpoint_model (CPU)."""
    import torch

    spec = importlib.util.spec_from_file_location("geas_temporal_models", MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    sample = load_sequence(sample_path)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = mod.torch_model_factory(
        str(ckpt.get("model_name") or "edge_temporal_pfnet"),
        input_dim=int(sample["injection_summary"].shape[-1]),
        node_dim=int(sample["x"].shape[-1]),
        edge_dim=int(sample["edge_attr"].shape[-1]),
        hidden_dim=int(ckpt.get("hidden_dim") or 64),
    ).to(torch.device("cpu"))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def _flush(path: Path, parts: list[pd.DataFrame]) -> None:
    df = pd.concat(parts, ignore_index=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def infer_split(name: str, rows: pd.DataFrame, out_path: Path, model: Any, *, resume: bool,
                save_every: int) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []
    done: set[str] = set()
    if out_path.exists() and resume:
        existing = pd.read_parquet(out_path)
        wanted = set(rows["sequence_id"])
        existing = existing[existing["sequence_id"].isin(wanted)]
        counts = existing.groupby("sequence_id").size()
        complete = set(counts[counts == N_STEPS].index)
        existing = existing[existing["sequence_id"].isin(complete)]
        done = complete
        parts.append(existing)
        log(f"[{name}] resume: {len(done)} sequences already in {out_path.name}")
    elif out_path.exists():
        log(f"[{name}] --no-resume: discarding existing {out_path.name}")
        out_path.unlink()
    todo = rows[~rows["sequence_id"].isin(done)].reset_index(drop=True)
    total, n_done_before = len(rows), len(done)
    if todo.empty:
        log(f"[{name}] nothing to infer ({total}/{total} present)")
        return
    missing = [s for s in todo["sequence_id"] if not (SEQ_DIR / f"{s}.pt").exists()]
    if missing:
        raise FileNotFoundError(f"[{name}] {len(missing)} sequence tensors missing, e.g. {missing[:3]}")
    buf: list[pd.DataFrame] = []
    t0 = time.time()
    log(f"[{name}] inferring {len(todo)} sequences (CPU, torch.no_grad)")
    try:
        for i, rec in enumerate(todo.itertuples(index=False), start=1):
            s = load_sequence(SEQ_DIR / f"{rec.sequence_id}.pt")
            batch = {
                "x": s["x"].unsqueeze(0),
                "edge_index": s["edge_index"],
                "edge_attr": s["edge_attr"],
                "injection_summary": s["injection_summary"].unsqueeze(0),
            }
            with torch.no_grad():
                graph = model(batch)["graph"].squeeze(0).numpy()
            true = s["y_graph"].numpy()
            ev = s["injection_summary"][:, 2].numpy()
            steps = min(graph.shape[0], true.shape[0])
            df = pd.DataFrame({
                "sequence_id": rec.sequence_id,
                "secondary_area_id": rec.secondary_area_id,
                "time_index": np.arange(steps, dtype=np.int16),
                "graph_v_min_pu_true": true[:steps, 0], "graph_v_min_pu_pred": graph[:steps, 0],
                "graph_max_line_loading_percent_true": true[:steps, 1],
                "graph_max_line_loading_percent_pred": graph[:steps, 1],
                "graph_max_trafo_loading_percent_true": true[:steps, 2],
                "graph_max_trafo_loading_percent_pred": graph[:steps, 2],
                "graph_stress_score_true": true[:steps, 3], "graph_stress_score_pred": graph[:steps, 3],
                "ev_kw_step": ev[:steps],
            })
            buf.append(df)
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                rate = i / max(el, 1e-9)
                eta = (len(todo) - i) / max(rate, 1e-9)
                mem = rss_mb()
                log(f"[{name}] {n_done_before + i}/{total}  {rate:.2f} seq/s  elapsed {el/60:.1f} min  "
                    f"ETA {eta/60:.1f} min" + (f"  RSS {mem:.0f} MB" if mem else ""))
            if i % save_every == 0:
                _flush(out_path, parts + buf)
                parts, buf = parts + buf, []
                log(f"[{name}] checkpoint saved ({n_done_before + i} sequences) -> {out_path.name}")
    finally:
        if buf:
            _flush(out_path, parts + buf)
            log(f"[{name}] final save -> {out_path.name}")


def run_inference(sel: dict[str, Any], out_dir: Path, resume: bool, save_every: int, threads: int | None) -> None:
    import torch

    if threads:
        torch.set_num_threads(threads)
    first = SEQ_DIR / f"{sel['cal'].iloc[0]['sequence_id']}.pt"
    model = load_model(first)
    infer_split("calibration", sel["cal"], out_dir / "cal_predictions_full.parquet", model,
                resume=resume, save_every=save_every)
    infer_split("test", sel["test"], out_dir / "test_predictions_full.parquet", model,
                resume=resume, save_every=save_every)


# --------------------------------------------------------------------------------------
# Data assembly
# --------------------------------------------------------------------------------------
class Split:
    """Sequence-major (n, 48) arrays aligned to the manifest order of ``rows``."""

    def __init__(self, rows: pd.DataFrame, pred_path: Path, label: str):
        if not pred_path.exists():
            raise FileNotFoundError(f"{pred_path} not found - run without --skip-inference first")
        df = pd.read_parquet(pred_path)
        ids = rows["sequence_id"].tolist()
        have = set(df["sequence_id"])
        missing = [s for s in ids if s not in have]
        if missing:
            raise RuntimeError(f"{label}: {len(missing)}/{len(ids)} sequences missing from {pred_path.name}; "
                               "finish inference (re-run without --skip-inference).")
        df = df[df["sequence_id"].isin(set(ids))]
        pos = pd.Series(np.arange(len(ids)), index=ids)
        df = df.assign(_pos=df["sequence_id"].map(pos).astype(int)).sort_values(["_pos", "time_index"])
        if len(df) != len(ids) * N_STEPS:
            raise RuntimeError(f"{label}: expected {len(ids) * N_STEPS} rows, found {len(df)}")
        self.ids = np.asarray(ids)
        self.area = rows["secondary_area_id"].to_numpy()
        self.manifest_worst = rows["worst_primary_class_canonical"].to_numpy()
        self.label = label
        self.a = {c: df[c].to_numpy(dtype=np.float64).reshape(len(ids), N_STEPS) for c in NUM_COLS}
        self.n = len(ids)

    def subset(self, mask: np.ndarray, label: str) -> "Split":
        out = object.__new__(Split)
        out.ids, out.area, out.manifest_worst = self.ids[mask], self.area[mask], self.manifest_worst[mask]
        out.a = {k: v[mask] for k, v in self.a.items()}
        out.n, out.label = int(mask.sum()), label
        return out

    # convenient views
    @property
    def v_t(self): return self.a["graph_v_min_pu_true"]
    @property
    def v_p(self): return self.a["graph_v_min_pu_pred"]
    @property
    def line_t(self): return self.a["graph_max_line_loading_percent_true"]
    @property
    def line_p(self): return self.a["graph_max_line_loading_percent_pred"]
    @property
    def trafo_t(self): return self.a["graph_max_trafo_loading_percent_true"]
    @property
    def trafo_p(self): return self.a["graph_max_trafo_loading_percent_pred"]
    @property
    def load_t(self): return np.maximum(self.line_t, self.trafo_t)
    @property
    def load_p(self): return np.maximum(self.line_p, self.trafo_p)
    @property
    def ev_peak(self): return self.a["ev_kw_step"].max(axis=1)


# --------------------------------------------------------------------------------------
# Class policy / risk score / gates (vectorised re-implementations of the production logic)
# --------------------------------------------------------------------------------------
def step_class(v: np.ndarray, line: np.ndarray, trafo: np.ndarray) -> np.ndarray:
    """class_policy_v1_2026_05_28 via classes_from_pf_targets (0=SAFE, 1=NEAR, 2=VIOLATION)."""
    v = np.asarray(v, float)
    worst = np.maximum(np.nan_to_num(line, nan=0.0), np.nan_to_num(trafo, nan=0.0))
    vc = np.where(~np.isfinite(v) | (v < V_VIOLATION), 2, np.where(v < V_NEAR, 1, 0))
    tc = np.where(worst >= THERMAL_VIOLATION, 2, np.where(worst >= THERMAL_NEAR, 1, 0))
    return np.maximum(vc, tc).astype(np.int8)


def risk_score(v_pred: np.ndarray, line_pred: np.ndarray, trafo_pred: np.ndarray) -> np.ndarray:
    """Derived risk score exactly as build_pf_opf_model_evidence_package.py (lines ~2372-2390)."""
    risk = np.maximum(
        np.maximum(0.0, (0.95 - v_pred) / 0.05),
        np.maximum(0.0, (np.maximum(line_pred, trafo_pred) - 85.0) / 15.0),
    )
    return 1.0 / (1.0 + np.exp(-4.0 * (risk - 0.5)))


def gated_verdict(v, line, trafo, *, vq: float, lq: float, ood_status: np.ndarray | None = None,
                  provisional: bool = False, use_uq: bool = True) -> np.ndarray:
    """policy_engine.PolicyEngine.decide ordering: physics/OOD-fail -> REJECT, provisional -> CAUTIOUS,
    UQ warn/fail or OOD warn -> CAUTIOUS, else OK.  Inputs are per-step arrays (n, 48)."""
    line, trafo = np.maximum(line, 0.0), np.maximum(trafo, 0.0)  # adapter clamps loading at 0
    load = np.maximum(line, trafo)
    physics_fail = (v < PHYS_V_LOWER) | (load > PHYS_THERMAL)  # v_max is null -> upper check is vacuous
    ood = np.zeros((v.shape[0], 1), dtype=np.int8) if ood_status is None else ood_status.reshape(-1, 1)
    ood_fail, ood_warn = ood == 2, ood == 1
    uq_nonpass = np.zeros_like(physics_fail)
    if use_uq:
        uq_nonpass = ((v - vq) < UQ_V_LOWER_WARN) | ((load + lq) > UQ_LOAD_UPPER_WARN) | (vq >= UQ_WIDTH_WARN)
    caution = np.ones_like(physics_fail) if provisional else (uq_nonpass | ood_warn)
    return np.where(physics_fail | ood_fail, 2, np.where(caution, 1, 0)).astype(np.int8)


def gated_verdict_vmax(v, line, trafo, vmax_limit, **kw):
    """Sensitivity wrapper for the upper-voltage note (1.05 vs 1.06).  v_max is null for this checkpoint
    (PredictionSeries.v_max_pu = [None]*48), so the check cannot fire; it is evaluated explicitly on an
    all-NaN v_max series to demonstrate that."""
    base = gated_verdict(v, line, trafo, **kw)
    v_max = np.full_like(v, np.nan)
    upper_fail = np.nan_to_num(v_max, nan=-np.inf) > vmax_limit
    return np.where(upper_fail, 2, base).astype(np.int8)


def ood_envelope_status(ev_peak: np.ndarray, max_ev_kw: float) -> np.ndarray:
    return np.where(ev_peak > max_ev_kw * OOD_FAIL_MULT, 2, np.where(ev_peak > max_ev_kw * OOD_WARN_MULT, 1, 0)).astype(np.int8)


def load_envelope(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = ("max_ev_kw", "max_ev_peak_kw", "train_max_ev_kw", "ev_peak_kw_max", "peak_ev_kw_max", "max_peak_ev_kw")

    def find(obj: Any) -> float | None:
        if isinstance(obj, dict):
            for k in keys:
                if k in obj and isinstance(obj[k], (int, float)):
                    return float(obj[k])
            for val in obj.values():
                r = find(val)
                if r is not None:
                    return r
        return None

    val = find(payload)
    if val is None or val <= 0:
        raise ValueError(f"{path}: could not find a positive train peak-EV maximum under keys {keys}")
    return {"max_ev_kw": val, "path": str(path), "synthetic": False}


# --------------------------------------------------------------------------------------
# Metrics from 3x3 confusion matrices (rows = true class, cols = verdict {OK, CAUTIOUS, REJECT})
# --------------------------------------------------------------------------------------
def metrics_from_conf(C: np.ndarray) -> dict[str, np.ndarray]:
    C = np.asarray(C, dtype=np.float64)
    n = C.sum(axis=(-1, -2))
    row, col = C.sum(-1), C.sum(-2)
    diag = np.stack([C[..., k, k] for k in range(3)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = row + col
        f1 = np.where(denom > 0, 2.0 * diag / np.where(denom > 0, denom, 1.0), 0.0)
        # binary SAFE vs non-SAFE macro-F1 (verdict OK == predicted SAFE)
        tp_s = C[..., 0, 0]
        tp_n = C[..., 1:, 1:].sum(axis=(-1, -2))
        den_s = row[..., 0] + col[..., 0]
        den_n = row[..., 1:].sum(-1) + col[..., 1:].sum(-1)
        f1_s = np.where(den_s > 0, 2 * tp_s / np.where(den_s > 0, den_s, 1.0), 0.0)
        f1_n = np.where(den_n > 0, 2 * tp_n / np.where(den_n > 0, den_n, 1.0), 0.0)
        nonsafe_true = row[..., 1] + row[..., 2]
        return {
            "total": n,
            "ok_count": col[..., 0],
            "ok_coverage": col[..., 0] / n,
            "incorrect_ok": C[..., 1, 0] + C[..., 2, 0],
            "incorrect_ok_near": C[..., 1, 0],
            "incorrect_ok_violation": C[..., 2, 0],
            "fsr_non_safe": (C[..., 1, 0] + C[..., 2, 0]) / nonsafe_true,
            "fsr_violation": C[..., 2, 0] / row[..., 2],
            "violation_recall": C[..., 2, 2] / row[..., 2],
            "macro_f1": f1.mean(-1),
            "macro_f1_binary": 0.5 * (f1_s + f1_n),
            "cautious_rate": col[..., 1] / n,
            "reject_rate": col[..., 2] / n,
        }


def per_seq_counts(true_cls: np.ndarray, verdict: np.ndarray) -> np.ndarray:
    """(n, 9) per-sequence confusion cells; works for (n,) schedule-level or (n,48) step-level inputs."""
    n = true_cls.shape[0]
    t = true_cls.reshape(n, -1).astype(np.int64)
    v = verdict.reshape(n, -1).astype(np.int64)
    idx = (np.arange(n)[:, None] * 9 + t * 3 + v).ravel()
    return np.bincount(idx, minlength=n * 9).reshape(n, 9).astype(np.float64)


# --------------------------------------------------------------------------------------
# Stage 2: calibration, coverage, ECE/Brier
# --------------------------------------------------------------------------------------
def fit_calibration(cal: Split) -> dict[str, Any]:
    q = 0.95
    v_res = np.abs(cal.v_t - cal.v_p).ravel()
    line_res = np.abs(cal.line_t - cal.line_p).ravel()
    trafo_res = np.abs(cal.trafo_t - cal.trafo_p).ravel()
    pooled = np.concatenate([line_res, trafo_res])
    return {
        "method": "calibration_split_absolute_residual_quantile",
        "quantile": q,
        "voltage_q": float(np.quantile(v_res, q)),
        "loading_q": float(np.quantile(pooled, q)),
        "line_loading_q": float(np.quantile(line_res, q)),
        "trafo_loading_q": float(np.quantile(trafo_res, q)),
        "fit_split": "calibration",
        "n_sequences": int(cal.n),
        "n_areas": int(len(np.unique(cal.area))),
        "n_step_rows": int(v_res.size),
        "n_loading_residuals_pooled": int(pooled.size),
    }


def coverage_stats(D: Split, voltage_q: float, loading_q: float, line_q: float, trafo_q: float) -> dict[str, Any]:
    step_v = D.v_t >= D.v_p - voltage_q
    step_l = D.load_t <= D.load_p + loading_q
    step_ls = (D.line_t <= D.line_p + line_q) & (D.trafo_t <= D.trafo_p + trafo_q)
    s_v = D.v_t.min(1) >= D.v_p.min(1) - voltage_q
    s_l = D.load_t.max(1) <= D.load_p.max(1) + loading_q
    s_ls = (D.line_t.max(1) <= D.line_p.max(1) + line_q) & (D.trafo_t.max(1) <= D.trafo_p.max(1) + trafo_q)
    cells = {
        "step_voltage": step_v, "step_loading_pooled": step_l, "step_joint_pooled": step_v & step_l,
        "step_loading_separate": step_ls, "step_joint_separate": step_v & step_ls,
    }
    sched = {
        "schedule_voltage": s_v, "schedule_loading_pooled": s_l, "schedule_joint_pooled": s_v & s_l,
        "schedule_loading_separate": s_ls, "schedule_joint_separate": s_v & s_ls,
    }
    res = {k: float(v.mean()) for k, v in {**cells, **sched}.items()}
    # per-sequence (covered, total) cell counts for cluster bootstrap
    per_seq = {**{k: v.sum(1).astype(float) for k, v in cells.items()},
               **{k: v.astype(float) for k, v in sched.items()}}
    # "all 48 steps covered" per schedule, for context
    res["schedule_all_steps_joint_pooled"] = float((step_v & step_l).all(1).mean())
    return {"fractions": res, "per_seq": per_seq}


def ece_brier(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    bins = pd.cut(p, bins=np.linspace(0, 1, 11), include_lowest=True)
    temp = pd.DataFrame({"p": p, "y": y, "bin": bins})
    g = temp.groupby("bin", observed=True).agg(rows=("p", "size"), mean_score=("p", "mean"), observed_rate=("y", "mean"))
    gap = (g["mean_score"] - g["observed_rate"]).abs()
    return {
        "ece": float((g["rows"] / len(temp) * gap).sum()),
        "mce": float(gap.max()),
        "brier_score": float(np.mean((p - y) ** 2)),  # identical to sklearn.metrics.brier_score_loss for y in {0,1}
        "rows": int(len(temp)),
        "positive_rate": float(np.mean(y)),
        "score_kind": "derived continuous risk score (sigmoid(4*(risk-0.5))), not a trained softmax probability",
    }


# --------------------------------------------------------------------------------------
# Stage 3: configurations
# --------------------------------------------------------------------------------------
def build_configs(D: Split, cal: dict[str, Any], legacy: dict[str, Any], envelope: dict[str, Any] | None,
                  train_areas: set[str]) -> list[dict[str, Any]]:
    vq, lq = cal["voltage_q"], cal["loading_q"]
    cfgs: list[dict[str, Any]] = []

    def add(key, label, group, verdict, primary=False):
        cfgs.append({"key": key, "label": label, "group": group, "verdict": verdict, "primary": primary})

    add("raw", f"(a) Raw surrogate ({CLASS_POLICY}: pred SAFE->OK)", "a",
        step_class(D.v_p, D.line_p, D.trafo_p).astype(np.int8), True)
    score = risk_score(D.v_p, D.line_p, D.trafo_p)
    for thr in THRESHOLD_GRID:
        add(f"threshold_{thr:.2f}", f"(b) Threshold-only, derived risk >= {thr:.2f}" + ("" if thr != RISK_THRESHOLD else " [primary]"),
            "b", np.where(score >= thr, 2, 0).astype(np.int8), primary=(thr == RISK_THRESHOLD))
    kw = dict(vq=vq, lq=lq)
    gated = gated_verdict(D.v_p, D.line_p, D.trafo_p, **kw)
    add("gated_uq_physics", "(c) Gated: UQ + physics (provisional lock OFF), vmax note 1.06", "c", gated, True)
    add("gated_uq_physics_vmax105", "(c) Gated: UQ + physics, vmax note 1.05 (sensitivity)", "c",
        gated_verdict_vmax(D.v_p, D.line_p, D.trafo_p, 1.05, **kw))
    add("gated_uq_physics_vmax106", "(c) Gated: UQ + physics, vmax note 1.06 (explicit check)", "c",
        gated_verdict_vmax(D.v_p, D.line_p, D.trafo_p, PHYS_V_UPPER, **kw))
    add("gated_legacy_leaky_q", "(c) Gated with LEGACY leaky q (fit on test subsample; reference only)", "c",
        gated_verdict(D.v_p, D.line_p, D.trafo_p, vq=legacy["voltage_q"], lq=legacy["loading_q"]))
    area_fail = np.array([a not in train_areas for a in D.area])
    add("gated_strict_area_membership", "(d) Gated + strict train-only area_id membership (fail-closed)", "d",
        gated_verdict(D.v_p, D.line_p, D.trafo_p, ood_status=np.where(area_fail, 2, 0).astype(np.int8), **kw))
    if envelope is not None:
        ood = ood_envelope_status(D.ev_peak, envelope["max_ev_kw"])
        add("gated_ev_envelope", "(d) Gated + EV-peak OOD envelope (>1.0x warn, >1.25x fail)", "d",
            gated_verdict(D.v_p, D.line_p, D.trafo_p, ood_status=ood, **kw), True)
    add("live_provisional", "(e) Live provisional runtime (lock ON), physics only", "e",
        gated_verdict(D.v_p, D.line_p, D.trafo_p, provisional=True, **kw), True)
    if envelope is not None:
        ood = ood_envelope_status(D.ev_peak, envelope["max_ev_kw"])
        add("live_provisional_ev_envelope", "(e) Live provisional runtime (lock ON) + EV-peak envelope", "e",
            gated_verdict(D.v_p, D.line_p, D.trafo_p, ood_status=ood, provisional=True, **kw))
    return cfgs


# --------------------------------------------------------------------------------------
# Stage 4: bootstrap / paired tests
# --------------------------------------------------------------------------------------
def boot_sums(counts: np.ndarray, cluster_idx: np.ndarray | None, n_boot: int, rng: np.random.Generator,
              chunk: int = 500) -> np.ndarray:
    """Cluster bootstrap of column sums: resample clusters (or rows) with replacement, n_boot times."""
    if cluster_idx is not None:
        _, inv = np.unique(cluster_idx, return_inverse=True)
        agg = np.zeros((inv.max() + 1, counts.shape[1]))
        np.add.at(agg, inv, counts)
        counts = agg
    n = counts.shape[0]
    out = np.empty((n_boot, counts.shape[1]))
    p = np.full(n, 1.0 / n)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        w = rng.multinomial(n, p, size=size).astype(np.float64)
        out[start:start + size] = w @ counts
    return out


def pct_ci(x: np.ndarray) -> tuple[float, float]:
    if np.all(np.isnan(x)):
        return (float("nan"), float("nan"))
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def exact_binom_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(Fraction(2 * tail, 2 ** n), Fraction(1)))


def signflip_cluster_p(d: np.ndarray, clusters: np.ndarray, n_flips: int, rng: np.random.Generator) -> float:
    _, inv = np.unique(clusters, return_inverse=True)
    D = np.bincount(inv, weights=d.astype(float))
    obs = abs(D.sum())
    if not np.any(D):
        return 1.0
    ge, done = 0, 0
    while done < n_flips:
        size = min(5000, n_flips - done)
        signs = rng.integers(0, 2, size=(size, D.size)).astype(np.float64) * 2.0 - 1.0
        ge += int((np.abs(signs @ D) >= obs - 1e-9).sum())
        done += size
    return float((ge + 1) / (n_flips + 1))


def evaluate_dataset(ds_name: str, D: Split, cal: dict[str, Any], legacy: dict[str, Any], envelope: dict[str, Any] | None,
                     train_areas: set[str], n_boot: int, seed: int, n_flips: int, ds_idx: int) -> dict[str, Any]:
    cfgs = build_configs(D, cal, legacy, envelope, train_areas)
    t_step = step_class(D.v_t, D.line_t, D.trafo_t)
    t_sched = t_step.max(axis=1)
    combos: list[tuple[str, str]] = []
    counts_list: list[np.ndarray] = []
    point: dict[tuple[str, str], dict[str, float]] = {}
    recon: dict[str, Any] = {}
    # Independent schedule-level verdicts computed from the schedule aggregates (min v, max loading, ...)
    # must equal the worst step verdict; this is a genuine check, not a tautology.
    agg = SimpleNamespace(
        v_p=D.v_p.min(1, keepdims=True), line_p=D.line_p.max(1, keepdims=True), trafo_p=D.trafo_p.max(1, keepdims=True),
        area=D.area, ev_peak=D.ev_peak)
    agg_verdict = {c["key"]: c["verdict"] for c in build_configs(agg, cal, legacy, envelope, train_areas)}
    for c in cfgs:
        v_step, v_sched = c["verdict"], c["verdict"].max(axis=1)
        recon[c["key"]] = int((agg_verdict[c["key"]].reshape(-1) != v_sched).sum())
        for level, t, v in (("schedule", t_sched, v_sched), ("step", t_step, v_step)):
            cnt = per_seq_counts(t, v)
            combos.append((c["key"], level))
            counts_list.append(cnt)
            point[(c["key"], level)] = {k: float(x) for k, x in metrics_from_conf(cnt.sum(0).reshape(3, 3)).items()}
    big = np.concatenate(counts_list, axis=1)  # (n, ncombos*9)
    ci: dict[str, dict[tuple[str, str], dict[str, tuple[float, float]]]] = {}
    boot_arrays: dict[str, np.ndarray] = {}
    for scheme_i, (scheme, cluster) in enumerate((("seq", None), ("area", D.area))):
        rng = np.random.default_rng(seed + 1000 * ds_idx + scheme_i)
        sums = boot_sums(big, cluster, n_boot, rng).reshape(n_boot, len(combos), 3, 3)
        m = metrics_from_conf(sums)
        ci[scheme] = {combo: {k: pct_ci(m[k][:, j]) for k in CI_METRICS} for j, combo in enumerate(combos)}
        if scheme == "seq":
            boot_arrays = {f"{k}|{lvl}|{m_}": m[m_][:, j] for j, (k, lvl) in enumerate(combos)
                           for m_ in ("fsr_non_safe", "fsr_violation")}
    # paired bootstrap difference (raw - other) at schedule level, sequence-cluster
    paired_ci = {}
    for c in cfgs:
        if c["key"] == "raw":
            continue
        paired_ci[c["key"]] = {
            m_: pct_ci(boot_arrays[f"raw|schedule|{m_}"] - boot_arrays[f"{c['key']}|schedule|{m_}"])
            for m_ in ("fsr_non_safe", "fsr_violation")
        }
    # coverage bootstrap (sequence cluster)
    cov = coverage_stats(D, cal["voltage_q"], cal["loading_q"], cal["line_loading_q"], cal["trafo_loading_q"])
    names = list(cov["per_seq"].keys())
    cov_counts = np.stack([cov["per_seq"][k] for k in names], axis=1)
    cov_sums = boot_sums(cov_counts, None, n_boot, np.random.default_rng(seed + 1000 * ds_idx + 7))
    cov_ci = {}
    for j, k in enumerate(names):
        # step-level cells are summed over 48 steps per sequence; schedule-level cells are 0/1 per sequence
        denom = float(N_STEPS) * D.n if k.startswith("step") else float(D.n)
        cov_ci[k] = pct_ci(cov_sums[:, j] / denom)
    # paired tests: raw vs others on unsafe-OK events (schedule level)
    rawv = cfgs[0]["verdict"].max(axis=1)
    paired = []
    rng_sf = np.random.default_rng(seed + 1000 * ds_idx + 9)
    for c in cfgs[1:]:
        if c["key"].startswith("threshold_") and c["key"] != f"threshold_{RISK_THRESHOLD:.2f}":
            continue
        if c["key"] in ("gated_uq_physics_vmax105", "gated_uq_physics_vmax106", "gated_legacy_leaky_q"):
            continue
        v2 = c["verdict"].max(axis=1)
        for event, mask in (("unsafe-OK (true NEAR or VIOLATION)", t_sched >= 1), ("violation-OK (true VIOLATION)", t_sched == 2)):
            e_raw = (rawv == 0) & mask
            e_oth = (v2 == 0) & mask
            b, cc = int((e_raw & ~e_oth).sum()), int((~e_raw & e_oth).sum())
            d = e_raw.astype(int) - e_oth.astype(int)
            paired.append({
                "comparison": f"raw vs {c['key']}", "event": event,
                "raw_events": int(e_raw.sum()), "other_events": int(e_oth.sum()),
                "raw_only": b, "other_only": cc,
                "p_mcnemar_exact": exact_binom_two_sided(b, cc),
                "p_signflip_area_cluster": signflip_cluster_p(d, D.area, n_flips, rng_sf),
            })
    return {
        "name": ds_name, "n": D.n, "n_areas": int(len(np.unique(D.area))), "cfgs": cfgs, "point": point, "ci": ci,
        "paired_ci": paired_ci, "paired": paired, "coverage": cov["fractions"], "coverage_ci": cov_ci,
        "recon_mismatch": recon, "t_step": t_step, "t_sched": t_sched,
        "manifest_agree": float(np.mean(np.array(CLASSES)[t_sched] == D.manifest_worst)),
    }


# --------------------------------------------------------------------------------------
# Verification against the saved reference CSV
# --------------------------------------------------------------------------------------
def verify_against_csv(test: Split, sub_ids: list[str]) -> dict[str, Any]:
    ref = pd.read_csv(REF_PRED_CSV)
    ref = ref[ref["sequence_id"].isin(set(sub_ids))].sort_values(["sequence_id", "time_index"])
    mine = pd.DataFrame({
        "sequence_id": np.repeat(test.ids, N_STEPS),
        "time_index": np.tile(np.arange(N_STEPS), test.n),
        **{c: test.a[c].ravel() for c in NUM_COLS[:6]},
    })
    mine = mine[mine["sequence_id"].isin(set(sub_ids))]
    merged = ref.merge(mine, on=["sequence_id", "time_index"], suffixes=("_ref", "_new"))
    diffs, rel = {}, {}
    for c in NUM_COLS[:6]:
        d = np.abs(merged[f"{c}_ref"] - merged[f"{c}_new"])
        diffs[c] = float(d.max()) if len(merged) else float("nan")
        # scaled diff: |d| / max(1, |ref|) so loadings (~1e2 %) and voltages (~1 pu) are comparable
        rel[c] = float((d / np.maximum(1.0, np.abs(merged[f"{c}_ref"]))).max()) if len(merged) else float("nan")
    new_true = step_class(merged["graph_v_min_pu_true_new"], merged["graph_max_line_loading_percent_true_new"],
                          merged["graph_max_trafo_loading_percent_true_new"])
    new_pred = step_class(merged["graph_v_min_pu_pred_new"], merged["graph_max_line_loading_percent_pred_new"],
                          merged["graph_max_trafo_loading_percent_pred_new"])
    cls = np.array(CLASSES)
    complete = len(merged) == len(sub_ids) * N_STEPS
    max_abs = float(max(diffs.values())) if diffs else float("nan")
    max_rel = float(max(rel.values())) if rel else float("nan")
    tc = int((cls[new_true] != merged["primary_class"].to_numpy()).sum())
    pc = int((cls[new_pred] != merged["predicted_primary_class"].to_numpy()).sum())
    if complete and max_abs == 0.0:
        level = "bit-exact"
    elif complete and max_rel <= 1e-5 and tc == 0 and pc == 0:
        level = "float32 round-off only (scaled diff <= 1e-5, identical class labels)"
    else:
        level = "MISMATCH - investigate before trusting results"
    return {
        "reference_csv": str(_disp(REF_PRED_CSV)),
        "expected_rows": len(sub_ids) * N_STEPS, "rows_compared": int(len(merged)),
        "max_abs_diff_by_column": diffs, "max_scaled_diff_by_column": rel,
        "max_abs_diff_overall": max_abs, "max_scaled_diff_overall": max_rel,
        "exact_agreement": bool(complete and max_abs == 0.0),
        "agreement_level": level,
        "true_class_mismatches_vs_csv": tc, "pred_class_mismatches_vs_csv": pc,
    }


# --------------------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------------------
def pct(x: float, d: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def pct_ci_str(x: float, ci: tuple[float, float], d: int = 2) -> str:
    return f"{pct(x, d)} [{pct(ci[0], d)}, {pct(ci[1], d)}]"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build_csv(results: list[dict[str, Any]]) -> pd.DataFrame:
    recs = []
    for res in results:
        for c in res["cfgs"]:
            for level in ("schedule", "step"):
                p = res["point"][(c["key"], level)]
                rec = {"dataset": res["name"], "level": level, "config": c["key"], "label": c["label"],
                       "group": c["group"], "primary_config": c["primary"],
                       "total": int(p["total"]), "ok_count": int(p["ok_count"]), "ok_coverage": p["ok_coverage"],
                       "incorrect_ok": int(p["incorrect_ok"]), "incorrect_ok_near": int(p["incorrect_ok_near"]),
                       "incorrect_ok_violation": int(p["incorrect_ok_violation"]),
                       "fsr_non_safe": p["fsr_non_safe"], "fsr_violation": p["fsr_violation"],
                       "violation_recall": p["violation_recall"], "macro_f1": p["macro_f1"],
                       "macro_f1_binary": p["macro_f1_binary"],
                       "cautious_rate": p["cautious_rate"], "reject_rate": p["reject_rate"]}
                for scheme in ("seq", "area"):
                    for m in CI_METRICS:
                        lo, hi = res["ci"][scheme][(c["key"], level)][m]
                        rec[f"{m}_ci_{scheme}_lo"], rec[f"{m}_ci_{scheme}_hi"] = lo, hi
                recs.append(rec)
    return pd.DataFrame(recs)


def results_table(res: dict[str, Any], level: str, only_primary: bool = False) -> str:
    rows = []
    for c in res["cfgs"]:
        if only_primary and not c["primary"]:
            continue
        p = res["point"][(c["key"], level)]
        ci = res["ci"]["seq"][(c["key"], level)]
        rows.append([
            f"`{c['key']}`", int(p["total"]), int(p["ok_count"]), pct(p["ok_coverage"]),
            f"{int(p['incorrect_ok'])} ({int(p['incorrect_ok_near'])} / {int(p['incorrect_ok_violation'])})",
            pct_ci_str(p["fsr_non_safe"], ci["fsr_non_safe"]), pct_ci_str(p["fsr_violation"], ci["fsr_violation"]),
            pct(p["violation_recall"]), f"{p['macro_f1']:.3f}", pct(p["cautious_rate"]), pct(p["reject_rate"]),
        ])
    hdr = ["config", "total", "OK", "OK cov.", "bad OK (NEAR / VIOL)", "FSR non-safe [95% CI, seq]",
           "FSR violation [95% CI, seq]", "viol. recall", "macro-F1", "CAUTIOUS", "REJECT"]
    return md_table(hdr, rows)


def ci_table(res: dict[str, Any], level: str, keys: list[str] | None = None) -> str:
    rows = []
    for c in res["cfgs"]:
        if keys is not None and c["key"] not in keys:
            continue
        p = res["point"][(c["key"], level)]
        for scheme in ("seq", "area"):
            ci = res["ci"][scheme][(c["key"], level)]
            rows.append([f"`{c['key']}`", "sequence" if scheme == "seq" else "area"] +
                        [pct_ci_str(p[m], ci[m], 2) if m != "macro_f1" else
                         f"{p[m]:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]" for m in CI_METRICS])
    return md_table(["config", "cluster", "FSR non-safe", "FSR violation", "OK coverage", "violation recall", "macro-F1"], rows)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="5 cal + 5 test sequences, n-boot 200, writes to revision_outputs/smoke_gate_eval/")
    ap.add_argument("--skip-inference", action="store_true", help="re-run Stages 2-4 from saved parquets")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                    help="skip sequence_ids already present in the parquet (default on; --no-resume restarts)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples (default 10000; 200 with --smoke)")
    ap.add_argument("--n-signflip", type=int, default=None, help="sign-flip permutations (default 100000; 2000 with --smoke)")
    ap.add_argument("--seed", type=int, default=20260604)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args = ap.parse_args()

    n_boot = args.n_boot if args.n_boot is not None else (200 if args.smoke else 10000)
    n_flips = args.n_signflip if args.n_signflip is not None else (2000 if args.smoke else 100000)
    out_dir = REV_DIR / "smoke_gate_eval" if args.smoke else REV_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = (out_dir if args.smoke else ROOT) / "GATE_AND_CALIBRATION_RESULTS.md"
    table_path = out_dir / "gate_comparison_table.csv"
    log(f"mode={'SMOKE' if args.smoke else 'FULL'}  out_dir={out_dir}  n_boot={n_boot}")

    manifest = load_manifest()
    sel = select_sequences(manifest, args.smoke)
    train_areas = set(manifest.loc[manifest["split"] == "train", "secondary_area_id"])
    area_sets = {s: set(manifest.loc[manifest["split"] == s, "secondary_area_id"]) for s in ("train", "validation", "calibration", "test")}
    overlaps = {f"{a}&{b}": len(area_sets[a] & area_sets[b]) for i, a in enumerate(area_sets) for b in list(area_sets)[i + 1:]}
    log(f"calibration: {sel['cal_full_n']} seqs / {sel['cal_full_areas']} areas ; test: {sel['test_full_n']} seqs / "
        f"{sel['test_full_areas']} areas ; area overlaps: {overlaps}")

    # ---------------- Stage 1 ----------------
    if not args.skip_inference:
        run_inference(sel, out_dir, args.resume, args.save_every, args.threads)
    cal = Split(sel["cal"], out_dir / "cal_predictions_full.parquet", "calibration")
    test = Split(sel["test"], out_dir / "test_predictions_full.parquet", "test")
    sub_mask = np.isin(test.ids, np.asarray(sel["sub_ids"]))
    sub = test.subset(sub_mask, "subsample_1024")
    verification = verify_against_csv(test, sel["sub_ids"])
    ref_ids = set(pd.read_csv(REF_PRED_CSV, usecols=["sequence_id"])["sequence_id"])
    verification["subsample_ids_match_reference_csv"] = bool(set(sel["sub_ids_full"]) == ref_ids)
    log(f"verification vs CSV: rows {verification['rows_compared']}/{verification['expected_rows']}  "
        f"max|diff|={verification['max_abs_diff_overall']:.3e}  exact={verification['exact_agreement']}  "
        f"[{verification['agreement_level']}]  "
        f"class mismatches true/pred = {verification['true_class_mismatches_vs_csv']}/{verification['pred_class_mismatches_vs_csv']}")

    # ---------------- Stage 2 ----------------
    # Post-revision releases ship calibration.json fit on the calibration split; fall back to the
    # archived pre-revision leaky test-fit constants so the legacy-vs-honest comparison remains valid.
    legacy_raw = json.loads(LEGACY_CAL_PATH.read_text(encoding="utf-8"))
    if legacy_raw.get("fit_split") == "calibration" or "test" not in (legacy_raw.get("splits") or []):
        legacy = {
            "voltage_q": 0.02572793960571301,
            "loading_q": 25.092823863029473,
            "row_count": 49152,
            "area_count": 350,
            "splits": ["test"],
        }
    else:
        legacy = legacy_raw
    honest = fit_calibration(cal)
    q = (honest["voltage_q"], honest["loading_q"], honest["line_loading_q"], honest["trafo_loading_q"])
    ece = {}
    for name, D in (("full_test", test), ("subsample_1024", sub)):
        p = risk_score(D.v_p, D.line_p, D.trafo_p)
        y_step = (step_class(D.v_t, D.line_t, D.trafo_t) > 0).astype(float)
        ece[name] = {"step_level": ece_brier(p.ravel(), y_step.ravel()),
                     "schedule_level": ece_brier(p.max(1), y_step.max(1))}
    legacy_cov = {n: coverage_stats(D, legacy["voltage_q"], legacy["loading_q"], legacy["loading_q"], legacy["loading_q"])["fractions"]
                  for n, D in (("full_test", test), ("subsample_1024", sub))}
    envelope = load_envelope(ENVELOPE_PATH)
    if envelope is None and args.smoke:
        pk = float(np.quantile(test.ev_peak, 0.5))
        envelope = {"max_ev_kw": pk if pk > 0 else 1.0, "path": "SYNTHETIC (smoke only, not a real train envelope)", "synthetic": True}
    log(f"EV envelope: {envelope}")
    honest.update({
        "legacy_calibration_for_comparison": {
            "voltage_q": legacy["voltage_q"], "loading_q": legacy["loading_q"], "row_count": legacy["row_count"],
            "area_count": legacy["area_count"], "splits": legacy.get("splits"),
            "leakage_note": "legacy calibration.json was fitted on the 1,024-sequence TEST subsample (splits=['test'], "
                            "49,152 rows) that was later used to evaluate coverage and gating.",
        },
        "checkpoint": str(_disp(CKPT_PATH)), "checkpoint_sha256": sha256_file(CKPT_PATH),
        "area_overlaps_between_splits": overlaps, "smoke": bool(args.smoke),
    })

    # ---------------- Stages 3 & 4 ----------------
    results = []
    for i, (name, D) in enumerate((("full_test", test), ("subsample_1024", sub))):
        log(f"evaluating {name}: {D.n} schedules, {len(np.unique(D.area))} areas")
        results.append(evaluate_dataset(name, D, honest, legacy, envelope, train_areas, n_boot, args.seed, n_flips, i))
    honest["test_coverage"] = {r["name"]: {"fractions": r["coverage"],
                                           "ci95_sequence_cluster": {k: list(v) for k, v in r["coverage_ci"].items()},
                                           "legacy_leaky_q_fractions": legacy_cov[r["name"]]} for r in results}
    honest["ece_brier_derived_risk_score"] = ece
    honest["verification_vs_reference_csv"] = verification
    (out_dir / "honest_calibration.json").write_text(json.dumps(honest, indent=2, default=float), encoding="utf-8")

    table = build_csv(results)
    table.to_csv(table_path, index=False)
    report = render_report(args, n_boot, n_flips, sel, honest, legacy, verification, results, ece, legacy_cov, envelope,
                           overlaps, test, sub, out_dir, table_path)
    report_path.write_text(report, encoding="utf-8")
    log(f"wrote {report_path}\nwrote {table_path}\nwrote {out_dir / 'honest_calibration.json'}")
    return 0


def render_report(args, n_boot, n_flips, sel, honest, legacy, ver, results, ece, legacy_cov, envelope, overlaps,
                  test: Split, sub: Split, out_dir: Path, table_path: Path) -> str:
    L: list[str] = []
    add = L.append
    full, sm = results
    add("# Gate and calibration results (leakage-free)\n")
    if args.smoke:
        add("> **SMOKE RUN** - 5 calibration + 5 test sequences. Plumbing check only; none of the numbers below are results.\n")
    add(f"Generated by `run_calibration_and_gate_eval.py` (seed {args.seed}, {n_boot:,} bootstrap resamples, "
        f"{n_flips:,} sign-flip permutations). Model: `{honest['checkpoint']}` ({honest['checkpoint_sha256'][:23]}...). "
        "Inputs under the repository root, `extra/` and the paper folder were only read.\n")

    # headline
    def hl(res, key, level="schedule"):
        p, ci = res["point"][(key, level)], res["ci"]["seq"][(key, level)]
        return (f"OK coverage {pct(p['ok_coverage'])}, FSR_non-safe {pct_ci_str(p['fsr_non_safe'], ci['fsr_non_safe'])}, "
                f"FSR_violation {pct_ci_str(p['fsr_violation'], ci['fsr_violation'])}")

    add("## 1. Headline (schedule level = worst case over 48 steps; primary)\n")
    add(f"Held-out test, {full['n']:,} schedules / {full['n_areas']} areas:\n")
    for key, lab in (("raw", "Raw surrogate"), (f"threshold_{RISK_THRESHOLD:.2f}", f"Threshold-only ({RISK_THRESHOLD})"),
                     ("gated_uq_physics", "Gated UQ+physics (lock OFF)")):
        add(f"- **{lab}**: {hl(full, key)}")
    if ("gated_ev_envelope", "schedule") in full["point"]:
        add(f"- **Gated + EV envelope**: {hl(full, 'gated_ev_envelope')}")
    lp = full["point"][("live_provisional", "schedule")]
    add(f"- **Live provisional runtime (lock ON)**: OK coverage {pct(lp['ok_coverage'])} "
        f"({'0% OK confirmed' if lp['ok_count'] == 0 else 'NON-ZERO OK - unexpected'}), CAUTIOUS {pct(lp['cautious_rate'])}, REJECT {pct(lp['reject_rate'])}")
    add("")

    # leakage
    add("## 2. Calibration leakage fix\n")
    lg = honest["legacy_calibration_for_comparison"]
    add("The shipped `calibration.json` was fitted on the **1,024-sequence test subsample** (`splits: ['test']`, 49,152 rows, "
        f"{lg['area_count']} areas) - the same schedules later used to report coverage/gating, i.e. test leakage. "
        "The bounds below are fitted **only on the calibration split**.\n")
    add(md_table(["quantity", "legacy (leaky)", "honest (calibration split)"], [
        ["fit split", "test subsample", f"calibration ({honest['n_sequences']:,} seq / {honest['n_areas']} areas / {honest['n_step_rows']:,} steps)"],
        ["voltage_q (pu)", f"{lg['voltage_q']:.5f}", f"{honest['voltage_q']:.5f}"],
        ["loading_q pooled (%)", f"{lg['loading_q']:.3f}", f"{honest['loading_q']:.3f}"],
        ["line_loading_q (%)", "n/a", f"{honest['line_loading_q']:.3f}"],
        ["trafo_loading_q (%)", "n/a", f"{honest['trafo_loading_q']:.3f}"],
    ]))
    add("")
    add("Area overlap between splits (must be 0 for an area-held-out design): " +
        ", ".join(f"`{k}`={v}" for k, v in overlaps.items()) + ".\n")

    # verification
    add("## 3. Stage 1 verification - re-inference vs saved predictions\n")
    add(f"Compared {ver['rows_compared']:,} of {ver['expected_rows']:,} step rows of the 1,024-sequence subsample "
        f"(`random_state={SUBSAMPLE_SEED}`; sequence set identical to the reference CSV: **{ver['subsample_ids_match_reference_csv']}**"
        + (" - smoke compares only its 5 sequences" if args.smoke else "") + f") against `{ver['reference_csv']}`.\n")
    add(md_table(["column", "max abs diff", "max scaled diff |d|/max(1,|ref|)"],
                 [[f"`{k}`", f"{v:.3e}", f"{ver['max_scaled_diff_by_column'][k]:.3e}"] for k, v in ver["max_abs_diff_by_column"].items()]))
    add(f"\nOverall max abs diff = **{ver['max_abs_diff_overall']:.3e}** (scaled {ver['max_scaled_diff_overall']:.3e}) -> "
        f"bit-exact: **{ver['exact_agreement']}**; verdict: **{ver['agreement_level']}**. "
        f"Class-label parity with the CSV (vectorised policy re-implementation): true mismatches {ver['true_class_mismatches_vs_csv']}, "
        f"predicted mismatches {ver['pred_class_mismatches_vs_csv']}.\n")
    add("Cached schedule-label agreement (my worst-step true class vs manifest `worst_primary_class_canonical`): "
        f"full test {pct(full['manifest_agree'])}, subsample {pct(sm['manifest_agree'])}.\n")

    # coverage
    add("## 4. Empirical bound coverage on untouched test data\n")
    add("Event: `v_min_true >= v_min_pred - voltage_q` and `max_loading_true <= max_loading_pred + loading_q` "
        "(`max_loading = max(line, trafo)`). Nominal 95% is a per-step, per-target residual quantile; schedule-level "
        "events use the worst case over 48 steps. 95% CIs: sequence-cluster bootstrap.\n")
    rows = []
    for res in results:
        cov, cci, lc = res["coverage"], res["coverage_ci"], legacy_cov[res["name"]]
        for k in ("step_voltage", "step_loading_pooled", "step_joint_pooled", "step_loading_separate", "step_joint_separate",
                  "schedule_voltage", "schedule_loading_pooled", "schedule_joint_pooled", "schedule_loading_separate", "schedule_joint_separate"):
            rows.append([res["name"], k, pct_ci_str(cov[k], cci[k]), "-" if "separate" in k else pct(lc[k])])
        rows.append([res["name"], "schedule_all_48_steps_joint_pooled", pct(cov["schedule_all_steps_joint_pooled"]), "-"])
    add(md_table(["dataset", "event", "coverage (honest q) [95% CI]", "coverage (legacy leaky q)"], rows))
    add("")

    add("### ECE / Brier of the derived risk score\n")
    add("**The score is a derived continuous risk score** (`sigmoid(4*(risk-0.5))`, risk from predicted voltage/loading margins; "
        "logic from `build_pf_opf_model_evidence_package.py`), **not a trained softmax probability**. Target = true non-SAFE "
        "(step: per-step class; schedule: worst-case class). 10 equal-width bins.\n")
    add(md_table(["dataset", "level", "rows", "non-SAFE rate", "ECE", "MCE", "Brier"],
                 [[n, lvl, f"{e['rows']:,}", pct(e["positive_rate"]), f"{e['ece']:.4f}", f"{e['mce']:.4f}", f"{e['brier_score']:.4f}"]
                  for n, d in ece.items() for lvl, e in d.items()]))
    add("")

    # comparison
    add("## 5. Raw vs Threshold-only vs Gated pipeline\n")
    add("Verdict -> class mapping used for macro-F1 / violation recall: OK->SAFE, CAUTIOUS->NEAR, REJECT->VIOLATION. "
        "Threshold-only is a binary filter (flagged -> REJECT, consistent with the evidence package's non-SAFE->VIOLATION mapping), "
        "so its CAUTIOUS rate is 0 by construction. `FSR_non-safe` = true NEAR/VIOLATION approved OK / true non-SAFE; "
        "`FSR_violation` = true VIOLATION approved OK / true VIOLATION; violation recall = true VIOLATION that received REJECT. "
        "Ground truth: class policy applied to the true PF targets (v_max defaults to 1.0 as in `classes_from_pf_targets`).\n")
    notes = [
        "(c) Gated rows use the **calibration-split** `voltage_q`/`loading_q` in the production gate logic: UQ warn if `min(v_min)-voltage_q < 0.955` "
        "or `max(line,trafo)+loading_q > 88` (-> CAUTIOUS); physics REJECT if `v_min < 0.94` or loading > 100%. Provisional lock is OFF (counterfactual).",
        "`v_max` is null for this model (`PredictionSeries.v_max_pu=[None]*48`), so the 1.05-vs-1.06 upper-voltage note cannot trigger; "
        "the two sensitivity rows are identical to the base gated row by construction.",
        "`gated_legacy_leaky_q` is shown for reference only (what the gate looked like with the leaked bounds).",
    ]
    if envelope is None:
        notes.append(f"(d) EV-peak OOD envelope: `{_disp(ENVELOPE_PATH)}` was **not found**, so the envelope rows were skipped. "
                     "Create it (train-only peak-EV maximum, key `max_ev_kw`) and re-run with `--skip-inference`.")
    else:
        notes.append(f"(d) EV-peak envelope: train-only max peak EV = {envelope['max_ev_kw']:.3f} kW from `{envelope['path']}`; "
                     ">1.0x -> OOD warn (CAUTIOUS), >1.25x -> OOD fail (REJECT). Peak EV per schedule = max over the 48 steps of the cached "
                     "total EV active power (`injection_summary[:,2]`, existing + proposed EV) - the envelope must use the same definition."
                     + (" **The envelope used here is SYNTHETIC (smoke only).**" if envelope.get("synthetic") else ""))
    strict = full["point"][("gated_strict_area_membership", "schedule")]
    notes.append(f"(d) **Strict train-only `area_id` membership rejects {pct(strict['reject_rate'], 1)} of area-held-out test schedules "
                 "by fail-closed design** (test areas are disjoint from train areas), so it cannot be used as an operational OOD criterion on this split; "
                 "the peak-EV envelope row is the usable OOD test.")
    notes.append("(e) Live provisional runtime follows `policy_engine.py:63-65`: physics fail -> REJECT first, otherwise `checkpoint_provisional` -> CAUTIOUS; OK is unreachable. "
                 "OOD area membership is not applied in `live_provisional` (the shipped `ood_support.json` lists 3,772 areas incl. the test areas).")
    for n_ in notes:
        add(f"- {n_}")
    add("")
    for res in results:
        add(f"### 5.{1 if res is full else 2} {res['name']} ({res['n']:,} schedules, {res['n_areas']} areas)\n")
        add("**Schedule level (primary)**\n")
        add(results_table(res, "schedule"))
        add("\n**Step level (alongside)** - " + f"{res['n'] * N_STEPS:,} steps\n")
        add(results_table(res, "step"))
        add("")

    # reconciliation
    add("## 6. Reconciling step-level and schedule-level metrics\n")
    add("The two levels answer different questions and use different denominators, so their numbers are not interchangeable:\n")
    add("- A schedule's label/verdict is the **worst of its 48 steps**. For every configuration here the schedule verdict equals the maximum step "
        "verdict (OK < CAUTIOUS < REJECT) because all rules are monotone in the per-step predictions; mismatches found: "
        f"{sum(full['recon_mismatch'].values()) + sum(sm['recon_mismatch'].values())} (expected 0).")
    add("- So a schedule is OK only if **all 48** steps are OK: schedule OK coverage <= step OK coverage, and a single missed step is enough "
        "for a schedule-level false-safe.")
    add("- Prevalence differs strongly: rare non-SAFE steps become a majority of non-SAFE schedules; the FSR denominators are therefore different populations.\n")
    prev = []
    for res in results:
        ts, tsc = res["t_step"], res["t_sched"]
        prev.append([res["name"], "step"] + [pct(float((ts == k).mean())) for k in range(3)] + [f"{ts.size:,}"])
        prev.append([res["name"], "schedule"] + [pct(float((tsc == k).mean())) for k in range(3)] + [f"{tsc.size:,}"])
    add(md_table(["dataset", "level", "true SAFE", "true NEAR", "true VIOLATION", "units"], prev))
    add("")
    rec = []
    for res in results:
        for c in res["cfgs"]:
            if not c["primary"]:
                continue
            ps, pt = res["point"][(c["key"], "step")], res["point"][(c["key"], "schedule")]
            rec.append([res["name"], f"`{c['key']}`", pct(ps["ok_coverage"]), pct(pt["ok_coverage"]),
                        pct(ps["fsr_non_safe"]), pct(pt["fsr_non_safe"]), pct(ps["fsr_violation"]), pct(pt["fsr_violation"])])
    add(md_table(["dataset", "config", "OK cov. step", "OK cov. schedule", "FSR non-safe step", "FSR non-safe schedule",
                  "FSR viol. step", "FSR viol. schedule"], rec))
    add("")

    # bootstrap
    add(f"## 7. Cluster bootstrap CIs ({n_boot:,} resamples, seed {args.seed}, 95% percentile)\n")
    add("Resampling units: whole **sequences** (primary) and whole **areas** (sensitivity; all schedules of an area move together, "
        "which respects within-area dependence). The same resample weights are shared by all configurations, so differences are paired.\n")
    key_cfgs = ["raw", f"threshold_{RISK_THRESHOLD:.2f}", "gated_uq_physics", "gated_ev_envelope", "live_provisional"]
    for res in results:
        add(f"### {res['name']} - schedule level\n")
        add(ci_table(res, "schedule", key_cfgs))
        add(f"\n### {res['name']} - step level\n")
        add(ci_table(res, "step", key_cfgs))
        add("")
    add("### Paired bootstrap differences (Raw minus other, schedule level, sequence cluster)\n")
    prow = []
    for res in results:
        for key, d in res["paired_ci"].items():
            if key.startswith("threshold_") and key != f"threshold_{RISK_THRESHOLD:.2f}":
                continue
            if key in ("gated_uq_physics_vmax105", "gated_uq_physics_vmax106", "gated_legacy_leaky_q"):
                continue
            a, b = res["point"][("raw", "schedule")], res["point"][(key, "schedule")]
            prow.append([res["name"], f"`{key}`",
                         pct_ci_str(a["fsr_non_safe"] - b["fsr_non_safe"], d["fsr_non_safe"]),
                         pct_ci_str(a["fsr_violation"] - b["fsr_violation"], d["fsr_violation"])])
    add(md_table(["dataset", "other config", "delta FSR non-safe", "delta FSR violation"], prow))
    add("")

    add("## 8. Paired tests: Raw vs Gated on identical test schedules\n")
    add("Event per schedule = approved OK although the true class is unsafe. `raw_only`/`other_only` are the discordant counts. "
        "`p_mcnemar_exact` is the two-sided exact binomial (identical to an exact sign-flip test over schedules). "
        "`p_signflip_area_cluster` flips the sign of each **area's** summed paired difference (Monte Carlo, "
        f"{n_flips:,} flips) to respect within-area correlation.\n")
    add(md_table(["dataset", "comparison", "event", "raw events", "other events", "raw_only", "other_only", "p McNemar exact", "p sign-flip (area)"],
                 [[res["name"], f"`{p['comparison']}`", p["event"], p["raw_events"], p["other_events"], p["raw_only"], p["other_only"],
                   f"{p['p_mcnemar_exact']:.3g}", f"{p['p_signflip_area_cluster']:.3g}"] for res in results for p in res["paired"]]))
    add("")

    add("## 9. Caveats\n")
    add("- ECE/Brier use a derived risk score, not a calibrated classifier probability.")
    add("- Coverage is a marginal, per-target statement; schedule-level 'worst of 48' events are a different (and, for a single global quantile, typically different-looking) quantity from step-level coverage.")
    add("- The gated pipeline's OK region is determined by UQ margins that are fitted on pooled step-level residuals; it is not a conformal guarantee on the schedule-level worst case.")
    add("- The 1,024 subsample is a subset of the 6,028 test schedules (same inference); its CIs are wider and it is not an independent replication.")
    add("- Ground truth uses `classes_from_pf_targets` (v_max = 1.0 default), i.e. overvoltage is not part of the labels.")
    add(f"\nArtifacts: `{_disp(table_path)}`, `{_disp((out_dir / 'honest_calibration.json'))}`, "
        f"`{_disp((out_dir / 'cal_predictions_full.parquet'))}`, `{_disp((out_dir / 'test_predictions_full.parquet'))}`.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
