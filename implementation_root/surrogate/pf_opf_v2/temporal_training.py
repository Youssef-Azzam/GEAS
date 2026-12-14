from __future__ import annotations

import json
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .temporal_metrics import horizon_metrics, prediction_rows_from_sequences, temporal_graph_metrics
from .temporal_models import MODEL_RESEARCH_TABLE, torch_model_factory


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_temporal_run_state(path: str | Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    state = {"updated_at_utc": _utc_now_iso(), **payload}
    write_json(Path(path), state)


def scan_temporal_training_resume_candidates(
    output_root: str | Path,
    *,
    total_epochs: int = 30,
    model_names: list[str] | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find recent temporal training runs with resumable unfinished checkpoints."""

    output_root = Path(output_root)
    runs_root = output_root / "runs"
    if not runs_root.exists():
        return []
    wanted = set(model_names or [])
    candidates: list[dict[str, Any]] = []
    runs = sorted(
        [path for path in runs_root.glob("temporal_pf_opf_*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for run_root in runs:
        checkpoint_dir = run_root / "checkpoints"
        checkpoint_files = sorted(checkpoint_dir.glob("*.pt"), key=lambda path: path.stat().st_mtime, reverse=True) if checkpoint_dir.exists() else []
        histories = {path.name.replace("_history.csv", ""): path for path in run_root.glob("*_history.csv")}
        status_files = {path.name.replace("_checkpoint_status.json", ""): path for path in run_root.glob("*_checkpoint_status.json")}
        models = set(histories) | set(status_files) | {_model_name_from_checkpoint(path) for path in checkpoint_files}
        models.discard("")
        if wanted:
            models &= wanted
        for model_name in sorted(models):
            model_checkpoints = [path for path in checkpoint_files if _model_name_from_checkpoint(path) == model_name]
            if not model_checkpoints:
                continue
            latest_checkpoint = _preferred_resume_checkpoint(model_checkpoints, model_name)
            checkpoint_epoch = _checkpoint_epoch(latest_checkpoint) if latest_checkpoint is not None else None
            history_epoch = _history_last_epoch(histories.get(model_name))
            status = _try_read_json(status_files.get(model_name))
            status_epoch = _safe_int(status.get("latest_epoch"))
            effective_epoch = max([value for value in (checkpoint_epoch, status_epoch) if value is not None], default=None)
            has_interrupted = any("_interrupted_epoch_" in path.name for path in model_checkpoints)
            is_finished = effective_epoch is not None and effective_epoch >= int(total_epochs)
            has_final_metrics = _metrics_contains_model(run_root / "temporal_torch_model_metrics.csv", model_name)
            if is_finished and has_final_metrics and not has_interrupted:
                continue
            reasons: list[str] = []
            if effective_epoch is None:
                reasons.append("checkpoint epoch unknown")
            elif effective_epoch < int(total_epochs):
                reasons.append(f"checkpoint epoch {effective_epoch} < target {total_epochs}")
            if history_epoch is not None and effective_epoch is not None and history_epoch > effective_epoch:
                reasons.append(f"history reached epoch {history_epoch}, but resumable checkpoint is epoch {effective_epoch}")
            if has_interrupted:
                reasons.append("interrupted checkpoint exists")
            if not has_final_metrics:
                reasons.append("final torch metrics for this model not written")
            candidates.append(
                {
                    "run_root": str(run_root),
                    "run_name": run_root.name,
                    "model_name": model_name,
                    "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
                    "latest_checkpoint_name": latest_checkpoint.name if latest_checkpoint else None,
                    "checkpoint_epoch": effective_epoch,
                    "history_last_epoch": history_epoch,
                    "target_epochs": int(total_epochs),
                    "checkpoint_count": len(model_checkpoints),
                    "has_interrupted_checkpoint": has_interrupted,
                    "has_final_metrics": has_final_metrics,
                    "resume_recommended": not is_finished or not has_final_metrics or has_interrupted,
                    "reason": "; ".join(reasons) if reasons else "resumable candidate",
                    "run_mtime_utc": datetime.fromtimestamp(run_root.stat().st_mtime, tz=timezone.utc).isoformat(),
                    "checkpoint_mtime_utc": datetime.fromtimestamp(latest_checkpoint.stat().st_mtime, tz=timezone.utc).isoformat()
                    if latest_checkpoint
                    else None,
                }
            )
    candidates.sort(key=lambda row: row.get("checkpoint_mtime_utc") or row.get("run_mtime_utc") or "", reverse=True)
    return candidates[: int(limit)]


def _try_read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _model_name_from_checkpoint(path: Path) -> str:
    name = path.name
    for suffix in ("_latest.pt", "_best.pt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    interrupted_match = re.match(r"(.+)_interrupted_epoch_\d+\.pt$", name)
    if interrupted_match:
        return str(interrupted_match.group(1))
    epoch_match = re.match(r"(.+)_epoch_\d+\.pt$", name)
    if epoch_match:
        return str(epoch_match.group(1))
    return ""


def _preferred_resume_checkpoint(checkpoints: list[Path], model_name: str) -> Path | None:
    latest = [path for path in checkpoints if path.name == f"{model_name}_latest.pt"]
    if latest:
        return latest[0]
    interrupted = [path for path in checkpoints if "_interrupted_epoch_" in path.name]
    if interrupted:
        return sorted(interrupted, key=lambda path: path.stat().st_mtime, reverse=True)[0]
    epoch = [path for path in checkpoints if "_epoch_" in path.name]
    if epoch:
        return sorted(epoch, key=lambda path: (_checkpoint_epoch(path) or -1, path.stat().st_mtime), reverse=True)[0]
    return sorted(checkpoints, key=lambda path: path.stat().st_mtime, reverse=True)[0] if checkpoints else None


def _checkpoint_epoch(path: Path | None) -> int | None:
    if path is None:
        return None
    import re

    match = re.search(r"_(?:interrupted_epoch|epoch)_(\d+)\.pt$", path.name)
    if match:
        return int(match.group(1))
    try:
        payload = _torch_load_checkpoint(path, "cpu")
        return _safe_int(payload.get("epoch"))
    except Exception:
        return None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _history_last_epoch(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    try:
        df = pd.read_csv(path, usecols=lambda col: col == "epoch")
        if df.empty:
            return None
        return int(df["epoch"].max())
    except Exception:
        return None


def _metrics_contains_model(path: Path, model_name: str) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path, usecols=lambda col: col == "model_name")
        return bool(df["model_name"].astype(str).eq(model_name).any())
    except Exception:
        return False


def load_sequence(path: str | Path) -> dict[str, Any]:
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Temporal cache tensor does not exist: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise OSError(f"Temporal cache tensor is empty/corrupt: {path} (size={size} bytes)")
    if not zipfile.is_zipfile(path):
        raise OSError(f"Temporal cache tensor is not a valid Torch ZIP: {path} (size={size} bytes)")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except (OSError, RuntimeError, EOFError) as exc:
        raise OSError(f"Failed to load temporal cache tensor: {path} (size={size} bytes): {exc}") from exc


def split_cache_manifest(cache_manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        split: cache_manifest[cache_manifest["split"].astype(str).eq(split)].copy()
        for split in ("train", "validation", "calibration", "test")
    }


def _load_graph_arrays(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for row in rows.to_dict(orient="records"):
        sample = load_sequence(row["cache_path"])
        x_parts.append(sample["injection_summary"].numpy())
        y_parts.append(sample["y_graph"].numpy())
        records.append(dict(row))
    if not x_parts:
        return np.empty((0, 0, 0)), np.empty((0, 0, 0)), []
    return np.stack(x_parts, axis=0), np.stack(y_parts, axis=0), records


def train_statistical_baselines(
    cache_manifest: pd.DataFrame,
    run_root: Path,
    *,
    model_names: list[str] | None = None,
    max_eval_sequences: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    model_names = model_names or [
        "persistence_last_value",
        "time_index_mean",
        "ridge_sequence",
        "hist_gradient_boosting_sequence",
    ]
    run_root = Path(run_root)
    split_frames = split_cache_manifest(cache_manifest)
    train_x, train_y, _train_records = _load_graph_arrays(split_frames["train"])
    test_rows = split_frames["test"] if not split_frames["test"].empty else split_frames["calibration"]
    if max_eval_sequences is not None:
        test_rows = _limit_rows(test_rows, int(max_eval_sequences), seed=20260528)
    test_x, test_y, test_records = _load_graph_arrays(test_rows)
    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    skipped: list[dict[str, Any]] = []
    if train_x.size == 0 or test_x.size == 0:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "statistical_baselines", "reason": "empty train or test split"}]
    for name in model_names:
        try:
            pred = _predict_statistical_baseline(name, train_x, train_y, test_x)
            metrics = temporal_graph_metrics(test_y, pred)
            metrics.update(horizon_metrics(test_y, pred))
            metrics["model_name"] = name
            metrics["family"] = "baseline"
            metrics_rows.append(metrics)
            pred_rows = prediction_rows_from_sequences(test_records, test_y, pred)
            pred_rows["model_name"] = name
            prediction_frames.append(pred_rows)
        except Exception as exc:
            skipped.append({"section": name, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    metrics_df.to_csv(run_root / "temporal_statistical_baseline_metrics.csv", index=False)
    predictions_df.to_csv(run_root / "temporal_statistical_baseline_predictions.csv", index=False)
    return metrics_df, predictions_df, skipped


def _predict_statistical_baseline(name: str, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    if name == "persistence_last_value":
        baseline = train_y[:, 0:1, :].mean(axis=0, keepdims=False)
        return np.repeat(baseline[None, :, :], test_x.shape[0], axis=0).repeat(test_x.shape[1], axis=1)
    if name == "time_index_mean":
        mean_by_time = train_y.mean(axis=0)
        return np.repeat(mean_by_time[None, :, :], test_x.shape[0], axis=0)
    train_rows = _flatten_time_features(train_x)
    test_rows = _flatten_time_features(test_x)
    train_targets = train_y.reshape(-1, train_y.shape[-1])
    if name == "ridge_sequence":
        from sklearn.linear_model import Ridge
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), MultiOutputRegressor(Ridge(alpha=1.0)))
        model.fit(train_rows, train_targets)
        pred = model.predict(test_rows)
        return pred.reshape(test_x.shape[0], test_x.shape[1], train_y.shape[-1])
    if name == "hist_gradient_boosting_sequence":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor

        model = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=60, learning_rate=0.05, random_state=20260527))
        model.fit(train_rows, train_targets)
        pred = model.predict(test_rows)
        return pred.reshape(test_x.shape[0], test_x.shape[1], train_y.shape[-1])
    raise KeyError(name)


def _flatten_time_features(x: np.ndarray) -> np.ndarray:
    n, t, f = x.shape
    time = np.arange(t, dtype=np.float32)
    sin = np.sin(2.0 * np.pi * time / max(t, 1))
    cos = np.cos(2.0 * np.pi * time / max(t, 1))
    time_features = np.stack([time / max(t - 1, 1), sin, cos], axis=1)
    tiled_time = np.repeat(time_features[None, :, :], n, axis=0)
    return np.concatenate([x, tiled_time], axis=-1).reshape(n * t, f + 3)


def train_torch_temporal_models(
    cache_manifest: pd.DataFrame,
    run_root: Path,
    *,
    model_names: list[str] | None = None,
    epochs: int = 1,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    device: str | None = None,
    max_train_sequences_per_epoch: int | None = None,
    max_eval_sequences: int | None = None,
    progress_every: int = 25,
    checkpoint_every_epochs: int | None = 5,
    resume_from_checkpoint: bool = True,
    use_progress_bar: bool = True,
    run_state_path: str | Path | None = None,
    safety_loss_weight: float = 0.35,
    false_safe_loss_weight: float = 3.0,
    thermal_underprediction_weight: float = 0.35,
    validation_false_safe_weight: float = 2.5,
    validation_violation_recall_weight: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    import torch
    import torch.nn.functional as F

    run_root = Path(run_root)
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_names = model_names or [
        "mlp_flattened_sequence",
        "gru_seq2seq",
        "lstm_seq2seq",
        "temporal_cnn_tcn",
        "gconv_gru_tgcn",
        "circuit_resistance_pfnet",
        "resistance_attention_pfnet",
        "edge_temporal_pfnet",
    ]
    split_frames = split_cache_manifest(cache_manifest)
    train_rows = split_frames["train"]
    validation_rows = split_frames["validation"] if not split_frames["validation"].empty else split_frames["calibration"]
    test_rows = split_frames["test"] if not split_frames["test"].empty else split_frames["calibration"]
    if max_eval_sequences is not None:
        validation_rows = _limit_rows(validation_rows, int(max_eval_sequences), seed=20260527)
        test_rows = _limit_rows(test_rows, int(max_eval_sequences), seed=20260528)
    if train_rows.empty or validation_rows.empty or test_rows.empty:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "torch_temporal_training", "reason": "empty required split"}]
    sample = load_sequence(train_rows.iloc[0]["cache_path"])
    input_dim = int(sample["injection_summary"].shape[-1])
    node_dim = int(sample["x"].shape[-1])
    edge_dim = int(sample["edge_attr"].shape[-1])
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    skipped: list[dict[str, Any]] = []
    write_temporal_run_state(
        run_state_path,
        {
            "status": "active",
            "stage": "torch_temporal_training",
            "run_root": str(run_root),
            "checkpoint_dir": str(checkpoint_dir),
            "model_names": model_names,
            "epochs": int(epochs),
            "max_train_sequences_per_epoch": max_train_sequences_per_epoch,
            "max_eval_sequences": max_eval_sequences,
            "resume_from_checkpoint": bool(resume_from_checkpoint),
            "safety_loss_weight": float(safety_loss_weight),
            "false_safe_loss_weight": float(false_safe_loss_weight),
            "thermal_underprediction_weight": float(thermal_underprediction_weight),
            "validation_false_safe_weight": float(validation_false_safe_weight),
            "validation_violation_recall_weight": float(validation_violation_recall_weight),
        },
    )
    for name in model_names:
        try:
            model = torch_model_factory(name, input_dim=input_dim, node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim).to(device_obj)
        except Exception as exc:
            skipped.append({"section": name, "reason": f"model_init:{type(exc).__name__}: {str(exc)[:300]}"})
            continue
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        history: list[dict[str, float]] = []
        best_state = None
        best_score = float("inf")
        model_parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
        start_epoch = 1
        checkpoint_every = int(checkpoint_every_epochs or 0)
        resume_path = _latest_temporal_checkpoint(checkpoint_dir, name) if resume_from_checkpoint else None
        if resume_path is not None:
            try:
                checkpoint = _load_temporal_checkpoint(resume_path, model, optimizer, device_obj)
                start_epoch = int(checkpoint.get("epoch", 0)) + 1
                history = list(checkpoint.get("history", []))
                best_score = float(checkpoint.get("best_score", best_score))
                print(f"[{name}] resumed from {resume_path.name} at epoch {start_epoch}/{epochs}")
            except Exception as exc:
                skipped.append({"section": name, "reason": f"resume:{type(exc).__name__}: {str(exc)[:300]}"})
        try:
            write_temporal_run_state(
                run_state_path,
                {
                    "status": "active",
                    "stage": "model_training_started",
                    "run_root": str(run_root),
                    "checkpoint_dir": str(checkpoint_dir),
                    "model_name": name,
                    "epochs": int(epochs),
                    "start_epoch": int(start_epoch),
                    "resume_checkpoint": str(resume_path) if resume_path else None,
                    "resume_from_checkpoint": bool(resume_path),
                },
            )
            model_started = time.time()
            total_epochs = int(epochs)
            epoch_size_hint = min(len(train_rows), int(max_train_sequences_per_epoch)) if max_train_sequences_per_epoch else len(train_rows)
            remaining_epochs = max(total_epochs - start_epoch + 1, 0)
            progress = _progress_bar(
                enabled=use_progress_bar,
                total=max(remaining_epochs * max(epoch_size_hint, 1), 0),
                desc=f"{name} train",
                unit="seq",
            )
            progress_enabled = use_progress_bar and not isinstance(progress, _NullProgress)
            print(
                f"[{name}] training start: train_rows={len(train_rows)}, "
                f"max_train_per_epoch={max_train_sequences_per_epoch or 'all'}, "
                f"validation_rows={len(validation_rows)}, test_rows={len(test_rows)}, "
                f"epochs={epochs}, start_epoch={start_epoch}, checkpoint_every={checkpoint_every or 'off'}, "
                f"resume={bool(resume_path)}, device={device_obj}"
            )
            completed_steps = 0
            last_epoch = max(start_epoch - 1, 0)
            for epoch in range(start_epoch, total_epochs + 1):
                last_epoch = epoch
                model.train()
                losses: list[float] = []
                epoch_rows = _limit_rows(train_rows, int(max_train_sequences_per_epoch), seed=20260527 + epoch) if max_train_sequences_per_epoch else train_rows
                epoch_records = epoch_rows.to_dict(orient="records")
                epoch_started = time.time()
                for row_idx, row in enumerate(epoch_records, start=1):
                    batch = _sequence_to_device(load_sequence(row["cache_path"]), device_obj)
                    optimizer.zero_grad(set_to_none=True)
                    out = model(batch)
                    loss = _temporal_loss(
                        out,
                        batch,
                        F,
                        safety_loss_weight=safety_loss_weight,
                        false_safe_loss_weight=false_safe_loss_weight,
                        thermal_underprediction_weight=thermal_underprediction_weight,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                    completed_steps += 1
                    running_loss = float(np.mean(losses)) if losses else float("nan")
                    if progress_enabled:
                        progress.set_postfix(
                            {
                                "epoch": f"{epoch}/{epochs}",
                                "loss": f"{running_loss:.4f}",
                                "epoch_eta": _format_seconds(_eta_seconds(row_idx, len(epoch_records), epoch_started)),
                                "model_eta": _format_seconds(
                                    _eta_seconds(completed_steps, max(remaining_epochs * max(epoch_size_hint, 1), completed_steps), model_started)
                                ),
                            }
                        )
                        progress.update(1)
                    elif progress_every and (row_idx % int(progress_every) == 0 or row_idx == len(epoch_records)):
                        print(_eta_message(f"[{name}] epoch {epoch}/{epochs}", row_idx, len(epoch_records), epoch_started))
                val_metrics, _val_predictions = evaluate_torch_temporal_model(model, validation_rows, device_obj)
                val_score = _temporal_validation_score(
                    val_metrics,
                    false_safe_weight=validation_false_safe_weight,
                    violation_recall_weight=validation_violation_recall_weight,
                )
                epoch_seconds = float(time.time() - epoch_started)
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(np.mean(losses)) if losses else np.nan,
                        "validation_selection_score": float(val_score),
                        "epoch_seconds": epoch_seconds,
                        "model_parameter_count": model_parameter_count,
                        **val_metrics,
                    }
                )
                pd.DataFrame(history).to_csv(run_root / f"{name}_history.csv", index=False)
                epoch_summary = (
                    f"[{name}] epoch {epoch}/{epochs} done: "
                    f"loss={history[-1]['train_loss']:.4f}, "
                    f"val_v_min_mae={val_metrics.get('graph_v_min_pu_mae', float('nan')):.6f}, "
                    f"val_false_safe={val_metrics.get('false_safe_rate', float('nan')):.6f}, "
                    f"val_score={val_score:.6f}, "
                    f"elapsed={((time.time() - model_started) / 60):.1f} min"
                )
                if progress_enabled:
                    progress.set_postfix(
                        {
                            "epoch": f"{epoch}/{epochs}",
                            "loss": f"{history[-1]['train_loss']:.4f}",
                            "val_vmin_mae": f"{val_metrics.get('graph_v_min_pu_mae', float('nan')):.6f}",
                        }
                    )
                else:
                    print(epoch_summary)
                if val_score < best_score:
                    best_score = val_score
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    _save_temporal_checkpoint(
                        checkpoint_dir / f"{name}_best.pt",
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        model_name=name,
                        best_score=best_score,
                        history=history,
                        sample=sample,
                        input_dim=input_dim,
                        node_dim=node_dim,
                        edge_dim=edge_dim,
                    )
                if checkpoint_every > 0 and (epoch % checkpoint_every == 0 or epoch == total_epochs):
                    checkpoint_path = checkpoint_dir / f"{name}_epoch_{epoch:04d}.pt"
                    _save_temporal_checkpoint(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        model_name=name,
                        best_score=best_score,
                        history=history,
                        sample=sample,
                        input_dim=input_dim,
                        node_dim=node_dim,
                        edge_dim=edge_dim,
                    )
                    _save_temporal_checkpoint(
                        checkpoint_dir / f"{name}_latest.pt",
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        model_name=name,
                        best_score=best_score,
                        history=history,
                        sample=sample,
                        input_dim=input_dim,
                        node_dim=node_dim,
                        edge_dim=edge_dim,
                    )
                    write_json(
                        run_root / f"{name}_checkpoint_status.json",
                        {
                            "model_name": name,
                            "latest_epoch": epoch,
                            "checkpoint_every_epochs": checkpoint_every,
                            "latest_checkpoint": str(checkpoint_dir / f"{name}_latest.pt"),
                            "last_numbered_checkpoint": str(checkpoint_path),
                            "best_score": best_score,
                            "history_rows": len(history),
                        },
                    )
                    write_temporal_run_state(
                        run_state_path,
                        {
                            "status": "active",
                            "stage": "checkpoint_saved",
                            "run_root": str(run_root),
                            "checkpoint_dir": str(checkpoint_dir),
                            "model_name": name,
                            "latest_epoch": int(epoch),
                            "epochs": int(epochs),
                            "latest_checkpoint": str(checkpoint_dir / f"{name}_latest.pt"),
                            "last_numbered_checkpoint": str(checkpoint_path),
                            "best_score": float(best_score),
                            "history_rows": len(history),
                        },
                    )
            progress.close()
            if best_state is not None:
                model.load_state_dict(best_state)
            elif (checkpoint_dir / f"{name}_best.pt").exists():
                _load_temporal_checkpoint(checkpoint_dir / f"{name}_best.pt", model, optimizer=None, device=device_obj)
            test_metrics, test_predictions = evaluate_torch_temporal_model(model, test_rows, device_obj)
            test_metrics["model_name"] = name
            test_metrics["family"] = "temporal_torch"
            test_metrics["model_parameter_count"] = model_parameter_count
            test_metrics["validation_selection_score"] = float(best_score)
            test_metrics["safety_loss_weight"] = float(safety_loss_weight)
            test_metrics["false_safe_loss_weight"] = float(false_safe_loss_weight)
            test_metrics["thermal_underprediction_weight"] = float(thermal_underprediction_weight)
            metrics_rows.append(test_metrics)
            test_predictions["model_name"] = name
            prediction_frames.append(test_predictions)
            pd.DataFrame(history).to_csv(run_root / f"{name}_history.csv", index=False)
            print(f"[{name}] finished in {(time.time() - model_started) / 60:.1f} min")
            write_temporal_run_state(
                run_state_path,
                {
                    "status": "active",
                    "stage": "model_finished",
                    "run_root": str(run_root),
                    "checkpoint_dir": str(checkpoint_dir),
                    "model_name": name,
                    "latest_epoch": int(last_epoch),
                    "epochs": int(epochs),
                    "best_score": float(best_score),
                    "history_rows": len(history),
                },
            )
        except KeyboardInterrupt:
            if "progress" in locals():
                progress.close()
            interrupt_epoch = int(locals().get("last_epoch", max(start_epoch - 1, 0)))
            _save_temporal_checkpoint(
                checkpoint_dir / f"{name}_interrupted_epoch_{interrupt_epoch:04d}.pt",
                model=model,
                optimizer=optimizer,
                epoch=interrupt_epoch,
                model_name=name,
                best_score=best_score,
                history=history,
                sample=sample,
                input_dim=input_dim,
                node_dim=node_dim,
                edge_dim=edge_dim,
            )
            _save_temporal_checkpoint(
                checkpoint_dir / f"{name}_latest.pt",
                model=model,
                optimizer=optimizer,
                epoch=interrupt_epoch,
                model_name=name,
                best_score=best_score,
                history=history,
                sample=sample,
                input_dim=input_dim,
                node_dim=node_dim,
                edge_dim=edge_dim,
            )
            write_temporal_run_state(
                run_state_path,
                {
                    "status": "interrupted",
                    "stage": "keyboard_interrupt_checkpoint_saved",
                    "run_root": str(run_root),
                    "checkpoint_dir": str(checkpoint_dir),
                    "model_name": name,
                    "latest_epoch": int(interrupt_epoch),
                    "epochs": int(epochs),
                    "latest_checkpoint": str(checkpoint_dir / f"{name}_latest.pt"),
                    "interrupted_checkpoint": str(checkpoint_dir / f"{name}_interrupted_epoch_{interrupt_epoch:04d}.pt"),
                    "best_score": float(best_score),
                    "history_rows": len(history),
                },
            )
            raise
        except Exception as exc:
            if "progress" in locals():
                progress.close()
            skipped.append({"section": name, "reason": f"training:{type(exc).__name__}: {str(exc)[:300]}"})
            write_temporal_run_state(
                run_state_path,
                {
                    "status": "error",
                    "stage": "model_training_error",
                    "run_root": str(run_root),
                    "checkpoint_dir": str(checkpoint_dir),
                    "model_name": name,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                    "skipped_count": len(skipped),
                },
            )
    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    metrics_df.to_csv(run_root / "temporal_torch_model_metrics.csv", index=False)
    predictions_df.to_csv(run_root / "temporal_torch_model_predictions.csv", index=False)
    write_temporal_run_state(
        run_state_path,
        {
            "status": "complete" if not skipped else "complete_with_skips",
            "stage": "torch_temporal_training_complete",
            "run_root": str(run_root),
            "checkpoint_dir": str(checkpoint_dir),
            "metrics_rows": int(len(metrics_df)),
            "prediction_rows": int(len(predictions_df)),
            "skipped": skipped,
        },
    )
    return metrics_df, predictions_df, skipped


def _limit_rows(rows: pd.DataFrame, count: int, *, seed: int) -> pd.DataFrame:
    if count <= 0 or len(rows) <= count:
        return rows.copy()
    return rows.sample(n=count, random_state=seed).sort_index().copy()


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


def _eta_seconds(done: int, total: int, started: float) -> float:
    elapsed = max(time.time() - started, 1e-9)
    rate = max(float(done), 0.0) / elapsed
    return max(float(total - done), 0.0) / max(rate, 1e-9)


def _format_seconds(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(float(seconds)):
        return "unknown"
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f}s"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.1f}m"
    return f"{minutes / 60.0:.1f}h"


class _NullProgress:
    def update(self, _value: int = 1) -> None:
        return None

    def set_postfix(self, _values: dict[str, Any] | None = None, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _progress_bar(*, enabled: bool, total: int, desc: str, unit: str) -> Any:
    if not enabled:
        return _NullProgress()
    try:
        from tqdm.auto import tqdm

        return tqdm(total=int(total), desc=desc, unit=unit, dynamic_ncols=True, leave=True)
    except Exception:
        return _NullProgress()


def _latest_temporal_checkpoint(checkpoint_dir: Path, model_name: str) -> Path | None:
    latest = checkpoint_dir / f"{model_name}_latest.pt"
    if latest.exists():
        return latest
    candidates = sorted(checkpoint_dir.glob(f"{model_name}_epoch_*.pt"))
    return candidates[-1] if candidates else None


def _torch_load_checkpoint(path: Path, device: Any) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _load_temporal_checkpoint(path: Path, model: Any, optimizer: Any | None, device: Any) -> dict[str, Any]:
    checkpoint = _torch_load_checkpoint(path, device)
    model.load_state_dict(checkpoint["state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def _save_temporal_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any,
    epoch: int,
    model_name: str,
    best_score: float,
    history: list[dict[str, Any]],
    sample: dict[str, Any],
    input_dim: int,
    node_dim: int,
    edge_dim: int,
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_version": "temporal_torch_v2_resumable",
            "model_name": model_name,
            "epoch": int(epoch),
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "best_score": float(best_score),
            "history": history,
            "node_feature_columns": sample.get("node_feature_columns", []),
            "edge_feature_columns": sample.get("edge_feature_columns", []),
            "input_dim": int(input_dim),
            "node_dim": int(node_dim),
            "edge_dim": int(edge_dim),
            "saved_at_unix": time.time(),
        },
        path,
    )


def _sequence_to_device(sample: dict[str, Any], device: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"record": sample.get("record", {})}
    for key in ("x", "y_node", "y_edge", "y_graph", "y_class", "injection_summary"):
        out[key] = sample[key].unsqueeze(0).to(device)
    out["edge_index"] = sample["edge_index"].to(device)
    out["edge_attr"] = sample["edge_attr"].to(device)
    return out


def _temporal_validation_score(
    metrics: dict[str, float],
    *,
    false_safe_weight: float,
    violation_recall_weight: float,
) -> float:
    """Lower is better; checkpoint selection is safety-first."""

    def value(key: str, default: float) -> float:
        try:
            result = float(metrics.get(key, default))
        except Exception:
            return default
        return result if np.isfinite(result) else default

    voltage_mae = value("graph_v_min_pu_mae", 999.0)
    line_mae = value("graph_max_line_loading_percent_mae", 999.0) / 100.0
    trafo_mae = value("graph_max_trafo_loading_percent_mae", 999.0) / 100.0
    stress_mae = value("graph_stress_score_mae", 0.0) / 100.0
    false_safe = value("false_safe_rate", 1.0)
    missed_violation = 1.0 - value("violation_recall", 0.0)
    near_gap = max(0.0, 0.90 - value("near_f1", 0.0))
    return float(
        voltage_mae
        + line_mae
        + trafo_mae
        + stress_mae
        + float(false_safe_weight) * false_safe
        + float(violation_recall_weight) * missed_violation
        + 0.25 * near_gap
    )


def _temporal_loss(
    out: dict[str, Any],
    batch: dict[str, Any],
    F: Any,
    *,
    safety_loss_weight: float = 0.35,
    false_safe_loss_weight: float = 3.0,
    thermal_underprediction_weight: float = 0.35,
):
    pred_graph = out["graph"]
    true_graph = batch["y_graph"]
    graph_error = F.smooth_l1_loss(pred_graph, true_graph, reduction="none")
    graph_loss = graph_error.mean()
    if true_graph.shape[-1] >= 3 and pred_graph.shape[-1] >= 3:
        near_mask = (
            (true_graph[..., 0] < 0.97)
            | (true_graph[..., 1] >= 80.0)
            | (true_graph[..., 2] >= 80.0)
        )
        violation_mask = (
            (true_graph[..., 0] < 0.95)
            | (true_graph[..., 1] >= 100.0)
            | (true_graph[..., 2] >= 100.0)
        )
        graph_weights = (
            1.0
            + float(safety_loss_weight) * near_mask.to(dtype=graph_error.dtype).unsqueeze(-1)
            + float(safety_loss_weight) * 2.0 * violation_mask.to(dtype=graph_error.dtype).unsqueeze(-1)
        )
        graph_loss = (graph_error * graph_weights).mean()
        unsafe_mask = near_mask | violation_mask
        if bool(unsafe_mask.any().detach().cpu().item()):
            safe_margin = (
                F.relu(pred_graph[..., 0] - 0.97)
                + F.relu(80.0 - pred_graph[..., 1]) / 80.0
                + F.relu(80.0 - pred_graph[..., 2]) / 80.0
            )
            graph_loss = graph_loss + float(false_safe_loss_weight) * safe_margin[unsafe_mask].mean()
            thermal_under = F.relu(true_graph[..., 1:3] - pred_graph[..., 1:3])
            thermal_mask = unsafe_mask.unsqueeze(-1).expand_as(thermal_under)
            graph_loss = graph_loss + float(thermal_underprediction_weight) * thermal_under[thermal_mask].mean()
        if bool(violation_mask.any().detach().cpu().item()):
            violation_safe_margin = (
                F.relu(pred_graph[..., 0] - 0.95)
                + F.relu(100.0 - pred_graph[..., 1]) / 100.0
                + F.relu(100.0 - pred_graph[..., 2]) / 100.0
            )
            graph_loss = graph_loss + float(false_safe_loss_weight) * violation_safe_margin[violation_mask].mean()

    loss = graph_loss
    if "node" in out:
        loss = loss + 0.25 * F.smooth_l1_loss(out["node"], batch["y_node"])
    if "edge" in out:
        loss = loss + 0.05 * F.smooth_l1_loss(torch_log1p(out["edge"]), torch_log1p(batch["y_edge"]))
    return loss


def torch_log1p(tensor: Any) -> Any:
    import torch

    return torch.log1p(tensor.clamp_min(0.0))


def evaluate_torch_temporal_model(model: Any, rows: pd.DataFrame, device: Any) -> tuple[dict[str, float], pd.DataFrame]:
    import torch

    model.eval()
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for row in rows.to_dict(orient="records"):
            batch = _sequence_to_device(load_sequence(row["cache_path"]), device)
            out = model(batch)
            y_true_parts.append(batch["y_graph"].detach().cpu().numpy().squeeze(0))
            y_pred_parts.append(out["graph"].detach().cpu().numpy().squeeze(0))
            records.append(dict(row))
    y_true = np.stack(y_true_parts, axis=0) if y_true_parts else np.empty((0, 0, 0))
    y_pred = np.stack(y_pred_parts, axis=0) if y_pred_parts else np.empty((0, 0, 0))
    metrics = temporal_graph_metrics(y_true, y_pred)
    metrics.update(horizon_metrics(y_true, y_pred))
    return metrics, prediction_rows_from_sequences(records, y_true, y_pred)


def write_model_output_manifest(run_root: Path, metrics: pd.DataFrame, skipped: list[dict[str, Any]]) -> dict[str, Any]:
    run_root = Path(run_root)
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_files = sorted(checkpoint_dir.glob("*.pt")) if checkpoint_dir.exists() else []
    manifest = {
        "run_root": str(run_root),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_files": [str(path) for path in checkpoint_files],
        "checkpoint_count": len(checkpoint_files),
        "metrics_rows": int(len(metrics)),
        "skipped": skipped,
        "research_model_count": len(MODEL_RESEARCH_TABLE),
    }
    write_json(run_root / "model_output_manifest.json", manifest)
    lines = [
        "# Temporal PF/OPF Model Output Manifest",
        "",
        f"- Run root: `{run_root}`",
        f"- Checkpoint count: `{len(checkpoint_files)}`",
        f"- Metrics rows: `{len(metrics)}`",
        "",
        "Checkpoints:",
    ]
    lines.extend(f"- `{path}`" for path in checkpoint_files) if checkpoint_files else lines.append("- none")
    if skipped:
        lines.extend(["", "Skipped sections:"])
        lines.extend(f"- `{row.get('section')}`: {row.get('reason')}" for row in skipped)
    (run_root / "model_output_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest
