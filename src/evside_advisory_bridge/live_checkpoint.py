from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from .contracts import RecommendationRequest


class MaskablePPOCheckpointAdapter:
    """CPU inference for the packaged 73-action MaskablePPO actor network."""

    GLOBAL_FEATURE_COUNT = 10
    ACTION_FEATURE_COUNT = 30

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        action_catalog_path: Path,
        feature_stats_path: Path,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.action_catalog_path = Path(action_catalog_path)
        self.feature_stats_path = Path(feature_stats_path)
        self._actions: pd.DataFrame | None = None
        self._feature_stats: dict[str, Any] | None = None
        self._state: dict[str, Any] | None = None
        self._load_error: str | None = None
        self._checkpoint_hash: str | None = None

    @property
    def configured(self) -> bool:
        return (
            self.checkpoint_path.is_file()
            and self.action_catalog_path.is_file()
            and self.feature_stats_path.is_file()
        )

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def status(self) -> dict[str, Any]:
        ready = self._load() if self.configured else False
        return {
            "configured": self.configured,
            "ready": ready,
            "loaded": self._state is not None,
            "load_error": self._load_error,
            "checkpoint_hash": self.checkpoint_hash() if self.configured else None,
            "checkpoint_artifact": self.checkpoint_path.name,
            "action_catalog_artifact": self.action_catalog_path.name,
            "feature_stats_artifact": self.feature_stats_path.name,
        }

    def checkpoint_hash(self) -> str:
        if self._checkpoint_hash is None:
            self._checkpoint_hash = f"sha256:{hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()}"
        return self._checkpoint_hash

    def score_actions(
        self,
        request: RecommendationRequest,
        mappings: pd.DataFrame,
        replay: pd.DataFrame,
    ) -> dict[str, Any] | None:
        if not self._load():
            return None
        actions = self._action_rows()
        action_ids = actions["station_id"].astype(str).tolist()
        action_index = {action_id: index for index, action_id in enumerate(action_ids)}
        candidate_by_action: dict[str, Any] = {}
        for station in request.candidate_stations:
            mapping = _mapping_for_dashboard_station(mappings, station.station_id, station.area_id)
            if mapping is None:
                continue
            action_id = _text(mapping.get("evside_action_id"))
            if action_id in action_index:
                candidate_by_action[action_id] = station

        mask = [False] * len(action_ids)
        for action_id, station in candidate_by_action.items():
            advisory = request.advisory_by_station.get(station.station_id)
            mask[action_index[action_id]] = bool(
                station.available and str(advisory.verdict if advisory else "").upper() != "REJECT"
            )
        if not any(mask):
            self._load_error = "no_live_mapped_action_available"
            return None

        try:
            observation = self._build_observation(
                request=request,
                actions=actions,
                action_mask=mask,
                replay=replay,
                candidate_by_action=candidate_by_action,
            )
            probabilities = self._actor_probabilities(observation, mask)
        except Exception as exc:
            self._load_error = f"live_prediction_failed: {type(exc).__name__}: {exc}"
            return None
        scores = {
            action_id: float(probabilities[index])
            for index, action_id in enumerate(action_ids)
            if mask[index]
        }
        selected_action_id = max(scores, key=lambda action_id: (scores[action_id], action_id))
        return {
            "scores": scores,
            "selected_action_id": selected_action_id,
            "checkpoint_hash": self.checkpoint_hash(),
            "observation_width": len(observation),
            "action_count": len(action_ids),
        }

    def _load(self) -> bool:
        if self._state is not None:
            return True
        if not self.configured:
            self._load_error = "live_checkpoint_artifacts_missing"
            return False
        try:
            import torch

            with zipfile.ZipFile(self.checkpoint_path) as archive:
                state = torch.load(
                    io.BytesIO(archive.read("policy.pth")),
                    map_location="cpu",
                    weights_only=True,
                )
            expected_width = self.GLOBAL_FEATURE_COUNT + len(self._action_rows()) * self.ACTION_FEATURE_COUNT
            if tuple(state["mlp_extractor.policy_net.0.weight"].shape) != (64, expected_width):
                raise ValueError("checkpoint_observation_width_mismatch")
            if tuple(state["action_net.weight"].shape) != (len(self._action_rows()), 64):
                raise ValueError("checkpoint_action_count_mismatch")
            self._state = state
            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    def _actor_probabilities(self, observation: list[float], mask: list[bool]) -> list[float]:
        import torch
        import torch.nn.functional as functional

        assert self._state is not None
        state = self._state
        value = torch.as_tensor(observation, dtype=torch.float32)
        value = torch.tanh(
            functional.linear(
                value,
                state["mlp_extractor.policy_net.0.weight"],
                state["mlp_extractor.policy_net.0.bias"],
            )
        )
        value = torch.tanh(
            functional.linear(
                value,
                state["mlp_extractor.policy_net.2.weight"],
                state["mlp_extractor.policy_net.2.bias"],
            )
        )
        logits = functional.linear(value, state["action_net.weight"], state["action_net.bias"])
        valid = torch.as_tensor(mask, dtype=torch.bool)
        logits = logits.masked_fill(~valid, -1e8)
        return torch.softmax(logits, dim=0).detach().cpu().tolist()

    def _action_rows(self) -> pd.DataFrame:
        if self._actions is None:
            self._actions = pd.read_parquet(self.action_catalog_path).reset_index(drop=True)
        return self._actions

    def _stats(self) -> dict[str, Any]:
        if self._feature_stats is None:
            self._feature_stats = json.loads(self.feature_stats_path.read_text(encoding="utf-8"))
        return self._feature_stats

    def _build_observation(
        self,
        *,
        request: RecommendationRequest,
        actions: pd.DataFrame,
        action_mask: list[bool],
        replay: pd.DataFrame,
        candidate_by_action: dict[str, Any],
    ) -> list[float]:
        stats = self._stats()
        session = request.session_context
        power_scale = max(
            _stats_max(stats, "actions", "charger_kw", 150.0),
            _stats_max(stats, "actions", "public_ev_capacity_kw", 150.0),
            22.0,
        )
        energy_scale = max(_stats_max(stats, "request_priors", "requested_energy_kwh", 80.0), 40.0)
        battery_scale = max(_stats_max(stats, "request_priors", "battery_kwh", 100.0), 40.0)
        slack_scale = max(_stats_max(stats, "request_priors", "slack_minutes", 240.0), 60.0)
        hour = (float(request.time_index) * 0.5) % 24.0
        angle = hour / 24.0 * math.tau
        values: list[float] = [
            math.sin(angle),
            math.cos(angle),
            _clip01(_number(session.get("requested_energy_kwh"), 13.0) / energy_scale),
            _clip01(_number(session.get("slack_minutes"), 150.0) / slack_scale),
            _clip01(_number(session.get("battery_kwh"), 44.33333333) / battery_scale),
            _clip01(_number(session.get("current_soc"), 0.22)),
            _clip01(_number(session.get("target_soc"), 0.53016484)),
            _clip01(_number(session.get("max_ac_kw"), 22.0) / power_scale),
            _clip01(_number(session.get("max_dc_kw"), 50.0) / power_scale),
            1.0,
        ]
        target_area = _target_area(request, candidate_by_action)
        replay_by_action = _best_replay_by_action(replay)
        for index, action in actions.iterrows():
            action_id = str(action["station_id"])
            replay_row = replay_by_action.get(action_id, {})
            candidate = candidate_by_action.get(action_id)
            advisory = (
                request.advisory_by_station.get(candidate.station_id)
                if candidate is not None
                else None
            )
            values.extend(
                [
                    1.0 if str(action.get("secondary_area_id")) == target_area else 0.0,
                    1.0 if action_mask[index] else 0.0,
                    _clip01(_number(action.get("p_base_kw"), 0.0) / power_scale),
                    _clip01(_number(action.get("public_ev_capacity_kw"), 0.0) / power_scale),
                    _clip01(_number(action.get("charger_kw"), 0.0) / power_scale),
                    1.0 if str(action.get("connector_type")).lower() in {"ac", "any"} else 0.0,
                    1.0
                    if str(action.get("connector_type")).lower() in {"dc", "rapid", "ultra_rapid", "any"}
                    else 0.0,
                    *_grid_features(replay_row, advisory, power_scale),
                ]
            )
        expected = self.GLOBAL_FEATURE_COUNT + len(actions) * self.ACTION_FEATURE_COUNT
        if len(values) != expected or not all(math.isfinite(value) for value in values):
            raise ValueError("live_observation_contract_failed")
        return values


def _grid_features(row: dict[str, Any], advisory: Any | None, power_scale: float) -> list[float]:
    verdict = str(advisory.verdict if advisory else row.get("verdict") or "CAUTIOUS").upper()
    risk_class = str(row.get("risk_class") or ("VIOLATION" if verdict == "REJECT" else "NEAR" if verdict == "CAUTIOUS" else "SAFE"))
    stress = _number(advisory.stress_score, 0.0) if advisory is not None else _number(row.get("stress_score"), 0.0)
    return [
        1.0 if advisory is not None or bool(row.get("advisory_available", False)) else 0.0,
        -1.0 if verdict == "REJECT" else 0.0 if verdict == "CAUTIOUS" else 1.0,
        1.0 if risk_class == "VIOLATION" else 0.5 if risk_class == "NEAR" else 0.0,
        _number(row.get("candidate_replay_confidence"), _number(row.get("confidence_score"), 0.0)),
        _physical_truth_code(row.get("physical_truth_level")),
        _label_source_code(row.get("label_source_kind")),
        stress,
        _number(row.get("post_v_min_pu"), _number(row.get("v_min_pu"), 0.0)),
        _number(row.get("delta_v_min_pu"), 0.0),
        _number(
            row.get("post_max_line_loading_percent"),
            _number(row.get("max_line_loading_percent"), 0.0),
        )
        / 100.0,
        _number(row.get("delta_max_line_loading_percent"), 0.0) / 100.0,
        _number(
            row.get("post_max_trafo_loading_percent"),
            _number(row.get("max_trafo_loading_percent"), 0.0),
        )
        / 100.0,
        _number(row.get("delta_max_trafo_loading_percent"), 0.0) / 100.0,
        _number(row.get("voltage_violation_count"), 0.0),
        _number(row.get("line_overload_count"), 0.0),
        _number(row.get("trafo_overload_count"), 0.0),
        _number(row.get("bottleneck_margin_percent"), 0.0) / 100.0,
        _number(row.get("max_allowed_kw"), 0.0) / power_scale,
        _number(row.get("curtailment_required_kw"), 0.0) / power_scale,
        1.0 if bool(row.get("opf_feasible", False)) else 0.0,
        _number(row.get("opf_curtailment_kwh"), 0.0) / 100.0,
        1.0 if bool(row.get("ood_flag", False)) else 0.0,
        1.0 if bool(row.get("uq_flag", False)) else 0.0,
    ]


def _best_replay_by_action(replay: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if replay.empty or "station_id" not in replay:
        return {}
    frame = replay.copy()
    if "confidence_score" in frame:
        frame["_score"] = pd.to_numeric(frame["confidence_score"], errors="coerce").fillna(-1.0)
        frame = frame.sort_values("_score", ascending=False, kind="stable")
    return {
        str(row["station_id"]): row
        for row in frame.drop_duplicates("station_id", keep="first").to_dict(orient="records")
    }


def _mapping_for_dashboard_station(
    mappings: pd.DataFrame,
    station_id: str,
    area_id: str | None,
) -> dict[str, Any] | None:
    if mappings.empty:
        return None
    rows = mappings[mappings["dashboard_station_id"].astype(str).eq(str(station_id))]
    if area_id and "area_id" in rows:
        scoped = rows[rows["area_id"].astype(str).eq(str(area_id))]
        if not scoped.empty:
            rows = scoped
    if len(rows) != 1:
        return None
    return rows.iloc[0].to_dict()


def _target_area(request: RecommendationRequest, candidate_by_action: dict[str, Any]) -> str:
    configured = request.driver_context.get("area_id")
    if configured:
        return str(configured)
    for candidate in candidate_by_action.values():
        if candidate.area_id:
            return str(candidate.area_id)
    return ""


def _physical_truth_code(value: Any) -> float:
    return {
        "exact_candidate_pf": 1.0,
        "node_pf": 0.8,
        "area_pf": 0.55,
        "opf_proxy": 0.45,
        "adapter_proxy": -0.5,
    }.get(str(value or "").strip().lower(), 0.0)


def _label_source_code(value: Any) -> float:
    return {
        "exact_candidate": 1.0,
        "node_sensitivity": 0.75,
        "area_reuse": 0.45,
        "generated_pf_opf": 0.9,
        "adapter_proxy": -0.5,
        "unavailable": -1.0,
    }.get(str(value or "").strip().lower(), 0.0)


def _stats_max(stats: dict[str, Any], group: str, column: str, default: float) -> float:
    try:
        return max(_number(stats[group][column]["max"], default), default)
    except (KeyError, TypeError):
        return default


def _number(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _clip01(value: float) -> float:
    return min(max(value, 0.0), 1.0) if math.isfinite(value) else 0.0


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None
