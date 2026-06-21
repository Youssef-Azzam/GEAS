from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from .contracts import (
    RecommendationCandidate,
    RecommendationRequest,
    RecommendationResponse,
)


class RecommendationService:
    """Normalizes EV-side replay/portable evidence into a dashboard contract."""

    def __init__(
        self,
        *,
        crosswalk_path: Path,
        replay_path: Path,
        live_adapter: Any | None = None,
        portable_manifest_path: Path | None = None,
    ) -> None:
        self.crosswalk_path = Path(crosswalk_path)
        self.replay_path = Path(replay_path)
        self.live_adapter = live_adapter
        self.portable_manifest_path = None if portable_manifest_path is None else Path(portable_manifest_path)
        self._crosswalk: pd.DataFrame | None = None
        self._replay: pd.DataFrame | None = None
        self._source_artifact_metadata: dict[str, str] | None = None

    def recommend(self, request: RecommendationRequest | dict[str, Any]) -> RecommendationResponse:
        payload = request if isinstance(request, RecommendationRequest) else RecommendationRequest.model_validate(request)
        mappings = self._crosswalk_rows()
        replay = self._replay_rows()
        live_result = (
            self.live_adapter.score_actions(payload, mappings, replay)
            if self.live_adapter is not None
            else None
        )
        live_scores = live_result.get("scores", {}) if live_result is not None else {}
        mode = "live" if live_result is not None else "replay" if not replay.empty else "portable"
        candidates: list[RecommendationCandidate] = []

        for station in payload.candidate_stations:
            mapping = _mapping_for_station(mappings, station.station_id, station.area_id)
            advisory = payload.advisory_by_station.get(station.station_id)
            mask_reasons: list[str] = []
            if not station.available:
                mask_reasons.append("candidate_unavailable")
            if mapping is None:
                mask_reasons.append("station_action_mapping_missing")
            if str(advisory.verdict if advisory else "").upper() == "REJECT":
                mask_reasons.append("grid_advisory_reject")

            action_id = None if mapping is None else _text(mapping.get("evside_action_id"))
            replay_row = _replay_for_action(replay, action_id, station.area_id)
            if live_result is not None and mapping is not None:
                rl_score = _number(live_scores.get(action_id))
            else:
                rl_score = _number(replay_row.get("confidence_score")) if replay_row is not None else None
            grid_risk = _number(advisory.stress_score) if advisory is not None else (
                _number(replay_row.get("stress_score")) if replay_row is not None else None
            )
            combined_score = None
            if rl_score is not None:
                combined_score = rl_score - 0.5 * (grid_risk or 0.0)
            candidates.append(
                RecommendationCandidate(
                    dashboard_station_id=station.station_id,
                    evside_action_id=action_id,
                    area_id=station.area_id or (None if mapping is None else _text(mapping.get("area_id"))),
                    rank=1,
                    rl_score=rl_score,
                    grid_risk_contribution=grid_risk,
                    combined_score=combined_score,
                    action_available=not mask_reasons,
                    mask_reasons=mask_reasons,
                    mapping_confidence=None if mapping is None else _number(mapping.get("confidence")),
                    mapping_status=None if mapping is None else _text(mapping.get("join_status")),
                    recommendation_source=mode,
                    advisory_verdict=advisory.verdict if advisory is not None else (
                        _text(replay_row.get("verdict")) if replay_row is not None else None
                    ),
                    advisory_source=advisory.source if advisory is not None else (
                        _text(replay_row.get("evaluation_mode_used")) if replay_row is not None else None
                    ),
                    advisory_audit_id=advisory.audit_id if advisory is not None else None,
                )
            )

        candidates.sort(
            key=lambda item: (
                not item.action_available,
                -(item.combined_score if item.combined_score is not None else -1e12),
                item.dashboard_station_id,
            )
        )
        candidates = [item.model_copy(update={"rank": index + 1}) for index, item in enumerate(candidates)]
        selected = next((item.dashboard_station_id for item in candidates if item.action_available), None)
        if mode == "live":
            message = "Live EV-side recommendation adapter returned ranked station actions."
        elif mode == "replay":
            message = "Recommendation uses EV-side replay evidence with DigitalTwin grid risk attached separately."
        else:
            message = "Portable context pending live integration; no live RL inference was executed."
        return RecommendationResponse(
            request_id=payload.request_id,
            mode=mode,
            selected_station_id=selected,
            candidates=candidates,
            source_artifacts={
                **self._artifact_metadata(),
                **(
                    {"live_checkpoint": self.live_adapter.checkpoint_path.name}
                    if self.live_adapter is not None
                    else {}
                ),
                **(
                    {"live_checkpoint_hash": str(live_result["checkpoint_hash"])}
                    if live_result is not None
                    else {}
                ),
            },
            message=message,
        )

    def _artifact_metadata(self) -> dict[str, str]:
        if self._source_artifact_metadata is None:
            self._source_artifact_metadata = {
                "crosswalk": self.crosswalk_path.name,
                "crosswalk_hash": _file_hash(self.crosswalk_path),
                "replay": self.replay_path.name,
                "replay_hash": _file_hash(self.replay_path),
                **(
                    {
                        "portable_manifest": self.portable_manifest_path.name,
                        "portable_manifest_hash": _file_hash(self.portable_manifest_path),
                    }
                    if self.portable_manifest_path is not None
                    else {}
                ),
            }
        return dict(self._source_artifact_metadata)

    def status(self) -> dict[str, Any]:
        replay_available = self.replay_path.exists()
        live_status = self.live_adapter.status() if self.live_adapter is not None else None
        live_configured = bool(live_status and live_status.get("ready"))
        return {
            "status": "ok",
            "service": "evside_advisory_bridge",
            "mode": "live" if live_configured else "replay" if replay_available else "portable",
            "crosswalk_available": self.crosswalk_path.exists(),
            "replay_available": replay_available,
            "portable_manifest_available": bool(
                self.portable_manifest_path and self.portable_manifest_path.exists()
            ),
            "live_checkpoint": live_status,
            "truth_boundary": "EV-side ranks stations; DigitalTwin owns PF/OPF and grid advisory truth.",
        }

    def _crosswalk_rows(self) -> pd.DataFrame:
        if self._crosswalk is None:
            self._crosswalk = (
                pd.read_csv(self.crosswalk_path, dtype=str)
                if self.crosswalk_path.exists()
                else pd.DataFrame()
            )
        return self._crosswalk

    def _replay_rows(self) -> pd.DataFrame:
        if self._replay is None:
            if not self.replay_path.exists():
                self._replay = pd.DataFrame()
            else:
                columns = [
                    "station_id",
                    "secondary_area_id",
                    "confidence_score",
                    "stress_score",
                    "verdict",
                    "reason_codes",
                    "evaluation_mode_used",
                    "risk_class",
                    "v_min_pu",
                    "max_line_loading_percent",
                    "max_trafo_loading_percent",
                    "baseline_v_min_pu",
                    "post_v_min_pu",
                    "delta_v_min_pu",
                    "baseline_max_line_loading_percent",
                    "post_max_line_loading_percent",
                    "delta_max_line_loading_percent",
                    "baseline_max_trafo_loading_percent",
                    "post_max_trafo_loading_percent",
                    "delta_max_trafo_loading_percent",
                    "voltage_violation_count",
                    "line_overload_count",
                    "trafo_overload_count",
                    "bottleneck_margin_percent",
                    "max_allowed_kw",
                    "curtailment_required_kw",
                    "opf_feasible",
                    "opf_curtailment_kwh",
                    "ood_flag",
                    "uq_flag",
                    "advisory_available",
                    "physical_truth_level",
                    "label_source_kind",
                    "candidate_replay_confidence",
                ]
                available = set(pq.read_schema(self.replay_path).names)
                selected = [name for name in columns if name in available]
                self._replay = pd.read_parquet(self.replay_path, columns=selected)
        return self._replay


def _mapping_for_station(frame: pd.DataFrame, station_id: str, area_id: str | None) -> dict[str, Any] | None:
    if frame.empty:
        return None
    rows = frame[frame["dashboard_station_id"].astype(str).eq(str(station_id))]
    if area_id and "area_id" in rows:
        area_rows = rows[rows["area_id"].astype(str).eq(str(area_id))]
        if not area_rows.empty:
            rows = area_rows
    if len(rows) != 1:
        return None
    return rows.iloc[0].to_dict()


def _replay_for_action(frame: pd.DataFrame, action_id: str | None, area_id: str | None) -> dict[str, Any] | None:
    if frame.empty or action_id is None or "station_id" not in frame:
        return None
    rows = frame[frame["station_id"].astype(str).eq(action_id)]
    if area_id and "secondary_area_id" in rows:
        scoped = rows[rows["secondary_area_id"].astype(str).eq(str(area_id))]
        if not scoped.empty:
            rows = scoped
    if rows.empty:
        return None
    if "confidence_score" in rows:
        rows = rows.assign(_score=pd.to_numeric(rows["confidence_score"], errors="coerce")).sort_values(
            "_score", ascending=False, kind="stable"
        )
    return rows.iloc[0].to_dict()


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _file_hash(path: Path) -> str:
    if not path.is_file():
        return "unavailable"
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"
