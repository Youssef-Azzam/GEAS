from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


RecommendationMode = Literal["live", "replay", "portable", "unavailable"]


class CandidateStation(BaseModel):
    model_config = ConfigDict(extra="allow")

    station_id: str
    area_id: str | None = None
    capacity_kw: float | None = Field(default=None, ge=0.0)
    available: bool = True
    distance_km: float | None = Field(default=None, ge=0.0)
    connector_type: str | None = None


class AdvisoryStationContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    verdict: str | None = None
    source: str | None = None
    stress_score: float | None = Field(default=None, ge=0.0)
    audit_id: str | None = None


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    request_id: str
    scenario_id: str | None = None
    time_index: int = Field(default=0, ge=0, le=47)
    current_station_id: str | None = None
    driver_context: dict[str, Any] = Field(default_factory=dict)
    session_context: dict[str, Any] = Field(default_factory=dict)
    candidate_stations: list[CandidateStation]
    advisory_by_station: dict[str, AdvisoryStationContext] = Field(default_factory=dict)


class RecommendationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dashboard_station_id: str
    evside_action_id: str | None = None
    area_id: str | None = None
    rank: int = Field(ge=1)
    rl_score: float | None = None
    grid_risk_contribution: float | None = None
    combined_score: float | None = None
    action_available: bool
    mask_reasons: list[str] = Field(default_factory=list)
    mapping_confidence: float | None = None
    mapping_status: str | None = None
    recommendation_source: RecommendationMode
    advisory_verdict: str | None = None
    advisory_source: str | None = None
    advisory_audit_id: str | None = None


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    mode: RecommendationMode
    selected_station_id: str | None = None
    candidates: list[RecommendationCandidate]
    limitations: list[str] = Field(
        default_factory=lambda: [
            "does_not_solve_power_flow",
            "does_not_predict_voltage",
            "digitaltwin_advisory_is_grid_truth",
        ]
    )
    source_artifacts: dict[str, str] = Field(default_factory=dict)
    message: str
