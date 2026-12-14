"""FastAPI app factory for the local DigitalTwin grid advisory service."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from .contracts import (
    BatchGridAdvisoryRequest,
    BatchGridAdvisoryResponse,
    ConstraintEnvelopeRequest,
    ConstraintEnvelopeResponse,
    GridAdvisoryResponse,
    GridScheduleProposal,
)
from .service import GridAdvisoryService


def create_app(
    *,
    replay_dir: str | Path | None = None,
    engine_label_dir: str | Path | None = None,
) -> FastAPI:
    service = GridAdvisoryService(replay_dir=replay_dir, engine_label_dir=engine_label_dir)
    app = FastAPI(title="DigitalTwin Local Grid Advisory API", version="0.1.0")

    @app.get("/v1/health")
    def health() -> dict:
        return service.health()

    @app.get("/v1/model-card")
    def model_card() -> dict:
        return service.model_card()

    @app.post("/v1/proposals/evaluate", response_model=GridAdvisoryResponse)
    def evaluate(proposal: GridScheduleProposal) -> GridAdvisoryResponse:
        return service.evaluate(proposal)

    @app.post("/v1/proposals/batch-evaluate", response_model=BatchGridAdvisoryResponse)
    def batch_evaluate(payload: BatchGridAdvisoryRequest) -> BatchGridAdvisoryResponse:
        return BatchGridAdvisoryResponse(responses=service.batch_evaluate(payload.proposals))

    @app.post("/v1/constraints/envelope", response_model=ConstraintEnvelopeResponse)
    def envelope(payload: ConstraintEnvelopeRequest) -> ConstraintEnvelopeResponse:
        return service.envelope(payload)

    return app


__all__ = ["create_app"]
