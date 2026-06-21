from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .contracts import RecommendationRequest, RecommendationResponse
from .live_checkpoint import MaskablePPOCheckpointAdapter
from .service import RecommendationService


ROOT = Path(__file__).resolve().parents[2]


def default_service() -> RecommendationService:
    portable_root = ROOT / "outputs/evside_portable_context_exports/evside_digital_context_xl_20260613T185936Z"
    live_enabled = str(os.getenv("EVSIDE_LIVE_CHECKPOINT_ENABLED", "1")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    live_adapter = None
    if live_enabled:
        live_adapter = MaskablePPOCheckpointAdapter(
            checkpoint_path=Path(
                os.getenv(
                    "EVSIDE_LIVE_CHECKPOINT_PATH",
                    portable_root / "models/rl_feeder_final/maskable_ppo_feeder_station_selector.zip",
                )
            ),
            action_catalog_path=Path(
                os.getenv(
                    "EVSIDE_ACTION_CATALOG_PATH",
                    ROOT / "outputs/evside_feeder_rl/feeder_ev_action_catalog.parquet",
                )
            ),
            feature_stats_path=Path(
                os.getenv(
                    "EVSIDE_FEATURE_STATS_PATH",
                    ROOT / "outputs/evside_feeder_rl/feature_stats.json",
                )
            ),
        )
    return RecommendationService(
        crosswalk_path=Path(
            os.getenv(
                "EVSIDE_ACTION_CROSSWALK_PATH",
                ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk.csv",
            )
        ),
        replay_path=Path(
            os.getenv(
                "EVSIDE_REPLAY_PATH",
                ROOT / "outputs/evside_feeder_rl/feeder_grid_advisory_replay.parquet",
            )
        ),
        portable_manifest_path=Path(
            os.getenv(
                "EVSIDE_PORTABLE_MANIFEST_PATH",
                portable_root / "portable_context_manifest.json",
            )
        ),
        live_adapter=live_adapter,
    )


def create_app(*, service: RecommendationService | None = None) -> FastAPI:
    recommendation_service = service or default_service()
    app = FastAPI(
        title="EV-side Advisory Bridge",
        version="1.0.0",
        description="Ranks EV charging stations while preserving DigitalTwin ownership of grid physics.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:4174",
            "http://localhost:4174",
            "http://127.0.0.1:5178",
            "http://localhost:5178",
        ],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict:
        return recommendation_service.status()

    @app.post("/v1/recommendations", response_model=RecommendationResponse)
    async def recommend(payload: RecommendationRequest) -> RecommendationResponse:
        return recommendation_service.recommend(payload)

    return app


app = create_app()
