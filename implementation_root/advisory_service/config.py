from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AdvisorySettings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    schema_version: str = "grid_ev_advisory.v1"
    service_version: str = "runtime_advisory_mvp_v1"
    runtime_mode: Literal["demo", "mock", "checkpoint", "accepted"] = "demo"
    horizon_steps: int = 48
    timebase_minutes: int = 30
    database_url: str | None = None
    queue_backend: Literal["in_process", "rq"] = "in_process"
    redis_url: str = "redis://127.0.0.1:6379/0"
    fallback_queue_enabled: bool = False
    fallback_output_root: Path = Path("outputs/advisory/fallback_jobs")
    fallback_policy_path: Path | None = None
    fallback_solver_timeout_seconds: int = Field(default=120, ge=1, le=300)
    fallback_job_timeout_seconds: int = Field(default=300, ge=1, le=300)
    snapshot_manifest_path: Path | None = None
    model_registry_dir: Path | None = None
    opf_overlay_manifest_path: Path | None = None
    audit_log_path: Path | None = None
    job_store_path: Path | None = None
    api_key: str | None = None
    api_key_hash: str | None = None
    auth_disabled: bool = True
    allowed_client_roles: set[str] = Field(default_factory=lambda: {"demo", "operator_dashboard", "ev_client", "admin"})
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:4174",
            "http://localhost:4174",
            "http://127.0.0.1:4176",
            "http://localhost:4176",
            "http://127.0.0.1:5178",
            "http://localhost:5178",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ]
    )
    max_request_bytes: int = Field(default=512_000, ge=1024)
    rate_limit_per_minute: int = Field(default=120, ge=1)
    retention_days: int = Field(default=180, ge=1)


DEFAULT_SETTINGS = AdvisorySettings()
