from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.config import AdvisorySettings


def settings_from_env() -> AdvisorySettings:
    return AdvisorySettings(
        database_url=os.getenv("ADVISORY_DATABASE_URL"),
        queue_backend=os.getenv("ADVISORY_QUEUE_BACKEND", "in_process"),
        redis_url=os.getenv("ADVISORY_REDIS_URL", "redis://127.0.0.1:6379/0"),
        fallback_queue_enabled=os.getenv("ADVISORY_FALLBACK_QUEUE_ENABLED", "").lower() in {"1", "true", "yes", "on"},
        fallback_output_root=Path(os.getenv("ADVISORY_FALLBACK_OUTPUT_ROOT", "outputs/advisory/fallback_jobs")),
        fallback_policy_path=_path_from_env("ADVISORY_FALLBACK_POLICY_PATH"),
        fallback_solver_timeout_seconds=int(os.getenv("ADVISORY_FALLBACK_SOLVER_TIMEOUT_SECONDS", "120")),
        fallback_job_timeout_seconds=int(os.getenv("ADVISORY_FALLBACK_JOB_TIMEOUT_SECONDS", "300")),
        snapshot_manifest_path=_path_from_env("ADVISORY_SNAPSHOT_MANIFEST_PATH"),
        model_registry_dir=_path_from_env("ADVISORY_MODEL_REGISTRY_DIR"),
        opf_overlay_manifest_path=_path_from_env("ADVISORY_OPF_OVERLAY_MANIFEST_PATH"),
        audit_log_path=_path_from_env("ADVISORY_AUDIT_LOG_PATH"),
        job_store_path=_path_from_env("ADVISORY_JOB_STORE_PATH"),
        api_key=os.getenv("ADVISORY_API_KEY"),
        api_key_hash=os.getenv("ADVISORY_API_KEY_HASH"),
        max_request_bytes=int(os.getenv("ADVISORY_MAX_REQUEST_BYTES", "512000")),
        rate_limit_per_minute=int(os.getenv("ADVISORY_RATE_LIMIT_PER_MINUTE", "120")),
        service_version=os.getenv("ADVISORY_SERVICE_VERSION", "runtime_advisory_final_v1"),
    )


def _path_from_env(name: str) -> Path | None:
    value = os.getenv(name)
    if not value:
        return None
    return Path(value)


app = create_app(settings=settings_from_env())


if __name__ == "__main__":
    host = os.getenv("ADVISORY_HOST", "127.0.0.1")
    port = int(os.getenv("ADVISORY_PORT", "8088"))
    uvicorn.run("scripts.run_advisory_service:app", host=host, port=port, reload=False)
