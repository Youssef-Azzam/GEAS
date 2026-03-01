from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class V3RunManifest:
    campaign_name: str
    scenario_suite: str
    pf_detail_mode: str
    area_count: int
    scenario_count: int
    source_manifest_hash: str
    alpha_policy: str
    created_at_utc: str
    code_version_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stable_json_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_manifest(
    campaign_name: str,
    pf_detail_mode: str,
    area_count: int,
    scenario_count: int,
    source_manifest: dict[str, Any],
    code_version_hint: str | None = None,
) -> V3RunManifest:
    return V3RunManifest(
        campaign_name=campaign_name,
        scenario_suite="pf_surrogate_v3",
        pf_detail_mode=pf_detail_mode,
        area_count=area_count,
        scenario_count=scenario_count,
        source_manifest_hash=stable_json_hash(source_manifest),
        alpha_policy="global_alpha_disabled;diagnostic_continuation_lambda_only",
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        code_version_hint=code_version_hint,
    )


def write_manifest(path: Path, manifest: V3RunManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
