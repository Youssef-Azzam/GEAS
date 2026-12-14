from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .schema_registry import SchemaRegistry
from .security import redact_payload
from .schemas import ActiveModelResponse, ModelManifestResponse
from .model_promotion import validate_model_promotion
from .surrogate_adapters import EvidenceOnlyAdapter, MockSurrogateAdapter, StaticCheckpointAdapter, TemporalCheckpointAdapter


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_id: str = "mock_surrogate_v1"
    adapter_kind: Literal["mock", "evidence_only", "static_checkpoint", "temporal_checkpoint"] = "mock"
    acceptance_status: Literal["mock", "accepted", "unaccepted", "missing"] = "mock"
    model_role: Literal["primary_pf", "repair_candidate"] = "primary_pf"
    promotion_status: Literal["mock", "candidate", "provisional", "approved", "failed"] = "mock"
    feature_schema_hash: str = Field(default_factory=lambda: SchemaRegistry.active_schema().schema_hash)
    data_manifest_id: str = "demo_fixture_snapshot_v1"
    artifact_uri: str | None = None
    artifact_hash: str | None = None
    calibration_uri: str | None = None
    calibration_hash: str | None = None
    ood_support_uri: str | None = None
    ood_support_hash: str | None = None
    promotion_report_uri: str | None = None
    promotion_report_hash: str | None = None
    false_safe_threshold: float | None = None
    calibration: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    model_tier: Literal["proof", "best_start", "ultimate", "unclassified"] = "unclassified"
    source_kind: Literal["mock", "surrogate", "physics_fallback", "fixture"] = "mock"
    split_integrity: dict[str, Any] = Field(default_factory=dict)
    ood_method: str | None = None
    opf_fallback_validation: dict[str, Any] = Field(default_factory=dict)
    training_contract: dict[str, Any] = Field(default_factory=dict)
    promoted_by: str | None = None
    validation_errors: list[str] = Field(default_factory=list)
    promotion_reasons: list[str] = Field(default_factory=list)

    @property
    def model_status(self) -> str:
        if self.validation_errors:
            return "checkpoint_failed"
        if self.promotion_status == "approved":
            return "checkpoint_approved"
        if self.promotion_status == "provisional":
            return "checkpoint_provisional"
        if self.promotion_status == "candidate":
            return "candidate"
        if self.promotion_status == "failed":
            return "checkpoint_failed"
        if self.acceptance_status == "mock":
            return "mock"
        if self.acceptance_status == "missing":
            return "missing"
        return "checkpoint_unaccepted"

    @property
    def calibration_version(self) -> str:
        if self.calibration_hash:
            return _normalize_hash(self.calibration_hash).split(":", 1)[-1][:16]
        if self.calibration_uri:
            return _public_hash(self.calibration_uri)[:16]
        method = self.calibration.get("method")
        return str(method) if method else "none"


class ModelRegistry:
    def __init__(self, registry_dir: str | Path | None = None) -> None:
        self.registry_dir = Path(registry_dir) if registry_dir is not None else None

    def active_manifest(self) -> ModelManifest:
        if self.registry_dir is None:
            return ModelManifest(limitations=["deterministic mock; not a deployable PF/OPF surrogate"])
        manifest_path = self.registry_dir / "active_model_manifest.json"
        if not manifest_path.exists():
            return ModelManifest(
                acceptance_status="missing",
                promotion_status="candidate",
                limitations=["model manifest not found; runtime must degrade conservatively"],
            )
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = self._load_manifest_payload(raw, manifest_path.parent)
        except Exception as exc:
            return ModelManifest(
                model_id="invalid_active_manifest",
                acceptance_status="unaccepted",
                promotion_status="failed",
                validation_errors=["manifest_corrupted"],
                limitations=[f"manifest_corrupted:{type(exc).__name__}"],
            )
        return self._validated_manifest(manifest)

    def manifest(self, model_id: str) -> ModelManifest | None:
        active = self.active_manifest()
        if active.model_id == model_id:
            return active
        if self.registry_dir is None:
            return None
        for path in self.registry_dir.glob("**/*.json"):
            if path.name in {"calibration.json", "ood_support.json"}:
                continue
            try:
                manifest = self._load_manifest_payload(json.loads(path.read_text(encoding="utf-8")), path.parent)
            except Exception:
                continue
            if manifest.model_id == model_id:
                return self._validated_manifest(manifest)
        return None

    def adapter(self):
        manifest = self.active_manifest()
        if manifest.adapter_kind == "evidence_only":
            return EvidenceOnlyAdapter(manifest)
        if manifest.adapter_kind == "static_checkpoint":
            return StaticCheckpointAdapter(manifest)
        if manifest.adapter_kind == "temporal_checkpoint":
            artifact_path = self._resolve_artifact_path(manifest.artifact_uri) if manifest.artifact_uri else None
            return TemporalCheckpointAdapter(manifest, artifact_path=artifact_path)
        return MockSurrogateAdapter()

    def active_model_response(self) -> ActiveModelResponse:
        manifest = self.active_manifest()
        return ActiveModelResponse(
            model_id=manifest.model_id,
            adapter_kind=manifest.adapter_kind,
            model_status=manifest.model_status,
            feature_schema_hash=manifest.feature_schema_hash,
            data_manifest_id=manifest.data_manifest_id,
            acceptance_status=manifest.acceptance_status,
            model_role=manifest.model_role,
            promotion_status=manifest.promotion_status,
            model_tier=manifest.model_tier,
            limitations=manifest.limitations,
            source_kind=manifest.source_kind,
        )

    def manifest_response(self, model_id: str) -> ModelManifestResponse | None:
        manifest = self.manifest(model_id)
        if manifest is None:
            return None
        artifact_hash = manifest.artifact_hash or _public_hash(manifest.artifact_uri)
        return ModelManifestResponse(
            model_id=manifest.model_id,
            adapter_kind=manifest.adapter_kind,
            model_status=manifest.model_status,
            acceptance_status=manifest.acceptance_status,
            model_role=manifest.model_role,
            promotion_status=manifest.promotion_status,
            model_tier=manifest.model_tier,
            feature_schema_hash=manifest.feature_schema_hash,
            data_manifest_id=manifest.data_manifest_id,
            artifact_hash=artifact_hash,
            calibration_hash=manifest.calibration_hash,
            ood_support_hash=manifest.ood_support_hash,
            promotion_report_hash=manifest.promotion_report_hash,
            false_safe_threshold=manifest.false_safe_threshold,
            split_integrity=redact_payload(dict(manifest.split_integrity)),
            calibration_version=manifest.calibration_version,
            metrics=redact_payload(dict(manifest.metrics)),
            limitations=list(manifest.limitations),
        )

    def _validated_manifest(self, manifest: ModelManifest) -> ModelManifest:
        if manifest.adapter_kind == "mock":
            if manifest.promotion_status not in {"mock", "candidate"}:
                return manifest.model_copy(
                    update={
                        "promotion_status": "failed",
                        "validation_errors": ["mock_adapter_cannot_be_promoted"],
                        "limitations": _unique([*manifest.limitations, "mock_adapter_cannot_be_promoted"]),
                    }
                )
            return manifest.model_copy(update={"promotion_status": "mock", "acceptance_status": "mock"})
        if manifest.model_role == "repair_candidate":
            limitations = _unique([*manifest.limitations, "primary_pf_model_role_required"])
            return manifest.model_copy(
                update={
                    "promotion_status": "candidate",
                    "acceptance_status": "unaccepted",
                    "promotion_reasons": ["primary_pf_model_role_required"],
                    "limitations": limitations,
                }
            )
        errors = self._artifact_validation_errors(manifest)
        if errors:
            limitations = _unique([*manifest.limitations, *errors])
            return manifest.model_copy(
                update={
                    "promotion_status": "failed",
                    "acceptance_status": "unaccepted",
                    "validation_errors": errors,
                    "limitations": limitations,
                }
            )
        promotion = validate_model_promotion(manifest)
        limitations = _unique([*manifest.limitations, *promotion.reasons])
        acceptance_status = "accepted" if promotion.promotion_status == "approved" else "unaccepted"
        return manifest.model_copy(
            update={
                "promotion_status": promotion.promotion_status,
                "acceptance_status": acceptance_status,
                "promotion_reasons": list(promotion.reasons),
                "validation_errors": [],
                "limitations": limitations,
            }
        )

    def _artifact_validation_errors(self, manifest: ModelManifest) -> list[str]:
        if manifest.adapter_kind not in {"static_checkpoint", "temporal_checkpoint"}:
            return []
        errors: list[str] = []
        errors.extend(self._validate_file(manifest.artifact_uri, manifest.artifact_hash, "artifact"))
        errors.extend(self._validate_file(manifest.calibration_uri, manifest.calibration_hash, "calibration"))
        errors.extend(self._validate_file(manifest.ood_support_uri, manifest.ood_support_hash, "ood_support"))
        if manifest.model_tier == "ultimate":
            errors.extend(
                self._validate_file(
                    manifest.promotion_report_uri,
                    manifest.promotion_report_hash,
                    "promotion_report",
                )
            )
        return _unique(errors)

    def _validate_file(self, uri: str | None, expected_hash: str | None, prefix: str) -> list[str]:
        if not uri:
            return [f"{prefix}_uri_required"]
        if not expected_hash:
            return [f"{prefix}_hash_required"]
        path = self._resolve_artifact_path(uri)
        if not path.exists():
            return [f"{prefix}_not_found"]
        actual_hash = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash.lower() != _normalize_hash(expected_hash).lower():
            return [f"{prefix}_hash_mismatch"]
        return []

    def _load_manifest_payload(self, raw: dict[str, Any], base_dir: Path) -> ModelManifest:
        if raw.get("manifest_uri") and len(raw) <= 3:
            target = Path(str(raw["manifest_uri"]))
            if not target.is_absolute():
                target = base_dir / target
            raw = json.loads(target.read_text(encoding="utf-8"))
        return ModelManifest.model_validate(raw)

    def _resolve_artifact_path(self, artifact_uri: str) -> Path:
        path = Path(artifact_uri)
        if path.is_absolute() or self.registry_dir is None:
            return path
        return self.registry_dir / path


def _public_hash(value: str | None) -> str | None:
    if not value:
        return None
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_hash(value: str) -> str:
    return value if value.startswith("sha256:") else f"sha256:{value}"


def _unique(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out
