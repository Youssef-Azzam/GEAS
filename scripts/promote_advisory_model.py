"""Package Plan 4 model artifacts immutably and activate only gated models."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from implementation_root.advisory_service.model_promotion import validate_model_promotion
from implementation_root.advisory_service.model_registry import ModelManifest, ModelRegistry


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_artifact(base: Path, value: str | None, label: str) -> Path:
    if not value:
        raise ValueError(f"{label}_uri_required")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    if not path.exists():
        raise FileNotFoundError(f"{label}_not_found:{path}")
    return path


def copy_immutable(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(source) != sha256_file(target):
            raise RuntimeError(f"immutable_registry_conflict:{target}")
        return
    shutil.copy2(source, target)


def write_immutable_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"immutable_registry_conflict:{path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def package_model(
    manifest_path: Path,
    registry_dir: Path,
    *,
    evaluation_path: Path | None = None,
    promotion_report_path: Path | None = None,
    activate: bool = False,
) -> dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_base = manifest_path.parent
    tier = str(raw.get("model_tier") or "unclassified")
    if evaluation_path is not None:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if evaluation.get("model_id") != raw.get("model_id"):
            raise ValueError("evaluation_model_id_mismatch")
        if tier != "proof" and evaluation.get("safe_to_submit_for_promotion") is not True:
            raise ValueError("evaluation_not_safe_for_promotion")
    if promotion_report_path is not None:
        raw["promotion_report_uri"] = promotion_report_path.name
        raw["promotion_report_hash"] = sha256_file(promotion_report_path)

    artifact = None
    calibration = None
    ood_support = None
    if raw.get("adapter_kind") != "evidence_only":
        artifact = resolve_artifact(source_base, raw.get("artifact_uri"), "artifact")
        calibration = resolve_artifact(source_base, raw.get("calibration_uri"), "calibration")
        ood_support = resolve_artifact(source_base, raw.get("ood_support_uri"), "ood_support")
    promotion_report = None
    if raw.get("promotion_report_uri"):
        promotion_report = resolve_artifact(
            promotion_report_path.parent if promotion_report_path is not None else source_base,
            raw.get("promotion_report_uri"),
            "promotion_report",
        )

    model_id = str(raw["model_id"])
    model_dir = registry_dir / model_id
    packaged = dict(raw)
    for label, source in (
        ("artifact", artifact),
        ("calibration", calibration),
        ("ood_support", ood_support),
        ("promotion_report", promotion_report),
    ):
        if source is None:
            continue
        target = model_dir / source.name
        copy_immutable(source, target)
        uri_key = "ood_support_uri" if label == "ood_support" else f"{label}_uri"
        hash_key = "ood_support_hash" if label == "ood_support" else f"{label}_hash"
        packaged[uri_key] = f"{model_id}/{target.name}"
        packaged[hash_key] = sha256_file(target)

    manifest = ModelManifest.model_validate(packaged)
    decision = validate_model_promotion(manifest)
    packaged["promotion_status"] = decision.promotion_status
    packaged["acceptance_status"] = "accepted" if decision.final_approved else "unaccepted"
    packaged["promotion_reasons"] = list(decision.reasons)
    packaged_manifest_path = model_dir / "manifest.json"
    write_immutable_json(packaged_manifest_path, packaged)

    validated = ModelRegistry(registry_dir).manifest(model_id)
    if validated is None:
        raise RuntimeError("packaged_manifest_not_discoverable")
    if validated.validation_errors:
        raise RuntimeError(f"packaged_manifest_validation_failed:{validated.validation_errors}")
    activated = False
    if activate:
        if not decision.approved:
            raise RuntimeError(f"model_not_eligible_for_activation:{list(decision.reasons)}")
        pointer = {
            "model_id": model_id,
            "manifest_uri": f"{model_id}/{packaged_manifest_path.name}",
        }
        registry_dir.mkdir(parents=True, exist_ok=True)
        (registry_dir / "active_model_manifest.json").write_text(
            json.dumps(pointer, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        activated = True
    return {
        "model_id": model_id,
        "model_tier": tier,
        "promotion_status": decision.promotion_status,
        "final_approved": decision.final_approved,
        "reasons": list(decision.reasons),
        "packaged_manifest": str(packaged_manifest_path),
        "activated": activated,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--registry-dir", type=Path, default=ROOT / "outputs/advisory/model_registry")
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--promotion-report", type=Path)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    result = package_model(
        args.manifest,
        args.registry_dir,
        evaluation_path=args.evaluation,
        promotion_report_path=args.promotion_report,
        activate=args.activate,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
