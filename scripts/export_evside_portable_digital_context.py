"""Package a portable DigitalTwin context for the EV-side RL repository.

This exporter is intentionally separate from the feeder RL dataset builders.
It does not regenerate PF/OPF labels. It packages the already exported
EV-side feeder context so another team can train/evaluate the EV-side RL code
without cloning the private/local DigitalTwin project.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTEXT_DIR = ROOT / "outputs" / "evside_feeder_rl"
DEFAULT_EXPORT_ROOT = ROOT / "outputs" / "evside_portable_context_exports"
DEFAULT_EV_REPO = ROOT / "EV-side" / "ev-smart-charging-MARL" / "ev-smart-charging-MARL"
DEFAULT_CHECKPOINT_CANDIDATES = (
    DEFAULT_EV_REPO
    / "archive"
    / "github_excluded_20260609"
    / "models"
    / "rl_feeder_final"
    / "maskable_ppo_feeder_station_selector.zip",
    DEFAULT_EV_REPO
    / "archive"
    / "github_excluded_20260609"
    / "models"
    / "rl_feeder"
    / "maskable_ppo_feeder_station_selector.zip",
    DEFAULT_EV_REPO
    / "models"
    / "rl_feeder_final"
    / "maskable_ppo_feeder_station_selector.zip",
)

REQUIRED_CONTEXT_FILES = (
    "feeder_ev_action_catalog.parquet",
    "feeder_request_priors.parquet",
    "feeder_grid_advisory_replay.parquet",
    "feeder_episode_catalog.parquet",
    "feature_stats.json",
    "model_card.json",
    "quality_report.json",
)

OPTIONAL_CONTEXT_FILES = (
    "manifest.json",
    "candidate_replay_quality_report.json",
    "pf_opf_artifact_index_summary.json",
    "public_ev_node_mapping_audit.json",
    "pf_opf_artifact_index.parquet",
    "pf_opf_candidate_generation_queue.parquet",
)

OPTIONAL_CONTEXT_DIRS = (
    "ev2gym_config",
    "evaluation_results",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-dir", type=Path, default=DEFAULT_CONTEXT_DIR)
    parser.add_argument("--export-root", type=Path, default=DEFAULT_EXPORT_ROOT)
    parser.add_argument(
        "--package-name",
        default=None,
        help="Folder/zip stem. Defaults to evside_digital_context_xl_<UTC timestamp>.",
    )
    parser.add_argument(
        "--include-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the best available feeder RL checkpoint if one exists.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional explicit checkpoint zip to include.",
    )
    parser.add_argument(
        "--include-evaluation-results",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include exported evaluation result JSON/CSV files when available.",
    )
    parser.add_argument(
        "--zip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create a .zip beside the portable context folder.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context_dir = args.context_dir.resolve()
    if not context_dir.exists():
        raise FileNotFoundError(f"Context directory does not exist: {context_dir}")
    missing = [name for name in REQUIRED_CONTEXT_FILES if not (context_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required context files in {context_dir}: {missing}")

    created_at = datetime.now(timezone.utc)
    package_name = args.package_name or f"evside_digital_context_xl_{created_at.strftime('%Y%m%dT%H%M%SZ')}"
    package_dir = (args.export_root / package_name).resolve()
    if package_dir.exists():
        raise FileExistsError(f"Package already exists: {package_dir}")
    package_dir.mkdir(parents=True)

    data_dir = package_dir / "evside_feeder_rl"
    checkpoints_dir = package_dir / "models" / "rl_feeder_final"
    docs_dir = package_dir / "docs"
    data_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    copied_files: list[Path] = []
    for name in REQUIRED_CONTEXT_FILES + OPTIONAL_CONTEXT_FILES:
        source = context_dir / name
        if source.exists():
            copied_files.append(_copy_file(source, data_dir / name))
    for name in OPTIONAL_CONTEXT_DIRS:
        if name == "evaluation_results" and not args.include_evaluation_results:
            continue
        source = context_dir / name
        if source.exists():
            copied_files.extend(_copy_tree(source, data_dir / name))

    checkpoint_source = _resolve_checkpoint(args.checkpoint_path, include=args.include_checkpoint)
    checkpoint_relpath = None
    if checkpoint_source:
        checkpoints_dir.mkdir(parents=True)
        checkpoint_target = checkpoints_dir / "maskable_ppo_feeder_station_selector.zip"
        copied_files.append(_copy_file(checkpoint_source, checkpoint_target))
        checkpoint_relpath = _rel(checkpoint_target, package_dir)

    inventory = _build_inventory(package_dir)
    (package_dir / "checksums_sha256.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    portable_manifest = _build_manifest(
        package_dir=package_dir,
        context_dir=context_dir,
        created_at=created_at,
        checkpoint_relpath=checkpoint_relpath,
        copied_file_count=len(copied_files),
    )
    (package_dir / "portable_context_manifest.json").write_text(
        json.dumps(portable_manifest, indent=2),
        encoding="utf-8",
    )
    readme = _build_readme(portable_manifest)
    (package_dir / "README.md").write_text(readme, encoding="utf-8")
    (docs_dir / "EV_TEAM_HANDOFF.md").write_text(readme, encoding="utf-8")

    zip_path = None
    if args.zip:
        zip_path = package_dir.with_suffix(".zip")
        _zip_dir(package_dir, zip_path)

    print("exported_evside_portable_digital_context")
    print(f"package_dir: {package_dir}")
    if zip_path:
        print(f"zip_path: {zip_path}")
    print(f"context_dir: {context_dir}")
    print(f"checkpoint_included: {checkpoint_relpath is not None}")
    print(f"copied_file_count: {len(copied_files)}")
    return 0


def _resolve_checkpoint(explicit: Path | None, *, include: bool) -> Path | None:
    if not include:
        return None
    if explicit:
        path = explicit.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        return path
    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()
    return None


def _copy_file(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _copy_tree(source: Path, target: Path) -> list[Path]:
    copied: list[Path] = []
    for path in source.rglob("*"):
        if path.is_file():
            copied.append(_copy_file(path, target / path.relative_to(source)))
    return copied


def _build_inventory(package_dir: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file() or path.name == "checksums_sha256.json":
            continue
        rows.append(
            {
                "path": _rel(path, package_dir),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return rows


def _build_manifest(
    *,
    package_dir: Path,
    context_dir: Path,
    created_at: datetime,
    checkpoint_relpath: str | None,
    copied_file_count: int,
) -> dict[str, object]:
    quality = _read_json(context_dir / "quality_report.json")
    model_card = _read_json(context_dir / "model_card.json")
    replay_quality = _read_json(context_dir / "candidate_replay_quality_report.json")
    summary = quality.get("summary", {}) if isinstance(quality, dict) else {}
    replay_summary = replay_quality.get("summary", {}) if isinstance(replay_quality, dict) else {}
    return {
        "artifact": "evside_portable_digital_context",
        "version": 1,
        "created_at": created_at.isoformat(),
        "package_dir": str(package_dir),
        "source_context_dir": str(context_dir),
        "intended_consumer": "EV-side GitHub repository",
        "purpose": (
            "Portable DigitalTwin feeder context for EV-side RL training, evaluation, "
            "and local recommendation experiments while the full DigitalTwin project remains private/local."
        ),
        "data_contract": {
            "drop_data_dir_into_ev_repo": "data/processed/evside_feeder_rl",
            "optional_checkpoint_target": "models/rl_feeder_final/maskable_ppo_feeder_station_selector.zip",
            "feeder_rl_data_dir_env": "FEEDER_RL_DATA_DIR",
        },
        "scale": {
            "public_ev_source_count": summary.get("public_ev_source_count"),
            "exact_node_action_count": summary.get("action_count"),
            "area_count": summary.get("area_count"),
            "request_prior_rows": summary.get("request_prior_rows"),
            "candidate_replay_row_count": replay_summary.get(
                "candidate_replay_row_count",
                model_card.get("candidate_replay_row_count") if isinstance(model_card, dict) else None,
            ),
            "candidate_generation_queue_rows": replay_summary.get("candidate_generation_queue_rows"),
        },
        "truth_mix": {
            "label_source_kind_counts": replay_summary.get("label_source_kind_counts", {}),
            "physical_truth_level_counts": replay_summary.get("physical_truth_level_counts", {}),
            "adapter_proxy_row_count": replay_summary.get(
                "adapter_proxy_row_count",
                model_card.get("adapter_proxy_row_count") if isinstance(model_card, dict) else None,
            ),
            "mean_candidate_replay_confidence": replay_summary.get("mean_candidate_replay_confidence"),
            "claim_boundary": model_card.get("claim_boundary") if isinstance(model_card, dict) else None,
        },
        "included_checkpoint": checkpoint_relpath,
        "copied_file_count": copied_file_count,
    }


def _build_readme(manifest: dict[str, object]) -> str:
    scale = manifest.get("scale", {})
    truth_mix = manifest.get("truth_mix", {})
    included_checkpoint = manifest.get("included_checkpoint")
    return f"""# EV-side Portable DigitalTwin Context

This package lets the EV-side team run feeder-aligned RL training/evaluation
without cloning the full local DigitalTwin.2.0 project.

## What Is Included

- `evside_feeder_rl/feeder_ev_action_catalog.parquet`
- `evside_feeder_rl/feeder_request_priors.parquet`
- `evside_feeder_rl/feeder_grid_advisory_replay.parquet`
- `evside_feeder_rl/feature_stats.json`
- `evside_feeder_rl/model_card.json`
- `evside_feeder_rl/quality_report.json`
- `evside_feeder_rl/candidate_replay_quality_report.json`
- `evside_feeder_rl/ev2gym_config/`
- `checksums_sha256.json`
- `portable_context_manifest.json`

Checkpoint included: `{included_checkpoint or "no"}`

## Scale

```json
{json.dumps(scale, indent=2)}
```

## Truth Mix

```json
{json.dumps(truth_mix, indent=2)}
```

Important claim boundary: this package contains DigitalTwin-derived feeder
context and replay tables. It is not the full DigitalTwin project and it cannot
run new live PF/OPF studies by itself. It is meant for offline EV-side RL work.

## How The EV Team Should Install It

If you received this as a `.zip`, extract it first. Use the extracted package
folder as `PATH_TO_THIS_PACKAGE`.

From the EV-side GitHub repository root:

```text
ev-smart-charging-MARL/
  data/
  models/
  scripts/
```

Copy the package contents like this:

```powershell
$pkg = "PATH_TO_THIS_PACKAGE"
Copy-Item "$pkg\\evside_feeder_rl" "data\\processed\\evside_feeder_rl" -Recurse -Force
if (Test-Path "$pkg\\models\\rl_feeder_final\\maskable_ppo_feeder_station_selector.zip") {{
  New-Item -ItemType Directory -Force "models\\rl_feeder_final" | Out-Null
  Copy-Item "$pkg\\models\\rl_feeder_final\\maskable_ppo_feeder_station_selector.zip" "models\\rl_feeder_final\\maskable_ppo_feeder_station_selector.zip" -Force
}}
```

Then run:

```powershell
$env:FEEDER_RL_DATA_DIR = "data\\processed\\evside_feeder_rl"
scripts\\smoke_check.bat
scripts\\evaluate_feeder_rl.bat
```

For Linux/macOS:

```bash
PKG=/path/to/this/package
mkdir -p data/processed models/rl_feeder_final
cp -R "$PKG/evside_feeder_rl" data/processed/evside_feeder_rl
test -f "$PKG/models/rl_feeder_final/maskable_ppo_feeder_station_selector.zip" && \\
  cp "$PKG/models/rl_feeder_final/maskable_ppo_feeder_station_selector.zip" models/rl_feeder_final/
export FEEDER_RL_DATA_DIR=data/processed/evside_feeder_rl
bash scripts/smoke_check.sh
bash scripts/evaluate_feeder_rl.sh
```

## Training Command

```powershell
$env:FEEDER_RL_DATA_DIR = "data\\processed\\evside_feeder_rl"
$env:TOTAL_TIMESTEPS = "2000000"
$env:SCENARIO_COUNT = "512"
$env:DURATION_HOURS = "24"
scripts\\train_feeder_rl.bat
```

## What This Enables

The EV-side team can:

- run the feeder RL environment,
- train MaskablePPO from recorded grid replay,
- evaluate random, weighted, and checkpoint policies,
- inspect TensorBoard training curves,
- run EV2Gym benchmark adapter smoke checks when dependencies are installed.

The EV-side team cannot:

- generate new PF/OPF labels,
- repair DigitalTwin node mappings,
- call live DigitalTwin advisory services,
- claim this package is the full physical twin.
"""


def _zip_dir(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(source_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source_dir.parent))


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
