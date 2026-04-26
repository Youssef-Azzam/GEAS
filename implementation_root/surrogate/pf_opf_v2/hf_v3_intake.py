from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .reporting import save_dataframe_all_formats, write_json, write_markdown


DEFAULT_V3_HF_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas"


@dataclass(frozen=True)
class HFV3IntakeConfig:
    project_root: Path
    repo_id: str = "AIsekai/lv-twin-checkpoints"
    repo_type: str = "dataset"
    revision: str = "main"
    path_prefix: str = DEFAULT_V3_HF_PREFIX
    campaign_id: str = "v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas"
    token: str | None = None
    disable_ssl_verification: bool = False
    keep_raw_zips: bool = False
    max_files: int | None = None
    local_zip_sources: tuple[Path, ...] = ()

    @property
    def hf_download_root(self) -> Path:
        return self.project_root / "data" / "digital_twin_outputs" / "hf_downloads"

    @property
    def campaign_root(self) -> Path:
        return self.hf_download_root / self.campaign_id

    @property
    def zip_stage_root(self) -> Path:
        return self.campaign_root / "_zip_staging"

    @property
    def extract_root(self) -> Path:
        return self.campaign_root / "extracted"

    @property
    def registry_root(self) -> Path:
        return self.hf_download_root / "intake_registry"

    @property
    def manifest_path(self) -> Path:
        return self.registry_root / f"{self.campaign_id}_download_manifest.csv"

    @property
    def remote_inventory_path(self) -> Path:
        return self.registry_root / f"{self.campaign_id}_remote_inventory.csv"

    @property
    def extracted_roots_path(self) -> Path:
        return self.registry_root / f"{self.campaign_id}_extracted_roots.csv"

    @property
    def gnn_handoff_path(self) -> Path:
        return self.registry_root / f"{self.campaign_id}_gnn_handoff.json"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def configure_hf_http(disable_ssl_verification: bool) -> None:
    if not disable_ssl_verification:
        return
    os.environ["CURL_CA_BUNDLE"] = ""
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    import urllib3

    urllib3.disable_warnings()

    try:
        import requests
        from huggingface_hub import configure_http_backend

        def backend_factory() -> requests.Session:
            session = requests.Session()
            session.verify = False
            return session

        configure_http_backend(backend_factory=backend_factory)
        return
    except ImportError:
        pass

    import httpx
    from huggingface_hub.utils import _http as hf_http

    def client_factory() -> httpx.Client:
        return httpx.Client(
            verify=False,
            event_hooks={"request": [hf_http.hf_request_event_hook]},
            follow_redirects=True,
        )

    hf_http.set_client_factory(client_factory)


def read_token_from_notebook(notebook_path: Path) -> str | None:
    if not notebook_path.exists():
        return None
    text = notebook_path.read_text(encoding="utf-8")
    import re

    match = re.search(r"HF_TOKEN\s*=\s*[\"']([^\"']+)[\"']", text)
    if match:
        token = match.group(1).strip()
        return token or None
    return None


def repo_file_to_record(item: Any) -> dict[str, Any]:
    lfs = getattr(item, "lfs", None) or {}
    if not isinstance(lfs, dict):
        lfs = getattr(lfs, "__dict__", {}) or {}
    return {
        "remote_path": str(getattr(item, "path", "")),
        "size_bytes": int(getattr(item, "size", 0) or 0),
        "blob_id": getattr(item, "blob_id", None),
        "lfs_sha256": lfs.get("sha256") or lfs.get("oid"),
        "lfs_size": lfs.get("size"),
    }


def list_remote_inventory(cfg: HFV3IntakeConfig) -> pd.DataFrame:
    configure_hf_http(cfg.disable_ssl_verification)
    from huggingface_hub import HfApi

    api = HfApi(token=cfg.token)
    rows = []
    for item in api.list_repo_tree(
        repo_id=cfg.repo_id,
        repo_type=cfg.repo_type,
        revision=cfg.revision,
        path_in_repo=cfg.path_prefix,
        recursive=True,
        expand=True,
        token=cfg.token,
    ):
        if item.__class__.__name__ == "RepoFile":
            rows.append(repo_file_to_record(item))
    remote = pd.DataFrame(rows)
    if not remote.empty:
        remote = remote.sort_values("remote_path").reset_index(drop=True)
    cfg.registry_root.mkdir(parents=True, exist_ok=True)
    save_dataframe_all_formats(remote, cfg.remote_inventory_path.with_suffix(""))
    return remote


def load_download_manifest(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size <= 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _normalise_manifest_for_write(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "extracted_solver_roots" in out.columns:
        out["extracted_solver_roots"] = out["extracted_solver_roots"].apply(
            lambda value: json.dumps(value, sort_keys=True)
            if isinstance(value, (list, tuple, dict))
            else ("" if pd.isna(value) else str(value))
        )
    if "remote_path" in out.columns:
        out = out.drop_duplicates(subset=["remote_path"], keep="last").reset_index(drop=True)
    return out


def _save_manifest(df: pd.DataFrame, base_path: Path) -> None:
    save_dataframe_all_formats(_normalise_manifest_for_write(df), base_path)


def _safe_extract_zip(zip_path: Path, destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    dest_resolved = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            member_path = destination / member.filename
            resolved = member_path.resolve()
            if not str(resolved).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe ZIP member outside extraction root: {member.filename}")
            archive.extract(member, destination)
            extracted.append(member.filename)
    return extracted


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_solver_roots(root: Path) -> list[Path]:
    if not root.exists():
        return []
    roots: list[Path] = []
    for manifest in root.rglob("run_manifest.json"):
        parent = manifest.parent
        if (parent / "labels.parquet").exists():
            roots.append(parent)
    return sorted(set(path.resolve() for path in roots))


def _marker_path(extract_root: Path, remote_path: str) -> Path:
    digest = hashlib.sha256(remote_path.encode("utf-8")).hexdigest()[:16]
    worker = Path(remote_path).parent.name or "root"
    return extract_root / "_markers" / f"{worker}_{digest}.json"


def _already_extracted(marker: Path, remote_record: dict[str, Any]) -> bool:
    if not marker.exists():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    if str(payload.get("remote_path")) != str(remote_record.get("remote_path")):
        return False
    if int(payload.get("size_bytes") or -1) != int(remote_record.get("size_bytes") or 0):
        return False
    expected_hash = str(remote_record.get("lfs_sha256") or remote_record.get("blob_id") or "")
    observed_hash = str(payload.get("remote_revision_hash") or "")
    if expected_hash and observed_hash and expected_hash != observed_hash:
        return False
    return bool(payload.get("extracted_solver_roots"))


def _local_zip_index(paths: tuple[Path, ...]) -> dict[tuple[str, int], Path]:
    index: dict[tuple[str, int], Path] = {}
    for source in paths:
        if not source.exists():
            continue
        for zip_path in source.rglob("*.zip") if source.is_dir() else [source]:
            try:
                key = (zip_path.name, int(zip_path.stat().st_size))
            except OSError:
                continue
            index.setdefault(key, zip_path)
    return index


def local_zip_inventory(
    paths: tuple[Path, ...],
    *,
    path_prefix: str = "",
    max_files: int | None = None,
) -> pd.DataFrame:
    """Build an extraction inventory from local ZIPs without querying HF."""

    rows: list[dict[str, Any]] = []
    for source in paths:
        if not source.exists():
            continue
        zip_paths = source.rglob("*.zip") if source.is_dir() else [source]
        for zip_path in sorted(zip_paths):
            try:
                size_bytes = int(zip_path.stat().st_size)
            except OSError:
                continue
            remote_path = f"{path_prefix.rstrip('/')}/{zip_path.name}" if path_prefix else zip_path.name
            rows.append(
                {
                    "remote_path": remote_path,
                    "name": zip_path.name,
                    "size_bytes": size_bytes,
                    "blob_id": None,
                    "lfs_sha256": None,
                    "lfs_size": size_bytes,
                    "local_path": str(zip_path),
                    "inventory_source": "local_zip_cache",
                }
            )
    inventory = pd.DataFrame(rows)
    if inventory.empty:
        return inventory
    inventory = inventory.drop_duplicates(subset=["name", "size_bytes"], keep="first")
    inventory = inventory.sort_values("name").reset_index(drop=True)
    if max_files is not None:
        inventory = inventory.head(int(max_files)).copy()
    return inventory


def download_and_extract_remote_files(cfg: HFV3IntakeConfig, remote: pd.DataFrame | None = None) -> pd.DataFrame:
    configure_hf_http(cfg.disable_ssl_verification)
    from huggingface_hub import hf_hub_download

    if remote is None:
        remote = list_remote_inventory(cfg)
    if remote.empty:
        raise RuntimeError(f"No remote files found under {cfg.path_prefix!r}")
    work = remote.copy()
    if cfg.max_files is not None:
        work = work.head(int(cfg.max_files)).copy()

    previous = load_download_manifest(cfg.manifest_path)
    rows: list[dict[str, Any]] = []
    if not previous.empty:
        rows.extend(previous.to_dict(orient="records"))

    completed_paths = {
        str(row.get("remote_path"))
        for row in rows
        if str(row.get("status")) in {"extracted", "downloaded_from_hub", "extracted_from_local_zip_cache", "skipped_already_extracted"}
        and Path(str(row.get("marker_path") or "")).exists()
    }
    local_zips = _local_zip_index(cfg.local_zip_sources)

    for item_no, (_, remote_row) in enumerate(work.iterrows(), start=1):
        remote_record = remote_row.to_dict()
        remote_path = str(remote_record["remote_path"])
        marker = _marker_path(cfg.extract_root, remote_path)
        marker.parent.mkdir(parents=True, exist_ok=True)
        if remote_path in completed_paths and _already_extracted(marker, remote_record):
            print(f"[hf_v3_intake] skip already extracted: {remote_path}")
            rows.append(
                {
                    **remote_record,
                    "status": "skipped_already_extracted",
                    "downloaded_at_utc": utc_stamp(),
                    "local_zip_path": "",
                    "zip_sha256": "",
                    "extract_root": str(cfg.extract_root),
                    "marker_path": str(marker),
                    "extracted_solver_roots": json.loads(marker.read_text(encoding="utf-8")).get("extracted_solver_roots", []),
                }
            )
            continue

        local_source_status = "downloaded_from_hub"
        local_path_value = remote_record.get("local_path")
        local_zip = Path(str(local_path_value)) if local_path_value and Path(str(local_path_value)).exists() else None
        if local_zip is not None:
            local_source_status = "extracted_from_local_zip_cache"
        if local_zip is None:
            local_zip = local_zips.get((Path(remote_path).name, int(remote_record.get("size_bytes") or 0)))
        if local_zip is None:
            print(f"[hf_v3_intake] downloading {item_no}/{len(work)}: {remote_path}")
            local_zip = Path(
                hf_hub_download(
                    repo_id=cfg.repo_id,
                    repo_type=cfg.repo_type,
                    revision=cfg.revision,
                    filename=remote_path,
                    token=cfg.token,
                    local_dir=cfg.zip_stage_root,
                )
            )
        else:
            local_source_status = "extracted_from_local_zip_cache"
            print(f"[hf_v3_intake] using local ZIP {item_no}/{len(work)}: {local_zip}")
        zip_sha = _sha256(local_zip)
        before = set(find_solver_roots(cfg.extract_root))
        _safe_extract_zip(local_zip, cfg.extract_root)
        after = set(find_solver_roots(cfg.extract_root))
        added = sorted(str(path) for path in (after - before))
        if not added:
            added = sorted(str(path) for path in after if Path(remote_path).stem in str(path))
        marker_payload = {
            **remote_record,
            "remote_revision_hash": remote_record.get("lfs_sha256") or remote_record.get("blob_id"),
            "zip_sha256": zip_sha,
            "extracted_at_utc": utc_stamp(),
            "extracted_solver_roots": added,
        }
        marker.write_text(json.dumps(marker_payload, indent=2, default=str), encoding="utf-8")
        if local_source_status == "downloaded_from_hub" and not cfg.keep_raw_zips:
            try:
                local_zip.unlink()
                # Clean empty Hugging Face path directories left under the zip stage root.
                for parent in sorted(local_zip.parents, key=lambda p: len(str(p)), reverse=True):
                    if parent == cfg.zip_stage_root or not str(parent).startswith(str(cfg.zip_stage_root)):
                        break
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
            except OSError:
                pass
        rows.append(
            {
                **remote_record,
                "status": local_source_status,
                "downloaded_at_utc": utc_stamp(),
                "local_zip_path": str(local_zip) if cfg.keep_raw_zips else "",
                "zip_sha256": zip_sha,
                "extract_root": str(cfg.extract_root),
                "marker_path": str(marker),
                "extracted_solver_roots": added,
            }
        )
        manifest = pd.DataFrame(rows)
        _save_manifest(manifest, cfg.manifest_path.with_suffix(""))

    manifest = pd.DataFrame(rows)
    _save_manifest(manifest, cfg.manifest_path.with_suffix(""))
    return _normalise_manifest_for_write(manifest)


def build_extracted_root_index(cfg: HFV3IntakeConfig) -> pd.DataFrame:
    roots = find_solver_roots(cfg.extract_root)
    rows: list[dict[str, Any]] = []
    for root in roots:
        manifest_path = root / "run_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
        labels_path = root / "labels.parquet"
        label_rows = 0
        class_counts: dict[str, int] = {}
        subclass_counts: dict[str, int] = {}
        area_count = 0
        opf_files = [
            root / "opf_proxy" / "opf_proxy_control_labels.parquet",
            root / "opf_proxy" / "opf_proxy_post_pf_node_labels.parquet",
            root / "opf_proxy" / "opf_proxy_post_pf_edge_labels.parquet",
            root / "opf_proxy" / "opf_proxy_objective_labels.parquet",
            root / "opf_proxy" / "opf_proxy_constraint_labels.parquet",
            root / "opf_proxy" / "opf_proxy_solver_status.parquet",
        ]
        if labels_path.exists():
            try:
                schema_cols = pd.read_parquet(labels_path, columns=None).columns
                label_cols = [col for col in ["secondary_area_id", "primary_class", "primary_subclass", "label_valid_for_gnn"] if col in schema_cols]
                labels = pd.read_parquet(labels_path, columns=label_cols)
                label_rows = int(len(labels))
                area_count = int(labels["secondary_area_id"].astype(str).nunique()) if "secondary_area_id" in labels else 0
                if "primary_class" in labels:
                    class_counts = labels["primary_class"].astype(str).value_counts().to_dict()
                if "primary_subclass" in labels:
                    subclass_counts = labels["primary_subclass"].fillna("UNKNOWN").astype(str).value_counts().to_dict()
            except Exception:
                pass
        rows.append(
            {
                "solver_root": str(root),
                "snapshot": root.name.replace("snapshot=", "", 1),
                "scenario_suite": manifest.get("scenario_suite"),
                "pf_mode": manifest.get("pf_mode"),
                "pf_detail_mode": manifest.get("pf_detail_mode"),
                "status": manifest.get("status") or manifest.get("completion_status"),
                "worker_id": manifest.get("worker_id"),
                "label_rows": label_rows,
                "area_count": area_count,
                "class_distribution_json": json.dumps(class_counts, sort_keys=True),
                "subclass_distribution_json": json.dumps(subclass_counts, sort_keys=True),
                "opf_proxy_available": all(path.exists() for path in opf_files),
            }
        )
    index = pd.DataFrame(rows)
    if not index.empty:
        index = index.sort_values("solver_root").reset_index(drop=True)
    cfg.registry_root.mkdir(parents=True, exist_ok=True)
    save_dataframe_all_formats(index, cfg.extracted_roots_path.with_suffix(""))
    return index


def write_gnn_handoff(cfg: HFV3IntakeConfig, root_index: pd.DataFrame) -> dict[str, Any]:
    class_counts: dict[str, int] = {}
    for payload in root_index.get("class_distribution_json", pd.Series(dtype=str)).dropna():
        try:
            values = json.loads(str(payload))
        except Exception:
            continue
        for key, value in values.items():
            class_counts[str(key)] = class_counts.get(str(key), 0) + int(value)
    label_rows = pd.to_numeric(root_index["label_rows"], errors="coerce").fillna(0).sum() if "label_rows" in root_index else 0
    area_count = pd.to_numeric(root_index["area_count"], errors="coerce").fillna(0).sum() if "area_count" in root_index else 0
    handoff = {
        "created_at_utc": utc_stamp(),
        "campaign_id": cfg.campaign_id,
        "repo_id": cfg.repo_id,
        "path_prefix": cfg.path_prefix,
        "candidate_roots_for_notebook_30": [str(cfg.project_root / "data" / "digital_twin_outputs")],
        "recommended_training_root_name_filters": [
            "empirical_balanced",
            "empirical_balanced_v2_all48",
            "all48_full4395",
            "balanced_all48",
        ],
        "older_v3_selective_balance_filters": [
            "v3b_all48",
            "all48_b50",
            "remaining3446_v3b_all48",
            "eligible4395_v3b_all48",
        ],
        "v2_auxiliary_boundary_filters": [],
        "root_count": int(len(root_index)),
        "label_rows": int(label_rows),
        "area_count_approx": int(area_count),
        "class_distribution": class_counts,
        "opf_proxy_available_root_count": int(root_index.get("opf_proxy_available", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        if not root_index.empty
        else 0,
        "policy": (
            "Use V3 empirical balanced all48 physical labels as the primary dataset. Add older V3 all48 roots "
            "only selectively if EDA shows missing class/subclass coverage. V2 is disabled for the current MVP "
            "unless explicitly restored as a historical curriculum experiment."
        ),
    }
    write_json(cfg.gnn_handoff_path, handoff)
    lines = [
        "# V3 Hugging Face GNN Handoff",
        "",
        f"- Campaign: `{cfg.campaign_id}`",
        f"- Repo path: `{cfg.path_prefix}`",
        f"- Extracted solver roots: `{handoff['root_count']}`",
        f"- Label rows: `{handoff['label_rows']}`",
        f"- Approximate area count from roots: `{handoff['area_count_approx']}`",
        f"- Class distribution: `{handoff['class_distribution']}`",
        "",
        "## Notebook 30 Settings",
        "",
        "Add this candidate root if it is not already present:",
        "",
        "```python",
        f"CANDIDATE_ROOTS.append(Path(r\"{cfg.project_root / 'data' / 'digital_twin_outputs'}\"))",
        "```",
        "",
        "Recommended filter for V3 primary training:",
        "",
        "```python",
        "TRAINING_ROOT_NAME_FILTERS = ['empirical_balanced', 'empirical_balanced_v2_all48', 'all48_full4395', 'balanced_all48']",
        "```",
        "",
        "Only if EDA shows missing class/subclass coverage, selectively add older V3 all48 filters:",
        "",
        "```python",
        "OLDER_V3_BALANCE_FILTERS = ['v3b_all48', 'all48_b50', 'remaining3446_v3b_all48', 'eligible4395_v3b_all48']",
        "```",
        "",
        "Do not claim hidden UKPN LV cable truth. V3 all48 is a physical secondary-area LV PF dataset, not a full connected upstream UKPN grid.",
    ]
    write_markdown(cfg.gnn_handoff_path.with_suffix(".md"), lines)
    return handoff


def run_hf_v3_intake(cfg: HFV3IntakeConfig, *, download: bool = True) -> dict[str, Any]:
    remote = list_remote_inventory(cfg)
    manifest = download_and_extract_remote_files(cfg, remote) if download else load_download_manifest(cfg.manifest_path)
    root_index = build_extracted_root_index(cfg)
    handoff = write_gnn_handoff(cfg, root_index)
    return {
        "remote_files": int(len(remote)),
        "remote_gb": float(remote.get("size_bytes", pd.Series(dtype=float)).sum() / 1024**3) if not remote.empty else 0.0,
        "manifest_rows": int(len(manifest)),
        "extracted_roots": int(len(root_index)),
        "handoff": handoff,
    }
