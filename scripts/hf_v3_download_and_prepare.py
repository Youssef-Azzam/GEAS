from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from implementation_root.surrogate.pf_opf_v2.hf_v3_intake import (
    DEFAULT_V3_HF_PREFIX,
    HFV3IntakeConfig,
    read_token_from_notebook,
    run_hf_v3_intake,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download V3 physical PF worker ZIPs from Hugging Face, extract once, and prepare GNN intake manifests."
    )
    parser.add_argument("--repo-id", default="AIsekai/lv-twin-checkpoints")
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--path-prefix", default=DEFAULT_V3_HF_PREFIX)
    parser.add_argument("--campaign-id", default="v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--token-file")
    parser.add_argument("--token-notebook", default="notebooks/huggingface_download.ipynb")
    parser.add_argument("--disable-ssl-verification", action="store_true")
    parser.add_argument("--keep-raw-zips", action="store_true")
    parser.add_argument(
        "--local-zip-source",
        action="append",
        default=[],
        help="Optional existing ZIP folder/file to use before downloading matching remote ZIPs.",
    )
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--inventory-only", action="store_true")
    return parser.parse_args()


def resolve_token(args: argparse.Namespace, project_root: Path) -> str | None:
    token = os.environ.get(args.token_env) or None
    if token:
        return token.strip()
    if args.token_file:
        path = Path(args.token_file)
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    notebook_path = Path(args.token_notebook)
    if not notebook_path.is_absolute():
        notebook_path = project_root / notebook_path
    return read_token_from_notebook(notebook_path)


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    token = resolve_token(args, project_root)
    cfg = HFV3IntakeConfig(
        project_root=project_root,
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        revision=args.revision,
        path_prefix=args.path_prefix,
        campaign_id=args.campaign_id,
        token=token,
        disable_ssl_verification=args.disable_ssl_verification,
        keep_raw_zips=args.keep_raw_zips,
        max_files=args.max_files,
        local_zip_sources=tuple(Path(p).resolve() for p in args.local_zip_source),
    )
    summary = run_hf_v3_intake(cfg, download=not args.inventory_only)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
