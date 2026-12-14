"""Launch OPF AC EV Kaggle worker notebook versions through Kaggle MCP.

This script reads the bundle notebook, changes only the WORKER_ID assignment,
and submits save/run requests to the configured Kaggle MCP accounts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = (
    PROJECT_ROOT
    / "kaggle_opf_ac_ev_label_workers_full_hf"
    / "notebooks"
    / "opf_ac_ev_label_worker.ipynb"
)
DEFAULT_PLAN = (
    PROJECT_ROOT
    / "kaggle_opf_ac_ev_label_workers_full_hf"
    / "configs"
    / "opf_ac_ev_worker_plan.csv"
)

ACCOUNT_TOKEN_ENV = {
    "lorcanfloran": "KAGGLE_MCP_TOKEN_LORCANFLORAN",
    "aicreatorgg": "KAGGLE_MCP_TOKEN_AICREATORGG",
}


@dataclass(frozen=True)
class LaunchJob:
    username: str
    token_env: str
    worker_id: str
    slug: str


def _read_notebook_text(path: Path, worker_id: str) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    replaced = False
    pattern = re.compile(r'WORKER_ID\s*=\s*"[^"]+"')
    for cell in nb.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, str):
            new_source, count = pattern.subn(f'WORKER_ID = "{worker_id}"', source, count=1)
            if count:
                cell["source"] = new_source
                replaced = True
                break
        elif isinstance(source, list):
            joined = "".join(source)
            new_joined, count = pattern.subn(f'WORKER_ID = "{worker_id}"', joined, count=1)
            if count:
                cell["source"] = new_joined.splitlines(keepends=True)
                replaced = True
                break
    if not replaced:
        raise RuntimeError(f"Could not find WORKER_ID assignment in {path}")
    return json.dumps(nb, separators=(",", ":"))


def _jobs_from_plan(plan_path: Path, accounts: list[str], slug: str) -> list[LaunchJob]:
    plan = pd.read_csv(plan_path)
    missing = {"worker_id", "account_username"} - set(plan.columns)
    if missing:
        raise ValueError(f"Worker plan missing columns: {sorted(missing)}")
    jobs: list[LaunchJob] = []
    for username in accounts:
        if username not in ACCOUNT_TOKEN_ENV:
            raise ValueError(f"No token environment mapping for account username {username!r}")
        rows = plan.loc[plan["account_username"].astype(str).eq(username)].head(5)
        if len(rows) < 5:
            raise ValueError(f"Expected at least 5 worker rows for {username}, found {len(rows)}")
        for worker_id in rows["worker_id"].astype(str).tolist():
            jobs.append(
                LaunchJob(
                    username=username,
                    token_env=ACCOUNT_TOKEN_ENV[username],
                    worker_id=worker_id,
                    slug=f"{username}/{slug}",
                )
            )
    return jobs


async def _save_one(
    job: LaunchJob,
    notebook_path: Path,
    title: str,
    dataset_source: str,
    execution_type: str,
    dry_run: bool,
) -> dict[str, Any]:
    text = _read_notebook_text(notebook_path, job.worker_id)
    if dry_run:
        return {
            "worker_id": job.worker_id,
            "username": job.username,
            "slug": job.slug,
            "dry_run": True,
            "text_chars": len(text),
        }

    token = os.environ.get(job.token_env, "")
    if not token.strip():
        raise RuntimeError(f"Missing MCP token env var {job.token_env} for {job.username}")

    request = {
        "slug": job.slug,
        "newTitle": title,
        "text": text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableInternet": True,
        "kernelExecutionType": execution_type,
        "datasetDataSources": [dataset_source],
        "datasetDataSourcesSetter": [dataset_source],
        "hasSlug": True,
        "hasNewTitle": True,
        "hasText": True,
        "hasLanguage": True,
        "hasKernelType": True,
        "hasIsPrivate": True,
        "hasEnableInternet": True,
        "hasKernelExecutionType": True,
    }

    headers = {"Authorization": f"Bearer {token}"}
    async with streamablehttp_client(
        "https://www.kaggle.com/mcp",
        headers=headers,
        timeout=120,
        sse_read_timeout=120,
    ) as (read, write, _get_session_id):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.call_tool("save_notebook", {"request": request})

    content = []
    for item in getattr(response, "content", []) or []:
        text_value = getattr(item, "text", None)
        if text_value is not None:
            try:
                content.append(json.loads(text_value))
            except json.JSONDecodeError:
                content.append(text_value)
    return {
        "worker_id": job.worker_id,
        "username": job.username,
        "slug": job.slug,
        "dry_run": False,
        "response": content,
    }


async def _run_account_chain(
    jobs: list[LaunchJob],
    notebook_path: Path,
    title: str,
    dataset_source: str,
    execution_type: str,
    dry_run: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for job in jobs:
        print(f"Submitting {job.username} {job.worker_id} -> {job.slug}", flush=True)
        result = await _save_one(
            job=job,
            notebook_path=notebook_path,
            title=title,
            dataset_source=dataset_source,
            execution_type=execution_type,
            dry_run=dry_run,
        )
        results.append(result)
    return results


async def _main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    jobs = _jobs_from_plan(args.plan, args.accounts, args.slug)
    by_account: dict[str, list[LaunchJob]] = {}
    for job in jobs:
        by_account.setdefault(job.username, []).append(job)

    account_tasks = [
        _run_account_chain(
            jobs=account_jobs,
            notebook_path=args.notebook,
            title=args.title,
            dataset_source=args.dataset_source,
            execution_type=args.execution_type,
            dry_run=args.dry_run,
        )
        for account_jobs in by_account.values()
    ]
    nested = await asyncio.gather(*account_tasks)
    return [item for group in nested for item in group]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--title", default="OPF AC EV")
    parser.add_argument("--slug", default="opf-ac-ev")
    parser.add_argument(
        "--accounts",
        nargs="+",
        default=["lorcanfloran", "aicreatorgg"],
        help="Kaggle usernames to launch; first five plan rows per account are used.",
    )
    parser.add_argument("--dataset-source", default="lorcanfloran/geas-ussee")
    parser.add_argument(
        "--execution-type",
        default="SaveAndRunAll",
        choices=["SaveAndRunAll", "QuickSave"],
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "digital_twin_outputs"
        / "_manifests"
        / "kaggle_opf_ac_ev_launches"
        / "opf_ac_ev_first_10_launch_report.json",
    )
    args = parser.parse_args()

    results = asyncio.run(_main_async(args))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Wrote report: {args.report}")
    print(json.dumps(results, indent=2, default=str)[:8000])
    failed = [
        r
        for r in results
        if not r.get("dry_run")
        and any(
            isinstance(item, str)
            and ("unauthenticated" in item.lower() or "denied" in item.lower() or "error" in item.lower())
            for item in r.get("response", [])
        )
    ]
    if failed:
        print(f"ERROR: {len(failed)} Kaggle MCP save requests failed; see report above.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
