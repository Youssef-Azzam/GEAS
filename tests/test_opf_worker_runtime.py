from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_worker_runner_adds_project_root_before_rq_forks() -> None:
    script = ROOT / "scripts" / "run_opf_fallback_worker.py"
    command = (
        "import runpy,sys,types; "
        "redis=types.ModuleType('redis'); redis.Redis=object; "
        "rq=types.ModuleType('rq'); rq.Queue=object; rq.Worker=object; "
        "sys.modules['redis']=redis; sys.modules['rq']=rq; "
        f"runpy.run_path({str(script)!r}, run_name='worker_import_test'); "
        "from implementation_root.advisory_service.opf_worker import run_fallback_job as func; "
        "assert callable(func)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_worker_image_declares_geopandas_runtime_dependency() -> None:
    requirements = (
        ROOT / "docker" / "opf-fallback-worker-extra-requirements.txt"
    ).read_text(encoding="utf-8")
    assert "geopandas" in {
        line.strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
