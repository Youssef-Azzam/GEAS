from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Runtime Grid EV Advisory install/run toolchain.")
    parser.add_argument("--include-dashboard-build", action="store_true")
    parser.add_argument("--include-ev-side-tests", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    checks: list[dict[str, object]] = []
    checks.extend(_python_import_checks())
    checks.append(_command_check("node", ["node", "--version"]))
    checks.append(_command_check("npm", ["npm", "--version"]))
    checks.append(_tool_presence_check("psql"))
    checks.append(_tool_presence_check("postgres"))
    checks.append(_tool_presence_check("docker"))
    checks.append(_tool_presence_check("winget"))
    checks.append(_tool_presence_check("choco"))
    checks.append(_run_check("runtime_smoke_direct", [str(PYTHON), "scripts/smoke_runtime_advisory.py", "--kind", "safe"]))
    checks.append(_alembic_check())
    if args.include_ev_side_tests:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "EV-side/ev-smart-charging-MARL/ev-smart-charging-MARL/packages/ev_core/src")
        checks.append(
            _run_check(
                "ev_side_runtime_client_tests",
                [
                    str(PYTHON),
                    "-m",
                    "pytest",
                    "EV-side/ev-smart-charging-MARL/ev-smart-charging-MARL/tests/grid_advisory/test_grid_advisory_clients.py",
                    "EV-side/ev-smart-charging-MARL/ev-smart-charging-MARL/tests/config/test_grid_advisory_config.py",
                ],
                env=env,
            )
        )
    if args.include_dashboard_build:
        checks.append(_run_check("dashboard_build", ["npm", "run", "build"], cwd=ROOT / "dashboard"))

    passed = all(bool(check["ok"]) for check in checks if not check.get("optional"))
    result = {"ok": passed, "checks": checks}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for check in checks:
            status = "PASS" if check["ok"] else ("WARN" if check.get("optional") else "FAIL")
            print(f"{status} {check['name']}: {check['detail']}")
        print(f"overall={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def _python_import_checks() -> list[dict[str, object]]:
    modules = [
        "fastapi",
        "pydantic",
        "sqlalchemy",
        "alembic",
        "pandas",
        "pyarrow",
        "requests",
        "uvicorn",
        "implementation_root.advisory_service.app",
    ]
    checks = []
    for module in modules:
        try:
            importlib.import_module(module)
            checks.append({"name": f"python_import:{module}", "ok": True, "detail": "imported"})
        except Exception as exc:
            checks.append({"name": f"python_import:{module}", "ok": False, "detail": repr(exc)})
    return checks


def _command_check(name: str, command: list[str]) -> dict[str, object]:
    resolved = shutil.which(command[0])
    if resolved is None:
        return {"name": name, "ok": False, "detail": f"{command[0]} not on PATH"}
    return _run_check(name, [resolved, *command[1:]])


def _tool_presence_check(command: str) -> dict[str, object]:
    path = shutil.which(command)
    return {
        "name": f"tool:{command}",
        "ok": path is not None,
        "optional": command in {"psql", "postgres", "docker", "winget", "choco"},
        "detail": path or "not on PATH",
    }


def _alembic_check() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="advisory_alembic_") as tmp:
        db_path = Path(tmp) / "verify.sqlite3"
        env = os.environ.copy()
        env["ADVISORY_DATABASE_URL"] = f"sqlite:///{db_path}"
        upgrade = _run_check(
            "alembic_upgrade",
            [str(PYTHON), "-m", "alembic", "-c", "implementation_root/advisory_service/persistence/alembic.ini", "upgrade", "head"],
            env=env,
        )
        if not upgrade["ok"]:
            return upgrade
        downgrade = _run_check(
            "alembic_downgrade",
            [str(PYTHON), "-m", "alembic", "-c", "implementation_root/advisory_service/persistence/alembic.ini", "downgrade", "base"],
            env=env,
        )
        return {
            "name": "alembic_upgrade_downgrade",
            "ok": bool(downgrade["ok"]),
            "detail": "upgrade+downgrade completed" if downgrade["ok"] else downgrade["detail"],
        }


def _run_check(
    name: str,
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd or ROOT),
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )
        output = (completed.stdout + completed.stderr).strip().splitlines()
        detail = output[-1] if output else f"exit={completed.returncode}"
        return {"name": name, "ok": completed.returncode == 0, "detail": detail}
    except Exception as exc:
        return {"name": name, "ok": False, "detail": repr(exc)}


if __name__ == "__main__":
    raise SystemExit(main())
