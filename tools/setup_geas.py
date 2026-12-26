"""Shared interactive and scripted GEAS setup."""
import argparse
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("demo", "runtime", "solver", "segan", "docker-demo", "docker-runtime", "verify", "help")
PROFILES = ("demo", "runtime", "solver-addon", "segan")
COMPOSE = ["docker", "compose", "-f", "docker-compose.advisory.yml", "-f", "docker-compose.restore.yml"]
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
URLS = "Dashboard http://localhost:4174 | Advisory http://localhost:8088 | Support http://localhost:5178 | EV http://localhost:8090"


def run(*cmd, **kwargs):
    subprocess.run(cmd, cwd=ROOT, check=True, **kwargs)


def launch():
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    if not env.get("POSTGRES_PASSWORD") and not Path(".env").exists():
        # Persist the first local database password across Compose restarts.
        run("git", "check-ignore", "-q", ".env")
        with os.fdopen(os.open(".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write("POSTGRES_PASSWORD=" + secrets.token_hex(24) + "\n")
    run(*COMPOSE, "up", "-d", "--wait", "--wait-timeout", "240",
        "advisory-api", "final-twin-support", "evside-api", "dashboard", env=env)
    print(URLS)


def main():
    parser = argparse.ArgumentParser(description="Restore GEAS data. Docker modes also launch the services.")
    parser.add_argument("action", nargs="?", choices=ACTIONS)
    parser.add_argument("target", nargs="?", choices=PROFILES, help="profile for verify (default: demo)")
    parser.add_argument("--dry-run", action="store_true", help="offline plan; no installation")
    parser.add_argument("--local-bundle-dir", type=Path, help="offline source; install pinned tools first")
    args = parser.parse_args()
    interactive = not args.action
    if interactive:
        for i, name in enumerate(ACTIONS, 1):
            print(f"{i}. {name}")
        choice = input("Choose a number or name: ").strip()
        args.action = dict(enumerate(ACTIONS, 1)).get(int(choice)) if choice.isdecimal() else choice
        if args.action not in ACTIONS:
            parser.error("Unknown menu choice")
    if args.action == "help":
        parser.print_help()
        return
    verify = args.action == "verify"
    if args.target and not verify:
        parser.error("Only verify takes a second profile.")
    profile = (args.target or "demo") if verify else args.action.removeprefix("docker-")
    if profile == "solver":
        profile = "solver-addon"
    docker = args.action.startswith("docker-")
    if not shutil.which("git"):
        parser.error("Install Git and use a full clone.")
    if docker and not args.dry_run:
        if not shutil.which("docker"):
            parser.error("Install Docker Desktop or Docker Engine with Compose v2.")
        run("docker", "compose", "version")
        run("docker", "info", stdout=subprocess.DEVNULL)
    if not args.dry_run and Path(sys.prefix).resolve() != PY.parents[1].resolve():
        run(sys.executable, "-m", "pip", "--version")
        if not PY.exists():
            run(sys.executable, "-m", "venv", ".venv")
        if not (ROOT / ".venv/pyvenv.cfg").is_file():
            parser.error("Invalid .venv; create it with python -m venv .venv.")
        cmd = [str(PY), __file__, args.action]
        if args.target:
            cmd.append(args.target)
        if args.local_bundle_dir:
            cmd.extend(["--local-bundle-dir", str(args.local_bundle_dir)])
        run(*cmd)
        return
    if not args.dry_run:
        if not (3, 10) <= sys.version_info[:2] <= (3, 13):
            parser.error("Use a project .venv running Python 3.10-3.13.")
        run(sys.executable, "-m", "pip", "--version")
        if not args.local_bundle_dir and not verify:
            run(sys.executable, "-m", "pip", "install", "-r", "tools/requirements-restore.txt")
    cmd = [sys.executable, "tools/restore_geas_artifacts.py", "--profile", profile]
    if args.local_bundle_dir:
        cmd.extend(["--local-bundle-dir", str(args.local_bundle_dir)])
    if args.dry_run:
        run(*cmd, "--dry-run")
        return
    if not verify:
        if not args.local_bundle_dir:
            from huggingface_hub import get_token
            repo = "GEAS_SEGAN_Reproducibility" if profile == "segan" else "GEAS_Releases"
            if not get_token():
                print(f"Visit https://huggingface.co/datasets/AIsekai/{repo} and choose Agree and access repository.")
                print("SEGAN: instant Name + Email approval. For Releases, wait for access if prompted.")
                raise SystemExit(f"Run hf auth login ({PY.parent / 'hf'} auth login) or set HF_TOKEN and retry.")
        run(*cmd)
    run(*cmd, "--verify-only")
    if profile in ("demo", "runtime") and not verify:
        if docker:
            launch()
        else:
            print(f"Launch with setup.bat docker-{profile} or ./setup.sh docker-{profile}\n{URLS}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ImportError) as exc:
        sys.exit(f"Setup failed: {exc}. Check pip, restore dependencies and Docker for Docker modes.")
