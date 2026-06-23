"""Deploy a dashboard_dist tar.gz archive to the existing single-host deployment.

The script intentionally does not hardcode credentials. It reads
DIGITALTWIN_DEPLOY_HOST / USER / PASSWORD first, then falls back to the local
ssh_run.py helper if present.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
import time
from pathlib import Path

import paramiko


ROOT = Path(__file__).resolve().parents[1]


def _read_local_default(pattern: str, default: str = "") -> str:
    helper = ROOT / "ssh_run.py"
    if not helper.exists():
      return default
    text = helper.read_text(encoding="utf-8", errors="ignore")
    match = re.search(pattern, text)
    return match.group(1) if match else default


def deployment_config() -> tuple[str, str, str, int]:
    host = os.environ.get("DIGITALTWIN_DEPLOY_HOST") or _read_local_default(r'host\s*=\s*"([^"]+)"')
    user = os.environ.get("DIGITALTWIN_DEPLOY_USER") or "root"
    password = os.environ.get("DIGITALTWIN_DEPLOY_PASSWORD") or _read_local_default(
        r'run_ssh_command\(host,\s*22,\s*"root",\s*"([^"]+)"'
    )
    port = int(os.environ.get("DIGITALTWIN_DEPLOY_PORT") or "22")
    if not host or not user or not password:
        raise SystemExit("Missing deployment host/user/password. Set DIGITALTWIN_DEPLOY_* environment variables.")
    return host, user, password, port


def run_remote(client: paramiko.SSHClient, command: str) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(command)
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            out_chunks.append(stdout.channel.recv(4096).decode("utf-8", errors="replace"))
        if stderr.channel.recv_stderr_ready():
            err_chunks.append(stderr.channel.recv_stderr(4096).decode("utf-8", errors="replace"))
        time.sleep(0.1)
    out_chunks.append(stdout.read().decode("utf-8", errors="replace"))
    err_chunks.append(stderr.read().decode("utf-8", errors="replace"))
    return stdout.channel.recv_exit_status(), "".join(out_chunks), "".join(err_chunks)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python tools/deploy_dashboard_dist_archive.py deploy/<archive>.tar.gz", file=sys.stderr)
        return 2
    archive = Path(sys.argv[1]).resolve()
    if not archive.exists():
        print(f"Archive not found: {archive}", file=sys.stderr)
        return 2
    host, user, password, port = deployment_config()
    remote_app = "/opt/digitaltwin/app"
    remote_archive = f"/tmp/{archive.name}"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"Connecting to {user}@{host}:{port}")
    client.connect(hostname=host, port=port, username=user, password=password, timeout=30)
    try:
        print(f"Uploading {archive.name} ({archive.stat().st_size} bytes)")
        sftp = client.open_sftp()
        sftp.put(str(archive), remote_archive)
        sftp.close()

        quoted_archive = shlex.quote(remote_archive)
        command = f"""
set -euo pipefail
cd {shlex.quote(remote_app)}
mkdir -p deploy/backups
backup="deploy/backups/guest-blank-fix-$(date -u +%Y%m%dT%H%M%SZ)"
if [ -d dashboard_dist ]; then cp -a dashboard_dist "$backup"; fi
tar -xzf {quoted_archive} -C .
docker compose -f docker-compose.digitalocean.yml restart dashboard >/tmp/geas_dashboard_restart.log
docker compose -f docker-compose.digitalocean.yml ps dashboard
printf '\\nbackup=%s\\n' "$backup"
"""
        status, out, err = run_remote(client, command)
        if out:
            print(out)
        if err:
            print(err, file=sys.stderr)
        return status
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
