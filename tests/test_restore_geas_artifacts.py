"""Offline Notebook 06 contract fixtures and restore regressions."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest
import zstandard

from tools import restore_geas_artifacts as restore_cli

ASSET = "deploy/runtime/final-twin-v3/manifest.json"
PAYLOAD = b'{"synthetic":true}\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode().strip()


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    git(root, "init", "-q")
    (root / "README.md").write_text("fixture\n", encoding="utf-8")
    git(root, "add", "README.md")
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "fixture")
    folder = tmp_path / "local"
    folder.mkdir()
    return root, folder


def write_fixture(root, folder, fmt="tar.zst", profile="demo", rows=None, entries=None):
    rows = rows or [{"destination_path": ASSET, "bytes": len(PAYLOAD), "sha256": sha(PAYLOAD), "transformed": False}]
    entries = [(ASSET, PAYLOAD)] if entries is None else entries
    stream = io.BytesIO()
    if fmt == "zip":
        with zipfile.ZipFile(stream, "w") as package:
            for name, data in entries:
                package.writestr(name, data)
    elif fmt == "tar.zst":
        with tarfile.open(fileobj=stream, mode="w") as package:
            for name, data in entries:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                package.addfile(info, io.BytesIO(data))
        stream = io.BytesIO(zstandard.ZstdCompressor().compress(stream.getvalue()))
    else:
        stream.write(entries[0][1])
    archive = stream.getvalue()
    manifest = zstandard.ZstdCompressor().compress(b"".join((json.dumps(row) + "\n").encode() for row in rows))
    (folder / "bundle").write_bytes(archive)
    (folder / "members.jsonl.zst").write_bytes(manifest)
    lock = {
        "schema": "geas.artifact_profile_lock.v1", "profile": profile,
        "compatible_code_tag": "v2.0.0-alpha.4", "compatible_code_commit": git(root, "rev-parse", "HEAD"),
        "remote_repo_id": "offline-fixture/geas", "remote_revision": "0" * 40,
        "access_class": "offline_fixture", "release_version": "synthetic",
        "forbidden_targets": [".git/", ".github/"],
        "bundle": {"remote_path": "Releases/fixture/bundle", "format": fmt,
                   "compressed_bytes": len(archive), "sha256": sha(archive), "member_count": len(rows),
                   "expanded_bytes": sum(row["bytes"] for row in rows), "peak_scratch_bytes_estimate": 1048576},
        "member_manifest": {"remote_path": "Releases/fixture/members.jsonl.zst", "format": "jsonl.zst",
                            "bytes": len(manifest), "sha256": sha(manifest), "rows": len(rows)},
        "closure_verification": {"passed": True}, "checkpoint_opcode_audits": [],
    }
    if profile in ("demo", "solver-addon"):
        lock["members"] = rows
    path = folder / f"geas-{profile}.lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return path


@pytest.mark.parametrize("fmt,profile", [("tar.zst", "demo"), ("tar.zst", "runtime"),
                                         ("zip", "solver-addon"), ("raw", "research")])
def test_restore_and_content_resume(setup, fmt, profile):
    root, folder = setup
    lock = write_fixture(root, folder, fmt, profile)
    r = restore_cli.restore
    assert r(root, profile, lock, folder, dry_run=True)["status"] == "planned"
    assert r(root, profile, lock, folder)["installed"] == 1
    assert (root / ASSET).read_bytes() == PAYLOAD
    assert r(root, profile, lock, folder, verify_only=True)["status"] == "verified"
    assert r(root, profile, lock, folder)["installed"] == 0
    (root / ASSET).unlink()
    with pytest.raises(ValueError, match="locked files are missing"):
        r(root, profile, lock, folder, verify_only=True)
    assert r(root, profile, lock, folder)["installed"] == 1
    (root / ASSET).write_bytes(b"local edit")
    with pytest.raises(ValueError, match="existing file differs"):
        r(root, profile, lock, folder)
    assert (root / ASSET).read_bytes() == b"local edit"


@pytest.mark.parametrize("filename", ["bundle", "members.jsonl.zst"])
def test_object_digest_required(setup, filename):
    root, folder = setup
    lock = write_fixture(root, folder)
    p = folder / filename
    data = p.read_bytes()
    p.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match="object size/SHA-256"):
        restore_cli.restore(root, "demo", lock, folder)
    assert not (root / ASSET).exists()


def test_bad_later_member_leaves_nothing_installed(setup):
    root, folder = setup
    other = "data/geas/second.json"
    lock = write_fixture(root, folder, rows=[
        {"destination_path": ASSET, "bytes": len(PAYLOAD), "sha256": sha(PAYLOAD)},
        {"destination_path": other, "bytes": 3, "sha256": sha(b"yes")},
    ], entries=[(ASSET, PAYLOAD), (other, b"bad")])
    with pytest.raises(ValueError, match="member size/SHA-256"):
        restore_cli.restore(root, "demo", lock, folder)
    assert not (root / ASSET).exists()
    assert not (root / other).exists()


@pytest.mark.parametrize("bad", ["../outside.json", "/outside.json", "data/PAYLOAD:other",
                                 "data/CON.txt", "outputs/chrome_dashboard_profile_authed/file.json",
                                 "data/mcp_client_runtime_py312/file.json", "data/.git/config"])
def test_destination_policy(setup, bad):
    root, folder = setup
    lock = write_fixture(root, folder, rows=[{"destination_path": bad, "bytes": 0, "sha256": sha(b"")}])
    with pytest.raises(ValueError, match="unsafe path|forbidden target"):
        restore_cli.restore(root, "demo", lock, folder)


def test_track_head_even_when_removed_from_index(setup):
    root, folder = setup
    p = root / ASSET
    p.parent.mkdir(parents=True)
    p.write_bytes(PAYLOAD)
    git(root, "add", ASSET)
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "tracked asset")
    git(root, "rm", "--cached", ASSET)
    lock = write_fixture(root, folder)
    with pytest.raises(ValueError, match="Git-tracked path collision"):
        restore_cli.restore(root, "demo", lock, folder)


def test_undeclared_member_and_wrong_pin(setup):
    root, folder = setup
    lock = write_fixture(root, folder, entries=[(ASSET, PAYLOAD), ("data/extra.json", b"extra")])
    with pytest.raises(ValueError, match="unexpected or duplicate"):
        restore_cli.restore(root, "demo", lock, folder)
    assert not (root / ASSET).exists()
    obj = json.loads(lock.read_text(encoding="utf-8"))
    obj["remote_revision"] = "main"
    lock.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable commit"):
        restore_cli.restore(root, "demo", lock, folder)


def test_inline_manifest_cannot_disagree(setup):
    root, folder = setup
    lock = write_fixture(root, folder)
    data = json.loads(lock.read_text(encoding="utf-8"))
    data["members"][0]["sha256"] = sha(b"wrong")
    lock.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="inline and external"):
        restore_cli.restore(root, "demo", lock, folder)


def test_case_collision(setup):
    root, folder = setup
    rows = [{"destination_path": name, "bytes": 0, "sha256": sha(b"")} for name in (ASSET, ASSET.upper())]
    lock = write_fixture(root, folder, rows=rows)
    with pytest.raises(ValueError, match="duplicate member"):
        restore_cli.restore(root, "demo", lock, folder)


def test_checkpoint_audit_is_bound_to_exact_bytes(setup):
    root, folder = setup
    checkpoint = "outputs/evside_portable_context_exports/maskable_ppo_feeder_station_selector.zip"
    lock = write_fixture(root, folder, rows=[{
        "destination_path": checkpoint, "bytes": 1, "sha256": sha(b"x"),
    }])
    obj = json.loads(lock.read_text(encoding="utf-8"))
    obj["checkpoint_opcode_audits"] = [{
        "file": checkpoint.split("/")[-1], "bytes": 1, "sha256": sha(b"y"),
        "passed": True, "streams_scanned": 1,
    }]
    lock.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks matching opcode audit"):
        restore_cli.load_lock(lock, "demo")


def test_pending_profile_can_never_download(setup):
    root, _ = setup
    (root / "data").mkdir()
    (root / "data/remote_artifacts.manifest.json").write_text(json.dumps({
        "schema": "grid_ev_remote_artifacts.v3", "profiles": {"demo": {"status": "pending"}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="pending verified"):
        restore_cli.restore(root, "demo")


def test_reject_insufficient_disk_before_writing(setup, monkeypatch):
    root, folder = setup
    lock = write_fixture(root, folder)
    usage = restore_cli.shutil.disk_usage(root)
    monkeypatch.setattr(restore_cli.shutil, "disk_usage", lambda _: usage._replace(free=0))
    with pytest.raises(ValueError, match="insufficient destination"):
        restore_cli.restore(root, "demo", lock, folder)
    assert not (root / ASSET).exists()


def test_reject_zip_symlink(setup):
    root, folder = setup
    lock = write_fixture(root, folder, "zip")
    with zipfile.ZipFile(folder / "bundle", "w") as archive:
        info = zipfile.ZipInfo(ASSET)
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        archive.writestr(info, PAYLOAD)
    data = json.loads(lock.read_text(encoding="utf-8"))
    payload = (folder / "bundle").read_bytes()
    data["bundle"].update(compressed_bytes=len(payload), sha256=sha(payload))
    lock.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported ZIP entry"):
        restore_cli.restore(root, "demo", lock, folder)
    assert not (root / ASSET).exists()


def test_catalog_review_is_bound_to_lock_digest(setup):
    root, folder = setup
    lock = write_fixture(root, folder)
    payload = json.loads(lock.read_bytes())
    actual_base = payload["compatible_code_commit"]
    payload["compatible_code_commit"] = "1" * 40
    data = json.dumps(payload).encode()
    path = root / "data/manifests/geas-demo.lock.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    catalog = root / "data/remote_artifacts.manifest.json"
    catalog.write_text(json.dumps({
        "schema": "grid_ev_remote_artifacts.v3",
        "profiles": {"demo": {"status": "ready", "sha256": sha(data), "reviewed_code_commit": actual_base}},
    }), encoding="utf-8")

    assert restore_cli.restore(root, "demo", dry_run=True)["status"] == "planned"
    with pytest.raises(ValueError, match="does not descend"):
        restore_cli.restore(root, "demo", lock_path=path, dry_run=True)
    path.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="profile lock SHA-256 mismatch"):
        restore_cli.restore(root, "demo", dry_run=True)


def test_segan_offline_installer(setup):
    root, folder = setup
    repo = Path(__file__).resolve().parents[1]
    for name in ("tools/restore_geas_artifacts.py", "tools/setup_geas.py", "setup.sh", "setup.bat"):
        (root / name).parent.mkdir(exist_ok=True)
        shutil.copy2(repo / name, root / name)
    path = root / "data/manifests/geas-segan.lock.json"
    path.parent.mkdir(parents=True)
    lock = json.loads((repo / path.relative_to(root)).read_bytes())
    lock["compatible_code_commit"] = git(root, "rev-parse", "HEAD")
    for m in lock["members"]:
        source = folder / m["destination_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(PAYLOAD)
        m.update(bytes=len(PAYLOAD), sha256=sha(PAYLOAD))
    lock["bundle"]["expanded_bytes"] = len(PAYLOAD) * 11
    path.write_text(json.dumps(lock))
    (root / "data/remote_artifacts.manifest.json").write_text(json.dumps({
        "schema": "grid_ev_remote_artifacts.v3",
        "profiles": {"segan": {"status": "ready", "sha256": sha(path.read_bytes())}},
    }))
    first = root / lock["members"][0]["destination_path"]
    source.write_bytes(b"x" * len(PAYLOAD))
    with pytest.raises(ValueError, match="SHA-256"):
        restore_cli.restore(root, "segan", folder=folder)
    assert not first.exists()
    source.write_bytes(PAYLOAD)
    subprocess.run([sys.executable, "-m", "venv", ".venv"], cwd=root, check=True)
    cmd = ["cmd", "/c", "setup.bat"] if os.name == "nt" else ["bash", "setup.sh"]
    subprocess.run([*cmd, "segan", "--local-bundle-dir", str(folder)], cwd=root, check=True)
    subprocess.run([*cmd, "verify", "segan"], cwd=root, check=True)
    assert first.read_bytes() == PAYLOAD
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        restore_cli.restore(root, "segan", verify_only=True)
    git(root, "add", "-f", lock["members"][0]["destination_path"])
    with pytest.raises(ValueError, match="Git-tracked"):
        restore_cli.restore(root, "segan", folder=folder)
    assert first.read_bytes() == b"changed"
