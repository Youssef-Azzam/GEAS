"""Fail closed when the Git publication candidate violates release policy."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

DEFAULT_MAX_MIB = 50
TEXT_SCAN_LIMIT = 8 * 1024 * 1024
ALLOWED_DOTENV = {".env.example"}
BANNED_FILENAMES = {
    "credentials.json",
    "token.json",
    "cookies",
    "cookies-journal",
    "login data",
    "storage-state.json",
    "storagestate.json",
}
BANNED_SUFFIXES = {".key", ".p12", ".pfx", ".pem"}
SECRET_PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_" + r"[A-Za-z0-9]{20,}\b"),
    "GitHub token": re.compile(r"\bgh" + r"[pousr]_[A-Za-z0-9_]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA" + r"[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
PERSONAL_PATH_PATTERNS = {
    "Windows user profile": re.compile(r"[A-Za-z]:\\Users\\[^\\\r\n\t\"']+", re.IGNORECASE),
    "project workstation path": re.compile(r"A:\\coding\\Projects\\", re.IGNORECASE),
}


def _candidate_paths(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return [root / raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw]


def _read_text(path: Path) -> str | None:
    if path.stat().st_size > TEXT_SCAN_LIMIT:
        return None
    data = path.read_bytes()
    if b"\0" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def _validate_profiles(root: Path, manifest: dict, errors: list[str]) -> None:
    from tools.restore_geas_artifacts import PROFILES, load_lock, lookup_catalog

    profiles = manifest.get("profiles")
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILES):
        errors.append("incorrect artifact profile catalog")
        return
    for profile in PROFILES:
        entry = profiles[profile]
        relative = f"data/manifests/geas-{profile}.lock.json"
        if not isinstance(entry, dict) or entry.get("lock_path") != relative:
            errors.append(f"{profile}: incorrect profile lock path")
            continue
        if entry.get("status") == "pending":
            if (root / relative).exists():
                errors.append(f"{profile}: pending profile must not ship a lock")
        elif entry.get("status") == "ready":
            try:
                lock = load_lock(lookup_catalog(root, profile), profile)
                if lock["access_class"] == "offline_fixture":
                    errors.append(f"{profile}: cannot release a fixture lock")
            except (ValueError, OSError, TypeError, KeyError) as exc:
                errors.append(f"{profile}: invalid profile lock ({type(exc).__name__})")
        else:
            errors.append(f"{profile}: invalid availability status")


def _validate_manifest(root: Path, errors: list[str]) -> None:
    path = root / "data" / "remote_artifacts.manifest.json"
    if not path.is_file():
        errors.append("missing data/remote_artifacts.manifest.json")
        return
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid remote artifact manifest: {exc}")
        return
    if manifest.get("schema") != "grid_ev_remote_artifacts.v3":
        errors.append("remote artifact catalog must use grid_ev_remote_artifacts.v3")
    _validate_profiles(root, manifest, errors)
    for artifact in manifest.get("artifacts", []):
        artifact_id = artifact.get("artifact_id", "<unnamed>")
        restore = artifact.get("local_restore_path")
        if not restore or PurePosixPath(restore).is_absolute() or ".." in PurePosixPath(restore).parts:
            errors.append(f"{artifact_id}: restore path must be project-relative")
        status = artifact.get("publication_status")
        if status == "published":
            if not artifact.get("remote_uri") or not artifact.get("remote_revision"):
                errors.append(f"{artifact_id}: published artifact needs a URI and pinned revision")
        elif status == "bundled":
            bundle_path = root / PurePosixPath(restore)
            if not bundle_path.exists():
                errors.append(f"{artifact_id}: bundled path does not exist")
        elif status != "not_published":
            errors.append(f"{artifact_id}: unknown publication_status {status!r}")


def verify(root: Path, max_mib: int) -> list[str]:
    errors: list[str] = []
    max_bytes = max_mib * 1024 * 1024
    for path in _candidate_paths(root):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        lower_name = path.name.lower()
        if lower_name.startswith(".env") and lower_name not in ALLOWED_DOTENV:
            errors.append(f"credential file is publishable: {rel}")
        if lower_name in BANNED_FILENAMES or path.suffix.lower() in BANNED_SUFFIXES:
            errors.append(f"sensitive file type is publishable: {rel}")
        if path.stat().st_size > max_bytes:
            errors.append(f"file exceeds {max_mib} MiB: {rel}")
        text = _read_text(path)
        if text is None:
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label} pattern found in {rel}")
        if rel != "scripts/verification/verify_public_release.py":
            for label, pattern in PERSONAL_PATH_PATTERNS.items():
                if pattern.search(text):
                    errors.append(f"{label} found in {rel}")
    _validate_manifest(root, errors)
    return sorted(set(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-file-mib", type=int, default=DEFAULT_MAX_MIB)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    root = Path(__file__).resolve().parents[2]
    errors = verify(root, args.max_file_mib)
    if errors:
        print("Public release verification failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    count = len(_candidate_paths(root))
    print(f"Public release verification passed for {count} candidate paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
