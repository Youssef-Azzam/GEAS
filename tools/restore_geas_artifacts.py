"""Restore a GEAS profile from an digest-pinned lock."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

try:
    import zstandard
except ImportError:
    zstandard = None

PROFILES = ("demo", "runtime", "research", "solver-addon", "segan")
CHUNK = 1024 * 1024
ROOTS = ("data/", "deploy/runtime/", "dashboard/public/data/", "outputs/", "implementation_root/")
BLOCK = re.compile(
    r"(?i)(?:^|/)(?:\.(?:git[^/]*|env[^/]*|cache|aws|ssh|codex|agents)|"
    r"chrome[^/]*profile[^/]*|selenium[^/]*profile[^/]*|mcp_client_runtime[^/]*|"
    r"hf_home|(?:cookies|login data|local state|web data)(?:[-.][^/]*)?|"
    r"kaggle\.json|stored_tokens|credentials[^/]*|restricted[-_]vault[^/]*|"
    r"kaggle_opf_shift_label_workers[^/]*|opf_shift_inline_bundle[^/]*)($|/)"
)
CODE = {".py", ".pyw", ".sh", ".bat", ".cmd", ".ps1", ".exe", ".dll", ".so", ".pyd",
        ".js", ".ts", ".jsx", ".tsx", ".ipynb", ".pem", ".key", ".msi"}
# Files under these roots can be data, but never overwrite the Git-owned registry.
FIXED_DENY = ("outputs/advisory/model_registry/", "data/manifests/",
              "data/remote_artifacts.manifest.json", "data/processed/os_api/london/places_addressbase_probe/")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def portable(value):
    require(isinstance(value, str) and 0 < len(value) <= 4096, "invalid path")
    parts = value.split("/")
    require(all(p not in ("", ".", "..") and not p.endswith((" ", ".")) and
                not re.search(r'[\\:*?"<>|\x00-\x1f]', p) and
                not (os.path.isreserved(p) if hasattr(os.path, "isreserved") and os.name == "nt"
                     else PureWindowsPath(p).is_reserved()) for p in parts), f"unsafe path: {value!r}")
    return value


def key(path):
    return unicodedata.normalize("NFC", path).casefold()


def integer(obj, name, minimum=0):
    value = obj[name]
    require(type(value) is int and value >= minimum, f"invalid {name}")
    return value


def digest_field(obj):
    value = obj["sha256"]
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def object_spec(spec, size_field):
    portable(spec["remote_path"])
    integer(spec, size_field, 1)
    digest_field(spec)


def load_lock(path, profile):
    lock = read_json(path)
    if profile == "segan":
        require(lock["schema"] == "geas.direct_files.v1" and lock["profile"] == profile
                and lock["remote_repo_id"] == "AIsekai/GEAS_SEGAN_Reproducibility"
                and lock["access_class"] == "gated_auto"
                and re.fullmatch("[0-9a-f]{40}", lock["remote_revision"])
                and lock["bundle"]["format"] == "direct", "invalid SEGAN lock")
        members = validate_members(lock, lock["members"])
        require(len(members) == 11 and all(m.source == m.path for m in members),
                "expected eleven verbatim SEGAN files")
        return lock
    require(lock["schema"] == "geas.artifact_profile_lock.v1", "unsupported lock schema")
    require(lock["profile"] == profile and profile in PROFILES, "wrong profile")
    for field in ("compatible_code_commit", "remote_revision"):
        require(isinstance(lock[field], str) and re.fullmatch("[0-9a-f]{40}", lock[field]), f"{field} must be an immutable commit")
    for field in ("compatible_code_tag", "release_version", "access_class"):
        require(isinstance(lock[field], str) and lock[field].strip(), f"missing {field}")
    require(isinstance(lock["remote_repo_id"], str) and
            re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", lock["remote_repo_id"]), "invalid remote repo")
    require(isinstance(lock["closure_verification"], dict) and lock["closure_verification"].get("passed") is True,
            "release closure has not passed")
    require(isinstance(lock["checkpoint_opcode_audits"], list), "missing checkpoint audit record")
    require(all(isinstance(audit, dict) and audit.get("passed") is True
                for audit in lock["checkpoint_opcode_audits"]), "checkpoint opcode audit did not pass")
    require(isinstance(lock["forbidden_targets"], list), "invalid forbidden targets")
    for name in lock["forbidden_targets"]:
        require(isinstance(name, str), "invalid forbidden target")
        portable(name.rstrip("/"))
    bundle = lock["bundle"]
    object_spec(bundle, "compressed_bytes")
    require(bundle["format"] in ("tar.zst", "zip", "raw"), "unsupported bundle format")
    integer(bundle, "expanded_bytes")
    count = integer(bundle, "member_count", 1)
    integer(bundle, "peak_scratch_bytes_estimate", 1)
    manifest = lock["member_manifest"]
    object_spec(manifest, "bytes")
    require(manifest["format"] == "jsonl.zst", "unsupported member manifest format")
    require(integer(manifest, "rows", 1) == count, "inconsistent manifest row count")
    if profile != "research" and lock["access_class"] != "offline_fixture":
        require(lock["remote_repo_id"] == "AIsekai/GEAS_Releases", "runtime bundles must use the reviewed release repository")
        prefix = f"Releases/{lock['compatible_code_tag']}/{lock['release_version']}/{profile}/"
        require(all(spec["remote_path"].startswith(prefix) for spec in (bundle, manifest)),
                "object path is outside the pinned profile release")
    if "members" in lock:
        validate_members(lock, lock["members"])
    return lock


@dataclass(frozen=True)
class Member:
    path: str
    source: str
    size: int
    sha256: str


def validate_members(lock, rows):
    require(isinstance(rows, list), "invalid members")
    denied = [key(x.rstrip("/")) for x in (*FIXED_DENY, *lock["forbidden_targets"])]
    sources, destinations = set(), set()
    members = []
    for row in rows:
        dest = portable(row["destination_path"])
        source = portable(row.get("archive_path", dest))
        dest_key = key(dest)
        require(dest_key.startswith(("extra/", "revision_outputs/", "hf_audit/") if lock["profile"] == "segan" else ROOTS), f"destination outside data roots: {dest}")
        require(not any(dest_key == p or dest_key.startswith(p + "/") for p in denied)
                and not BLOCK.search(dest) and Path(dest).suffix.casefold() not in CODE,
                f"forbidden target: {dest}")
        require(dest_key not in destinations and key(source) not in sources, f"duplicate member: {dest}")
        destinations.add(dest_key)
        sources.add(key(source))
        size, sha = integer(row, "bytes"), digest_field(row)
        if Path(dest).name == "maskable_ppo_feeder_station_selector.zip":
            require(any(a.get("file") == Path(dest).name and a.get("sha256") == sha
                        and a.get("bytes") == size and type(a.get("streams_scanned")) is int
                        and a["streams_scanned"] > 0 for a in lock["checkpoint_opcode_audits"]),
                    f"checkpoint lacks matching opcode audit evidence: {dest}")
        members.append(Member(dest, source, size, sha))
    for paths in (destinations, sources):
        for path in paths:
            require(not any(parent.as_posix() in paths for parent in PurePosixPath(path).parents),
                    f"file/directory collision: {path}")
    bundle = lock["bundle"]
    require(len(members) == bundle["member_count"] and sum(m.size for m in members) == bundle["expanded_bytes"],
            "member totals differ from lock")
    require(bundle["format"] != "raw" or len(members) == 1, "raw requires exactly one member")
    return members


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def checkout_paths(root, lock, reviewed_code_commit=None):
    require(Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").strip())).resolve() == root,
            "project root must be the checkout root")
    anchor = lock["compatible_code_commit"]
    # The catalog can declare a separately reviewed base for this exact lock digest.
    code_base = reviewed_code_commit if reviewed_code_commit is not None else anchor
    require(isinstance(code_base, str) and re.fullmatch("[0-9a-f]{40}", code_base),
            "catalog reviewed code commit must be an immutable commit")
    result = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", code_base, "HEAD"],
                            check=False, capture_output=True)
    require(result.returncode == 0, "checkout does not descend from the reviewed code commit")
    if lock["profile"] != "segan":
        tag = lock["compatible_code_tag"]
        ref = f"refs/tags/{tag}"
        require(subprocess.run(["git", "check-ref-format", ref], check=False, capture_output=True).returncode == 0,
                "invalid compatible code tag")
        proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", ref + "^{commit}"],
                              check=False, capture_output=True)
        if proc.returncode == 0:
            require(proc.stdout.decode().strip() == anchor, "compatible code tag does not point to lock anchor")
    # Include both HEAD and index so staging a tracked deletion cannot weaken the guard.
    paths = git(root, "ls-files", "-z") + git(root, "ls-tree", "-rz", "--name-only", "HEAD")
    return {key(os.fsdecode(p)) for p in paths.split(b"\0") if p}


def protect(root, member, tracked, tracked_parents):
    dest = root / member.path
    folded = key(member.path)
    require(folded not in tracked and folded not in tracked_parents and
            not any(key(p.relative_to(root).as_posix()) in tracked for p in dest.parents if p != root and root in p.parents),
            f"Git-tracked path collision: {member.path}")
    for p in (dest, *(p for p in dest.parents if root in p.parents)):
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode) and
                not getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0),
                f"link or reparse point in destination: {p}")
        require(stat.S_ISREG(info.st_mode) if p == dest else stat.S_ISDIR(info.st_mode),
                f"unexpected destination type: {p}")
    return dest


def matches(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
        return digest.hexdigest() == sha


def cached_object(lock, spec, size_field, folder):
    if folder is not None:
        candidate = folder / spec["remote_path"]
        if not candidate.is_file():
            candidate = folder / Path(spec["remote_path"]).name
        require(candidate.resolve().is_relative_to(folder.resolve()), "offline object outside bundle directory")
    else:
        require(lock["access_class"] != "offline_fixture", "synthetic locks require an offline bundle directory")
        from huggingface_hub import hf_hub_download

        try:
            candidate = Path(hf_hub_download(repo_id=lock["remote_repo_id"], repo_type="dataset",
                                            revision=lock["remote_revision"], filename=spec["remote_path"]))
        except Exception:
            raise ValueError(f"Download failed. Check connectivity and access at "
                             f"https://huggingface.co/datasets/{lock['remote_repo_id']} "
                             "then run hf auth login or set HF_TOKEN.") from None
    require(matches(candidate, spec[size_field], spec["sha256"]), f"object size/SHA-256 mismatch: {spec['remote_path']}")
    return candidate


def read_members(lock, folder, cached=None):
    spec = lock["member_manifest"]
    path = Path(cached) if cached else cached_object(lock, spec, "bytes", folder)
    if cached:
        require(matches(path, spec["bytes"], spec["sha256"]), "cached manifest mismatch")
    rows = []
    with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        buffered = io.BufferedReader(stream)
        while line := buffered.readline(65537):
            require(len(line) <= 65536 and len(rows) < spec["rows"], "member manifest exceeds lock limits")
            rows.append(json.loads(line))
    external = validate_members(lock, rows)
    if "members" in lock:
        require({m.path: m for m in external} == {m.path: m for m in validate_members(lock, lock["members"])},
                "inline and external member manifests differ")
    return external


def transfer(source, output, member):
    digest = hashlib.sha256()
    remaining = member.size
    while remaining:
        data = source.read(min(CHUNK, remaining))
        require(data, f"truncated member: {member.path}")
        if output is not None:
            output.write(data)
        digest.update(data)
        remaining -= len(data)
    require(not source.read(1) and digest.hexdigest() == member.sha256, f"member size/SHA-256 mismatch: {member.path}")


@contextmanager
def archive_entries(path, fmt, members):
    """Yield entry metadata and a stream factory. Never extract archive paths directly."""
    if fmt == "tar.zst":
        with (path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream,
              tarfile.open(fileobj=stream, mode="r|") as tar):
            yield ((m.name, m.size, m.isdir(), m.isfile(), lambda m=m: tar.extractfile(m)) for m in tar)
    elif fmt == "zip":
        with zipfile.ZipFile(path) as archive:
            def entries():
                for m in archive.infolist():
                    mode = stat.S_IFMT(m.external_attr >> 16)
                    directory = m.is_dir()
                    allowed = (0, stat.S_IFDIR if directory else stat.S_IFREG)
                    require(mode in allowed and not m.flag_bits & 1, f"unsupported ZIP entry: {m.filename}")
                    yield m.filename, m.file_size, directory, not directory, lambda m=m: archive.open(m)
            yield entries()
    else:
        yield iter([(members[0].source, path.stat().st_size, False, True, lambda: path.open("rb"))])


def stage_archive(path, fmt, members, staging, missing):
    wanted = {m.source: m for m in members}
    parents = {p.as_posix() for m in members for p in Path(m.source).parents if p != Path(".")}
    seen = set()
    directories = set()
    with archive_entries(path, fmt, members) as entries:
        for name, size, directory, regular, open_member in entries:
            name = portable(name.removesuffix("/") if directory else name)
            if directory:
                require(name in parents and name not in directories and size == 0, f"unexpected directory: {name}")
                directories.add(name)
                continue
            require(regular and name in wanted and name not in seen, f"unexpected or duplicate archive entry: {name}")
            member = wanted[name]
            require(size == member.size, f"wrong declared size: {name}")
            target = staging / member.path
            with open_member() as source:
                if member.path in missing:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as output:
                        transfer(source, output, member)
                else:
                    transfer(source, None, member)
            seen.add(name)
    require(seen == wanted.keys(), "bundle missing locked members")


def catalog_profile(root, profile):
    catalog = read_json(root / "data/remote_artifacts.manifest.json")
    require(catalog["schema"] == "grid_ev_remote_artifacts.v3", "unsupported profile catalog")
    entry = catalog["profiles"][profile]
    require(entry["status"] == "ready", f"{profile} is pending verified Notebook 06 release locks")
    path = root / f"data/manifests/geas-{profile}.lock.json"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest_field(entry), "profile lock SHA-256 mismatch")
    return path, entry.get("reviewed_code_commit")


def lookup_catalog(root, profile):
    return catalog_profile(root, profile)[0]


def restore(root, profile, lock_path=None, folder=None, verify_only=False, dry_run=False):
    root = root.resolve(strict=True)
    if lock_path is None:
        lock_path, reviewed_code_commit = catalog_profile(root, profile)
    else:
        reviewed_code_commit = None
    lock = load_lock(lock_path, profile)
    tracked = checkout_paths(root, lock, reviewed_code_commit)
    tracked_parents = {p.as_posix() for name in tracked for p in PurePosixPath(name).parents}
    direct = profile == "segan"
    bundle = lock["bundle"]
    report = {"profile": profile, "release": lock["release_version"], "revision": lock["remote_revision"],
              "compressed_bytes": bundle["compressed_bytes"], "expanded_bytes": bundle["expanded_bytes"],
              "member_count": bundle["member_count"],
              "scratch_estimate": bundle["peak_scratch_bytes_estimate"]}
    if dry_run:
        return report | {"status": "planned"}
    require(direct or zstandard is not None, "Install tools/requirements-restore.txt before archive restore")
    if not verify_only and folder is None:
        require(lock["access_class"] != "offline_fixture", "synthetic locks require an offline bundle directory")
    if not verify_only:
        def check_cache(needed):
            from huggingface_hub.constants import HF_HUB_CACHE

            cache = Path(HF_HUB_CACHE).expanduser()
            while not cache.exists():
                cache = cache.parent
            reserve = max(bundle["peak_scratch_bytes_estimate"] - bundle["compressed_bytes"] -
                          bundle["expanded_bytes"], 0)
            local, transfer_bytes = needed
            if os.stat(cache).st_dev == os.stat(root).st_dev:
                require(shutil.disk_usage(cache).free >= reserve + local + transfer_bytes, "insufficient disk space")
            else:
                require(shutil.disk_usage(root).free >= reserve + local, "insufficient destination disk space")
                require(shutil.disk_usage(cache).free >= transfer_bytes, "insufficient download cache disk space")

        if folder is None and not direct:
            check_cache((0, lock["member_manifest"]["bytes"]))
    cached = None
    if verify_only and folder is None and "members" not in lock:
        from huggingface_hub import try_to_load_from_cache

        filename = lock["member_manifest"]["remote_path"]
        cached = try_to_load_from_cache(lock["remote_repo_id"], filename, repo_type="dataset",
                                       revision=lock["remote_revision"])
        require(isinstance(cached, str), "offline verification needs a cached manifest or --local-bundle-dir")
    members = (validate_members(lock, lock["members"]) if direct or (verify_only and folder is None)
               else read_members(lock, folder, cached))
    missing = set()
    for m in members:
        dest = protect(root, m, tracked, tracked_parents)
        if matches(dest, m.size, m.sha256):
            continue
        require(not dest.exists(), f"existing file differs from release: {m.path}")
        missing.add(m.path)
    if verify_only:
        require(not missing, f"{len(missing)} locked files are missing")
        return report | {"status": "verified"}
    if not missing:
        return report | {"status": "already verified", "installed": 0}
    required_space = sum(m.size for m in members if m.path in missing)
    if folder is None:
        check_cache((required_space, bundle["compressed_bytes"]))
    else:
        require(shutil.disk_usage(root).free >= required_space, "insufficient destination disk space")
    with tempfile.TemporaryDirectory(prefix=".geas-restore-", dir=root) as directory:
        staging = Path(directory)
        if direct:
            for m in members:
                if m.path not in missing:
                    continue
                spec = {"remote_path": m.path, "sha256": m.sha256, "bytes": m.size}
                path = cached_object(lock, spec, "bytes", folder)
                target = staging / m.path
                target.parent.mkdir(parents=True, exist_ok=True)
                with path.open("rb") as src, target.open("xb") as dst:
                    transfer(src, dst, m)
        else:
            source = cached_object(lock, bundle, "compressed_bytes", folder)
            stage_archive(source, bundle["format"], members, staging, missing)
        installed = []
        try:
            for m in members:
                dest = protect(root, m, tracked, tracked_parents)
                if m.path in missing:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # Atomic no-clobber install on the same filesystem, including Windows NTFS.
                    os.link(staging / m.path, dest)
                    installed.append((staging / m.path, dest))
                else:
                    require(matches(dest, m.size, m.sha256), f"existing file changed during restore: {m.path}")
        except BaseException:
            for original, dest in reversed(installed):
                if dest.exists() and os.path.samefile(original, dest):
                    dest.unlink()
            raise
    return report | {"status": "restored", "installed": len(missing)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--profile", choices=PROFILES, default="demo")
    parser.add_argument("--lock", type=Path, help="explicit owner-reviewed lock")
    parser.add_argument("--local-bundle-dir", type=Path, help="offline source for both locked objects")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--dry-run", action="store_true")
    flags.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    try:
        print(json.dumps(restore(args.project_root, args.profile, args.lock, args.local_bundle_dir,
                                 args.verify_only, args.dry_run), indent=2))
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError, tarfile.TarError,
            zipfile.BadZipFile, getattr(zstandard, "ZstdError", ValueError)) as exc:
        print(f"GEAS restore failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
