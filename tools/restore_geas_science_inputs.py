"""Restore only the indexed topology and sequence files for the batch-0 scientific smoke."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

from tools.restore_geas_artifacts import (
    Member,
    archive_entries,
    cached_object,
    digest_field,
    integer,
    matches,
    portable,
    read_json,
    require,
    transfer,
)


def restore(manifest, destination, local_shards):
    require(
        manifest["schema"] == "geas.scientific_smoke_sources.v1",
        "unsupported science source manifest",
    )
    require(
        manifest["remote_repo_id"] == "AIsekai/GEAS_Consolidated_Private",
        "unexpected science source repo",
    )
    require(
        re.fullmatch(r"[0-9a-f]{40}", manifest["remote_revision"]) is not None,
        "science sources require an immutable revision",
    )
    destination.mkdir(parents=True, exist_ok=True)
    locator = dict(manifest, access_class="manual_gated")
    for shard in manifest["shards"]:
        portable(shard["remote_path"])
        integer(shard, "bytes", 1)
        digest_field(shard)
        wanted = {}
        missing = set()
        outputs = set()
        for row in shard["members"]:
            output = portable(row["output"])
            require(
                output.split("/")[0] in {"sequence", "topology"}
                and len(output.split("/")) == 2,
                "invalid science output path",
            )
            member = Member(
                output,
                portable(row["archive_path"]),
                integer(row, "bytes", 1),
                digest_field(row),
            )
            require(
                member.source not in wanted and member.path.casefold() not in outputs,
                "duplicate member",
            )
            wanted[member.source] = member
            outputs.add(member.path.casefold())
            target = destination / member.path
            for path in (target, target.parent):
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                require(
                    not stat.S_ISLNK(info.st_mode)
                    and not getattr(info, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0),
                    "refusing linked target",
                )
            if not matches(target, member.size, member.sha256):
                require(
                    not target.exists(), f"existing science file differs: {member.path}"
                )
                missing.add(member.path)
        if not missing:
            print(f"Verified {shard['task_id']}: all indexed members already present")
            continue
        needed = sum(m.size for m in wanted.values() if m.path in missing)
        require(
            shutil.disk_usage(destination).free >= needed,
            "insufficient output disk space",
        )
        archive = cached_object(locator, shard, "bytes", local_shards)
        with tempfile.TemporaryDirectory(
            prefix=".geas-science-", dir=destination
        ) as tmp:
            stage = Path(tmp)
            seen = set()
            with archive_entries(archive, "tar.zst", None) as entries:
                for name, size, _, regular, read in entries:
                    name = name.removeprefix("./")
                    if name not in wanted:
                        continue
                    member = wanted[name]
                    require(
                        regular and size == member.size and name not in seen,
                        f"invalid indexed member: {name}",
                    )
                    seen.add(name)
                    if member.path not in missing:
                        continue
                    target = stage / member.path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with read() as incoming, target.open("xb") as output_stream:
                        transfer(incoming, output_stream, member)
            require(
                seen == wanted.keys(), "indexed science members absent from archive"
            )
            for relative in sorted(missing):
                target = destination / relative
                target.parent.mkdir(exist_ok=True)
                os.link(stage / relative, target)
        print(
            f"Verified {shard['task_id']} and restored {len(missing)} indexed members"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="private local validation directory"
    )
    parser.add_argument(
        "--local-shards",
        type=Path,
        help="optional directory with downloaded shard objects",
    )
    args = parser.parse_args()
    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "data/manifests/geas-scientific-smoke.sources.json"
    )
    try:
        restore(read_json(manifest_path), args.output.resolve(), args.local_shards)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Science restore failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
