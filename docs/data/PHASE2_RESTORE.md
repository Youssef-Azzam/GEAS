# Phase 2 artifact restore

A GEAS checkout carries the code and the data catalog. Hugging Face carries the versioned packs. This integration branch keeps the four profiles pending until the owner hands over verified immutable release locks. The old public Phase 1 pin and the pre-scrub Archive 8 shards are not valid restore sources. No data is downloaded by cloning, building application images or running ordinary pull request checks.

## Release handoff

Antigravity's Notebook 06 builds the data packs. Place reviewed locks at data/manifests/geas-demo.lock.json, geas-runtime.lock.json and geas-solver-addon.lock.json. The research lock remains pending until a specific, repaired research preset is selected and packaged. The restorer supports single tar.zst, ZIP and raw objects, not an unbounded research index. In the profile catalog set each admitted profile to ready with the SHA-256 of the checked-in lock. The lock must use schema geas.artifact_profile_lock.v1 and pin the bundle upload commit. Pending profiles have no default online fallback.

Check that the code compatibility commit is the reviewed base in the checkout's ancestry. If the named compatibility tag exists, it must point to that base. Notebook 06 currently emits compatible code tag v2.0.0-alpha.4 and an explicit commit. Reconcile that release label before production publication. A descendant checkout is required because it adds the restorer and the reviewed lock itself. Use full Git history when verifying the lock.

Use restricted access to AIsekai/GEAS_Releases for clean-room tests. Pass a scoped read token through HF_TOKEN for the download step. Leave all legacy repositories untouched until clean-room testing passes and the owner reviews their individual dispositions. Do not point the profile catalog at the previous local review packages or at the revoked Archive 8 objects.

## Restore

Run from the root of a fresh checkout. Install tools/requirements-restore.txt, then select **one** of demo or runtime. They are separate profiles. Use a separate checkout when switching to a profile whose files have different hashes. A conflicting local file requires review before removal.

~~~
python -m pip install -r tools/requirements-restore.txt
python tools/restore_geas_artifacts.py --profile demo --dry-run
python tools/restore_geas_artifacts.py --profile demo
python tools/restore_geas_artifacts.py --profile demo --verify-only
~~~

Use --lock with an owner-reviewed Notebook 06 JSON file before catalog activation. Use --local-bundle-dir for both the bundle and its members.jsonl.zst. The tool uses native hard links on the destination filesystem for atomic no-overwrite installation of each staged file. It verifies the entire archive before installing the first file and rolls back files it adds on ordinary install errors. After interruption, run again. A valid existing file is verified and reused, a missing file is restored and a changed file is refused. Directories created during a failed install may remain. The tool does not load any model, execute archive content, edit manifests or overwrite tracked Git files. Private verify-only is offline. For runtime, retain the compressed member manifest locally and supply its directory.

Compose uses the same CLI. Run it explicitly before starting services. The opt-in overlay disables exact OPF queueing by default while the solver add-on is reviewed. Restore and start the application as separate commands.

~~~
docker compose -f docker-compose.advisory.yml -f docker-compose.restore.yml --profile restore run --rm geas-restore --profile demo
docker compose -f docker-compose.advisory.yml -f docker-compose.restore.yml up -d advisory-api final-twin-support evside-api dashboard
~~~

Set POSTGRES_PASSWORD outside Git. Set `ADVISORY_OPF_OVERLAY_MANIFEST_PATH` to the reviewed overlay manifest when the profile supplies one. Set `ADVISORY_SNAPSHOT_MANIFEST_PATH` only when a reviewed runtime snapshot manifest and its referenced payloads are present. The Final Twin dashboard advisory bridge maps scenario IDs to snapshot IDs. The advisory API reads snapshot payloads from a `runtime_snapshots`, `snapshots` or balanced sequence manifest. With no explicit snapshot manifest the advisory API serves its built-in demo snapshots. Keep the approved Git model registry files tracked. For acceptance, check the active model and snapshot list, open a selected region and scenario, run an advisory and check EV replay. Exact solver execution and live EV inference require separate acceptance. A green offline fixture run or HTTP health smoke does not clear the 66 external-data tests. Roll back by checking out the prior compatible code revision and its matching profile lock in a clean workspace.

## Validation boundaries

Pull request CI generates synthetic Notebook 06 locks at test time. It covers both inline and external manifests, CPU archive verification and path protection on Windows and Linux. The separate manual workflow must run on the default branch. It downloads only the reviewed demo via GEAS_HF_READ_TOKEN, verifies the files, checks that the restored Final Twin region index resolves to nonempty scenario lists, and checks local HTTP endpoints. The API health checks use built-in demo snapshots. Live advisory for a restored scenario requires a compatible snapshot manifest and referenced data. Complete full region, inference, EV and solver acceptance with Antigravity after the real locks arrive.
