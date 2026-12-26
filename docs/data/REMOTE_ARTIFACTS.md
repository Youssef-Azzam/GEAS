# Remote Artifacts

The repository is source-first. Heavy artifacts must be restored from remote storage into the expected local folders. Two small, immutable evidence groups are deliberately bundled: the selected advisory registry and one rejected exact-fallback fixture used by tests.

Authoritative manifest:

```text
data/remote_artifacts.manifest.json
```

Required artifact categories:

- curated dashboard runtime payload;
- project-intelligence tables;
- advisory model registry;
- EV-side replay/action artifacts;
- canonical topology payloads;
- optional OPF/AC-PF fallback evidence.

`published` records require a remote URI and pinned revision. `bundled` records require a repository-relative path and integrity metadata. `not_published` records intentionally have no download URI and cannot be treated as restorable.

The bundled PF model remains provisional. The bundled OPF model is a repair candidate, not an exact solver. The bundled fallback fixture completed all 48 optimization steps but failed AC-PF validation; it is test evidence for fail-closed behavior, not an accepted counter-offer.

## SEGAN reproducibility bundle and Phase 2 profile restore

The sanitized SEGAN reproducibility bundle is published at [AIsekai/GEAS_SEGAN_Reproducibility](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility) (pinned revision `1af20f4aebc16ecf081e52f5656a5fd92da09c53`, 11 artifact files, `222.4 MiB` / `233,165,281` bytes, `gated=auto` instant approval), accompanied by `MANIFEST.json` and `SHA256SUMS.txt` and locked in `data/manifests/geas-segan.lock.json`.

See the [Phase 2 restore guide](PHASE2_RESTORE.md) for versioned `segan`, `demo`, `runtime`, `solver-addon`, and pending `research` profiles, turnkey installers (`setup.sh` / `setup.bat`), and their availability.
