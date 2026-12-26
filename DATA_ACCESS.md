# Data and model access

GEAS+ separates source code, research artifacts and application runtime assets. A source clone is intentionally small; the full research archive is optional for running a curated demo.

## Existing public artifacts

### SEGAN reproducibility bundle (`gated=auto`)

Repository: [AIsekai/GEAS_SEGAN_Reproducibility](https://huggingface.co/datasets/AIsekai/GEAS_SEGAN_Reproducibility).

Pinned revision: `1af20f4aebc16ecf081e52f5656a5fd92da09c53`, containing 11 sanitized artifact files (`222.4 MiB` / `233,165,281` bytes) organized under `extra/`, `hf_audit/`, and `revision_outputs/`, accompanied by `MANIFEST.json` and `SHA256SUMS.txt` for checksum verification. Access is public with automatic gating (`gated=auto`): visit the dataset page, click **Agree and access repository** (Name + Email, instant approval), and authenticate with `hf auth login` or `HF_TOKEN`.

Recommended locked restore (verifies all 11 sizes and SHA-256 digests against `data/manifests/geas-segan.lock.json`):

```bash
./setup.sh segan          # or: setup.bat segan
# Or directly:
python tools/restore_geas_artifacts.py --profile segan
```

Alternatively, download the full repository tree from the GEAS root and verify `SHA256SUMS.txt`:

```bash
huggingface-cli download AIsekai/GEAS_SEGAN_Reproducibility --repo-type dataset --revision 1af20f4aebc16ecf081e52f5656a5fd92da09c53 --local-dir .
sha256sum -c SHA256SUMS.txt
```

See [docs/data/PHASE2_RESTORE.md](docs/data/PHASE2_RESTORE.md) for the pinned `demo`, `runtime`, `solver-addon`, and `segan` restore profiles (including `AIsekai/GEAS_Releases`).

### Public scenario warehouse

Repository: [AIsekai/lv-twin-checkpoints](https://huggingface.co/datasets/AIsekai/lv-twin-checkpoints).

Reviewed revision: `07bd46d2b3caae056e04b012ef6801debcae8c10`, with 910 file entries checked on 18 September 2026. The existing root contains distributed artifacts under `pylovo_backbone_uprn_simbench/`, including fix1, empirical-balanced, remaining-area and boundary-heavy collections. This inventory does not establish equality with the later local RAR archives.

Fetch only the prefix needed for an experiment. A revision-pinned download preserves the Hub layout; it does not automatically install the application's runtime paths:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="AIsekai/lv-twin-checkpoints",
    repo_type="dataset",
    revision="07bd46d2b3caae056e04b012ef6801debcae8c10",
    allow_patterns=["pylovo_backbone_uprn_simbench/fix1/**"],
    local_dir="data/external/lv-twin-checkpoints",
)
```

## Runtime versus research restore

| Content | Intended application location | Required for |
|---|---|---|
| Curated topology/chart payloads | `deploy/runtime/final-twin-v3/` and the configured dashboard payload mount | Map and chart demonstration |
| Selected PF registry, checkpoint, calibration and support files | `outputs/advisory/model_registry/` (bundled in this source release) | Model-backed advisory inference |
| Scenario-to-runtime mapping and EV action crosswalk | `data/project_intelligence/` | Exact selection and station recommendation |
| Training snapshot manifest and referenced graph/profile records | Manifest-specific paths under `data/digital_twin_outputs/` | Advisory feature construction |
| EV actor checkpoint, preprocessing, mappings and replay inputs | Paths explicitly named in the EV bridge manifest/config | Live or replay EV recommendations |
| Optional solver network and scenario inputs | Paths named by the fallback policy/manifest | OPF and AC-PF fallback |
| Full historical training runs and canonical lakes | Experiment-specific paths | Retraining and research audit |

The source release bundles the selected advisory registry and one rejected exact-fallback test fixture. The full map/dashboard runtime still needs the curated dashboard, project-intelligence, topology and EV-side groups as one coherent versioned release. `data/remote_artifacts.manifest.json` marks unavailable groups as `not_published`; a null URI is an explicit unavailable state, not a download instruction.

## Research archive layout

- Temporal PF archive: begins with `runs/`; extract beneath `data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/`.
- OPF run and training archives: preserve their project-relative `data/digital_twin_outputs/` hierarchy.
- Raw OS and topology archives: preserve their project-relative `data/` hierarchy.
- Canonical archive: begins with `canonical/`. The consuming configuration must select the final root; legacy root-level and `implementation_root/canonical/` uses must be reconciled before an automated restore.
- Remaining-project archival backup: contains mixed runtime/research/private material. **Do not redistribute it as a public dataset.** Publish only a sanitized derivative with a file manifest.

For split RAR storage, `.rar.part001`, `.rar.part002`, etc. are raw byte chunks from a split manifest. Join them in numeric order, check the complete RAR hash, test the archive, and only then extract. They are not independent RAR volumes. Restoration needs free space for the assembled archive and extracted data unless using a separately verified streaming workflow.

## Provenance and use

Source families include UK Power Networks network and demand datasets, Optimise Prime, SimBench, Dundee charging sessions, and selected GIS products. Preserve upstream titles, versions, retrieval dates, licenses and attribution. Record which snapshot and source tables each experiment actually consumes. Model-generated or synthetic data must remain labeled as such.

Every published artifact should declare: role, source URI, pinned revision, byte size, SHA-256, archive root, restore destination, required consumers, generating code version, data license, model status and limitations. File counts and matching byte sizes alone are not a byte-level verification.
