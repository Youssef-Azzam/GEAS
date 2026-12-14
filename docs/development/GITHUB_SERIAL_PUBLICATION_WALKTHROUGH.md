# GitHub publication walkthrough

This walkthrough publishes the authentic repository history without inventing or changing development dates.

## Version sequence

The repository contains five preserved historical commits:

| Order | Commit | Recorded date | Original message |
|---:|---|---|---|
| 1 | `c69e6c0` | 2025-11-30 10:09:11 +02:00 | first prototype |
| 2 | `0f42c52` | 2026-03-08 05:32:20 +02:00 | V2.1.0 Release |
| 3 | `2f23f74` | 2026-03-08 05:33:51 +02:00 | V 2.1.0 release |
| 4 | `c6ebca1` | 2026-04-10 23:56:19 +02:00 | dashboart optimization |
| 5 | `6319be0` | 2026-04-10 23:56:55 +02:00 | Dashboard Optimizations |

The publication commits and `v0.1.0-alpha.1` tag use the actual preparation date, 2026-09-23. Git preserves each commit's original author and committer timestamps when the branch is pushed. There is no need to push commits one at a time or backdate new work.

## 1. Verify locally

From the repository root:

```powershell
git status --short
.\scripts\verification\run_public_release_checks.ps1
git diff --check
git log --reverse --date=iso-strict --format="%h %ad %s"
git tag --list
```

The source-only suite should pass. Artifact-integration tests remain skipped unless the separately archived datasets are restored and `GEAS_RUN_ARTIFACT_TESTS=1` is set.

## 2. Create an empty GitHub repository

Create `Youssef-Azzam/Grid-EV-Advisory-System-Plus` as a public, empty repository. Do not ask GitHub to generate a README, license or `.gitignore`, because those files already exist locally.

With GitHub CLI:

```powershell
gh auth status
gh repo create Youssef-Azzam/Grid-EV-Advisory-System-Plus --public --source . --remote origin
```

If the empty repository already exists:

```powershell
git remote add origin https://github.com/Youssef-Azzam/Grid-EV-Advisory-System-Plus.git
git remote -v
```

## 3. Push the branch and annotated release point

```powershell
git push -u origin main
git push origin v0.1.0-alpha.1
```

These two commands publish the complete preserved history and the reviewed alpha tag. Do not force-push this release branch after publication.

## GitHub Desktop alternative

1. Choose **File → Add local repository** and select this repository.
2. Review the history and confirm the current branch is `main`.
3. Choose **Publish repository**, set the name to `Grid-EV-Advisory-System-Plus`, select the correct owner and clear **Keep this code private**.
4. Publish the repository.
5. Push the annotated tag from a terminal with `git push origin v0.1.0-alpha.1`; GitHub Desktop does not provide a complete tag-publishing workflow.

## After publication

Confirm that GitHub Actions passes, then create a GitHub release from `v0.1.0-alpha.1` and attach the verified source archive plus its SHA-256 file. Do not attach raw datasets, private archives or unpublished runtime bundles to the GitHub release.

Use later versions rather than rewriting this tag:

- `v0.1.0-alpha.2` for packaging/restore corrections;
- `v0.1.0-beta.1` when the public runtime artifact set and trained OPF inference path are verified;
- `v0.1.0` only after clean-clone runtime and restored-artifact tests pass.
