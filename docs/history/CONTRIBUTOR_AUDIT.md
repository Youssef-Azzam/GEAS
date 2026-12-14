# Contributor Metadata & GitHub Sidebar Audit

## Why the GitHub Contributors sidebar currently lists `@Youssef-Azzam` and `@codex` (and not `@AnsR10S`)

GitHub's **Contributors** sidebar aggregates commits strictly from the **default branch (`main`)** whose `GIT_AUTHOR_EMAIL` matches a verified GitHub account email.

Inspecting all reachable remote commits shows three exact causes:

1. **Default-branch ancestry (`main`)**:
   - All recent integration, CI, portability, and reconciliation commits on `main` are authored by `Youssef Abdelfatah Abdelazeem Azzam <189554443+Youssef-Azzam@users.noreply.github.com>` (mapped by GitHub to `@Youssef-Azzam`).
   - Three initial publication checkpoint commits on `main` (`40442fc`, `4326321`, `0fb5724`) were authored by `Codex <codex@openai.com>` (mapped by GitHub to `@codex`, 3 contributions).
   - Zero commits currently reachable from `main` carry Raya Fouad Mohamed El Said's GitHub noreply email (`191471319+AnsR10S@users.noreply.github.com`) or a `Co-authored-by:` trailer for her.
2. **Raya's exact original commit is on an orphan history branch**:
   - Commit `34275632fe96e26fa7c36fc69ac4750457f110cd` (`Initial commit: dashboard`, `2025-12-21T10:42:23+02:00`, authored by `Raya Fouad Mohamed ElSaid`) is preserved byte-for-byte on `history/dashboard-concept`, which has no merge ancestry into `main`.
3. **Sanitized legacy derivatives used integration identity**:
   - The 10 sanitized historical derivatives of Raya's `dashboard-v3` and `R-dashboard-auth-page` commits (`history/dashboard-v3`, `history/dashboard-auth`) were recorded with `Youssef Abdelfatah Abdelazeem Azzam <189554443+Youssef-Azzam@users.noreply.github.com>` as Git author/committer while preserving Raya's attribution in `docs/history/actual-commits.csv`.

## Proposed Corrected-History Derivative (Prepared Locally, Not Pushed)

Per repository policy, published remote history has **not** been rewritten or force-pushed.

A local-only corrected derivative of `main` has been prepared at local ref `refs/proposed/main-contributor-corrected` with full `original_sha -> proposed_sha` mapping saved locally (`outputs/geas-source-reconciliation/proposed-history-commit-map.json`):

- Original `main` tip at audit time: `d06605c`
- Proposed derivative tip: `5c51b7e`
- Rewritten initial publication commits (`Codex <codex@openai.com>` -> `Youssef Abdelfatah Abdelazeem Azzam <189554443+Youssef-Azzam@users.noreply.github.com>`): `3` (`40442fc`, `4326321`, `0fb5724`)

## Provisional Attribution Groups Awaiting Team Confirmation

| Group | Provisional Owner | Key Modules / Workstreams |
|---|---|---|
| EV preprocessing, scenarios, GNN/surrogate, OOD, safety gates, advisory API | Youssef (`@Youssef-Azzam`) | `implementation_root/scenario_factory/`, `implementation_root/surrogate/`, `implementation_root/advisory_service/`, `src/grid_advisory/` |
| AC-PF labeling, monitoring, audit logging, dashboard/frontend, offline evaluation | Raya (`@AnsR10S`) | `dashboard/`, `history/dashboard-*`, `audit_log.py`, `monitoring.py`, offline evaluation scripts |
| Architecture, environment, feeders, data packaging, calibration, docs, integration | Joint | `src/phase0..phase5/`, `src/phase3_9/`, `apps/`, `packages/`, `docs/`, `docker/` |

## Approved Paths Forward (Awaiting Owner Decision)

- **Option A (Non-destructive, recommended first)**: Keep published history intact; after confirming Raya's contributions on `main` (e.g., dashboard/UI and monitoring workstreams), record an owner-approved attribution commit with `Co-authored-by: Raya Fouad Mohamed El Said <191471319+AnsR10S@users.noreply.github.com>` (or Raya-authored commit) on `main` so GitHub recognizes `@AnsR10S` in Contributors without rewriting history.
- **Option B (Explicitly approved history rewrite)**: Apply `refs/proposed/main-contributor-corrected` (and optionally re-author Raya's confirmed sanitized derivatives on `history/dashboard-v3` and `history/dashboard-auth` to `191471319+AnsR10S@users.noreply.github.com`) only after explicit owner approval.
