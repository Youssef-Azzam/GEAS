# Development and contribution records

- [Development registry CSV](development-registry.csv) and [JSON](development-registry.json) cover the 720 planned slots and all 112 evidence-backed units (112/112 linked to verified commits: 1 exact original, 15 sanitized historical derivatives, 18 partial source recoveries, and 78 retrospective evidence slices).
- [Actual commits CSV](actual-commits.csv) and [JSON](actual-commits.json) record verified commits across all published branches with all six Git metadata fields (`GIT_AUTHOR_*`, `GIT_COMMITTER_*`), uploader identity, and reconstruction status.
- [Contribution ledger CSV](contribution-ledger.csv) tracks all 112 evidence units (`GEAS-C001` through `GEAS-C112`) and their materialized branch/commit references.
- [Identity mappings](identities.json), [team responsibilities](TEAM_RESPONSIBILITIES.md), and the [contributor sidebar audit](CONTRIBUTOR_AUDIT.md) support team attribution review.

Edit the CSV in a shared review branch. Record the evidence reference and confirmation status for each change. Keep provisional ownership and the original contributor in separate fields. Personal email addresses retained by original Git objects stay out of editable CSV copies. Changing published Git metadata requires a separately approved history migration; a local-only proposed derivative is retained outside remote refs.
