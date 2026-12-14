# Final Technical LaTeX Report Build Verification

Generated: 2026-06-24

## Build commands executed

From `.`:

```powershell
.\.venv\Scripts\python.exe scripts\build_final_latex_report.py
cd docs\latex\grid_ev_advisory_final_technical_report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Build result

- Generated report root: `docs/latex/grid_ev_advisory_final_technical_report`
- Generated main file: `main.tex`
- Generated PDF: `main.pdf`
- Page count from PDF text inspection: 132 pages.
- Output line from LaTeX log: `Output written on main.pdf (132 pages, 782617 bytes).`
- Fatal LaTeX errors: 0.
- Undefined references: 0.
- Undefined citations: 0.
- Overfull hbox warnings: 276, mostly from long generated evidence tables.

## June 24 content spot checks

PyMuPDF text search found:

| Term | Pages |
| --- | --- |
| `June 24` | 2, 23, 24 |
| `geas.live` | 23, 24, 25 |
| `4 of 73` | 23, 24 |
| `0.518` | 23 |

Static stale-claim search found no current report-body matches for the old deployment-not-executed wording, old June-13 generated-date wording, old June-19 cutoff wording, and old June-19-only-evidence wording.

## Updated generated artifacts

- `sections/21z_june24_current_state.tex`
- `tables/june24_deployment_modes.tex`
- `tables/june24_evside_scenario_usability.tex`
- `tables/june24_current_gap_matrix.tex`
- `tables/june24_future_roadmap.tex`
- `tables/june24_latest_sources.tex`
- `generated/metrics_snapshot.json`
- `generated/evidence_manifest.json`
- `generated/source_traceability.csv`

## Checksum

```text
43B51664B4491FD43798A2D3B9623F8B2DFA36175F411F4B3590FDF27C5AC0EF  main.pdf
```

## Known non-fatal warnings

The report intentionally includes large generated evidence tables. Overfull boxes remain expected in ledger/table pages and should be handled in a later typography pass if the PDF is being polished for formal publication.
