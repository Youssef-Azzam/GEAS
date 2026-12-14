# DigitalTwin.2.0 Archive Selection

Moved from: <PROJECT_WORKSPACE_ROOT>/DigitalTwin_final
Moved to: <PROJECT_ROOT>
Moved at: 2026-04-29T16:03:02+03:00
Supplemental support pass: 2026-04-29T16:33:42+03:00

Included:
- Current Python package, phase runner scripts, scripts, tests, notebooks, LaTeX report assets.
- Full dashboard directory, including public payload/build assets.
- Local data directory, including OS Open Roads assets used by Phase 3.7.
- Latest implementation_root snapshot chain: registry, canonical, graph snapshots 20260424T205955Z and 20260424T215712Z, bridge 20260424T212541Z, topology 3.5/3.6/3.7/3.8 latest snapshots, scenario/solver 20260426T005413Z, validation 20260426T030729Z, and GNN export 20260426T030733Z.
- Notebooks, including 28_Master_Phase1_End_to_End_Control_Notebook.ipynb and the final Phase 3.7/3.8/Phase 5 notebooks.
- Supplemental support: curriculum-pack/, rootbox/, memory/, logs/, .claude/.
- Audit/export workbook: outputs/phase0_phase2_workbook/phase0_phase2_lineage_workbook.xlsx plus its builder/data payload.

Left behind intentionally in DigitalTwin_final:
- .git/: broken/old git metadata; git status previously failed with "fatal: bad object HEAD".
- .venv/: Windows virtual environment; recreate from pyproject.toml / uv.lock in DigitalTwin.2.0.
- .pytest_cache/ and __pycache__/: cache folders.
- bridge/, scenario_factory/, scenarios/, solver/, reports/: old top-level v2/v3 analytics/run layer superseded by the implementation-root snapshot chain now in DigitalTwin.2.0.
- implementation_root/: residual older smoke/intermediate snapshots not selected as the latest final-version chain.
- outputs/phase0_phase2_workbook/test.xlsx and test3.xlsx: scratch test workbooks from export API probing.
- old_chat.md and src.zip: chat/export leftovers, not final project source.

See ARCHIVE_LEFTOVERS_AUDIT.md for the final leftover classification.