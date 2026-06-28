# Dry-run repo cleanup iteration 002. Prints planned actions only.
$ActionsJson = @'
[
  {
    "path": "implementation_root/canonical/optimise_prime",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "50.09 GB",
    "reason": "Current OPF smoke uses derived control variables and placeholder public-EV load controls; this 50 GB corpus supports future richer OPF validation rather than current proof-chain execution.",
    "required_before_execution": "Confirm phase39_pylovo_v2_opf_control_variables.parquet and OPF readiness/audit remain active; create SHA256 manifest for all parquet/source files.",
    "rollback_note": "Restore corpus from cold archive by manifest before any richer OPF validation or re-derivation."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Corrected v2 records no direct smart-meter match; keep manifest and small evidence of query, cold-archive bulky rows.",
    "required_before_execution": "Export dataset schema, row count, path, and SHA256 manifest; preserve project status metrics citing zero direct matches.",
    "rollback_note": "Restore before re-running observed-peak matching."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Corrected v2 records no direct smart-meter match; keep manifest and small evidence of query, cold-archive bulky rows.",
    "required_before_execution": "Export dataset schema, row count, path, and SHA256 manifest; preserve project status metrics citing zero direct matches.",
    "rollback_note": "Restore before re-running observed-peak matching."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_usage.ukpn_33kv_circuit_operational_data_half_hourly_epn",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "1.96 GB",
    "reason": "Bulky UKPN network-usage data is canonical reproducibility support, but the current v2 pilot relies on derived metrics and specific secondary-area/rating/utilisation evidence rather than these full active tables.",
    "required_before_execution": "Confirm no active evidence file names this exact table as an input; write SHA256 manifest and schema before archive.",
    "rollback_note": "Restore before full reprocessing or wider validation."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_usage.ukpn_33kv_circuit_operational_data_half_hourly_spn",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "1.56 GB",
    "reason": "Bulky UKPN network-usage data is canonical reproducibility support, but the current v2 pilot relies on derived metrics and specific secondary-area/rating/utilisation evidence rather than these full active tables.",
    "required_before_execution": "Confirm no active evidence file names this exact table as an input; write SHA256 manifest and schema before archive.",
    "rollback_note": "Restore before full reprocessing or wider validation."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_usage.ukpn_grid_transformer_operational_data_half_hourly",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "751.52 MB",
    "reason": "Bulky UKPN network-usage data is canonical reproducibility support, but the current v2 pilot relies on derived metrics and specific secondary-area/rating/utilisation evidence rather than these full active tables.",
    "required_before_execution": "Confirm no active evidence file names this exact table as an input; write SHA256 manifest and schema before archive.",
    "rollback_note": "Restore before full reprocessing or wider validation."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_usage.ukpn_grid_transformer_operational_data_half_hourly_2",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "333.26 MB",
    "reason": "Bulky UKPN network-usage data is canonical reproducibility support, but the current v2 pilot relies on derived metrics and specific secondary-area/rating/utilisation evidence rather than these full active tables.",
    "required_before_execution": "Confirm no active evidence file names this exact table as an input; write SHA256 manifest and schema before archive.",
    "rollback_note": "Restore before full reprocessing or wider validation."
  },
  {
    "path": "implementation_root/canonical/ukpn/ukpn.network_usage.ukpn_super_grid_transformer",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "canonical_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "2.60 GB",
    "reason": "Bulky UKPN network-usage data is canonical reproducibility support, but the current v2 pilot relies on derived metrics and specific secondary-area/rating/utilisation evidence rather than these full active tables.",
    "required_before_execution": "Confirm no active evidence file names this exact table as an input; write SHA256 manifest and schema before archive.",
    "rollback_note": "Restore before full reprocessing or wider validation."
  },
  {
    "path": "data/raw/os",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "raw_source_cold_archive/",
    "risk_level": "medium",
    "expected_saving_active_repo": "22.79 GB",
    "reason": "Raw OS GeoPackage/zip data is irreplaceable source material but not the active corrected v2 proof artefact once processed London/normalized derivatives and v2 snapshots are preserved.",
    "required_before_execution": "Verify processed OS London data, v2 snapshot geometry, and dashboard v2 topology layers exist; manifest raw files with SHA256.",
    "rollback_note": "Restore before re-clipping/rebuilding OS-derived topology inputs."
  },
  {
    "path": "dashboard/dist",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "low",
    "expected_saving_active_repo": "16.49 GB",
    "reason": "Dashboard build output is generated; source and active v2 comparison artefacts live elsewhere.",
    "required_before_execution": "Confirm dashboard source/package lock are preserved and current v2 comparison folder remains active.",
    "rollback_note": "Restore dist from archive or rebuild from source."
  },
  {
    "path": "dashboard/public/data/final-twin",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "old_dashboard_tiles/",
    "risk_level": "medium",
    "expected_saving_active_repo": "13.29 GB",
    "reason": "Old final-twin dashboard tiles are not the active phase39_pylovo_v2_comparison manifest/readiness artefacts.",
    "required_before_execution": "Confirm current UI no longer depends on final-twin public tiles for required review.",
    "rollback_note": "Restore compressed archive if old dashboard view is needed."
  },
  {
    "path": "dashboard/upload_stage",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "low",
    "expected_saving_active_repo": "675.29 MB",
    "reason": "Generated upload staging payload; source and manifest should be enough for rebuild.",
    "required_before_execution": "Confirm no pending deployment requires this exact staged payload.",
    "rollback_note": "Restore from archive or restage."
  },
  {
    "path": "dashboard/dashboard-upload-no-simbench.tgz",
    "recommended_action": "cold_archive_with_manifest",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "low",
    "expected_saving_active_repo": "185.92 MB",
    "reason": "Rendered upload tarball is duplicate/generated output.",
    "required_before_execution": "Preserve checksum and any deployment note.",
    "rollback_note": "Restore tarball from archive."
  },
  {
    "path": "implementation_root/solver/snapshot=20260426T005413Z",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "5.37 GB",
    "reason": "old/historical Phase 4 solver outputs are superseded for current proof by phase4_pylovo_v2_limited_valid_cases_001; keep summary/audit manifests active and archive bulky step/net outputs.",
    "required_before_execution": "Extract or preserve small audit/report/metadata files in reports; manifest bulky CSV/parquet/net dumps before archive.",
    "rollback_note": "Restore snapshot from archive before re-analysis of historical labels."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=20260426T005413Z",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "2.64 GB",
    "reason": "Scenario inputs for old/historical Phase 4 run are not current corrected v2 proof artefacts and are superseded by limited valid-case scenario inputs.",
    "required_before_execution": "Manifest and ensure companion solver/report summary remains preserved.",
    "rollback_note": "Restore before re-running historical solver comparison."
  },
  {
    "path": "implementation_root/solver/snapshot=phase4_phase39_high_ev_repair_pilot_001",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "3.42 GB",
    "reason": "old/historical Phase 4 solver outputs are superseded for current proof by phase4_pylovo_v2_limited_valid_cases_001; keep summary/audit manifests active and archive bulky step/net outputs.",
    "required_before_execution": "Extract or preserve small audit/report/metadata files in reports; manifest bulky CSV/parquet/net dumps before archive.",
    "rollback_note": "Restore snapshot from archive before re-analysis of historical labels."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=phase4_phase39_high_ev_repair_pilot_001",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "515.15 MB",
    "reason": "Scenario inputs for old/historical Phase 4 run are not current corrected v2 proof artefacts and are superseded by limited valid-case scenario inputs.",
    "required_before_execution": "Manifest and ensure companion solver/report summary remains preserved.",
    "rollback_note": "Restore before re-running historical solver comparison."
  },
  {
    "path": "implementation_root/solver/snapshot=phase4_rehearsal_1000_001",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "2.73 GB",
    "reason": "old/historical Phase 4 solver outputs are superseded for current proof by phase4_pylovo_v2_limited_valid_cases_001; keep summary/audit manifests active and archive bulky step/net outputs.",
    "required_before_execution": "Extract or preserve small audit/report/metadata files in reports; manifest bulky CSV/parquet/net dumps before archive.",
    "rollback_note": "Restore snapshot from archive before re-analysis of historical labels."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=phase4_rehearsal_1000_001",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "404.86 MB",
    "reason": "Scenario inputs for old/historical Phase 4 run are not current corrected v2 proof artefacts and are superseded by limited valid-case scenario inputs.",
    "required_before_execution": "Manifest and ensure companion solver/report summary remains preserved.",
    "rollback_note": "Restore before re-running historical solver comparison."
  },
  {
    "path": "implementation_root/solver/snapshot=phase4_phase39_small_label_bank_001",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "76.17 MB",
    "reason": "small label bank solver outputs are superseded for current proof by phase4_pylovo_v2_limited_valid_cases_001; keep summary/audit manifests active and archive bulky step/net outputs.",
    "required_before_execution": "Extract or preserve small audit/report/metadata files in reports; manifest bulky CSV/parquet/net dumps before archive.",
    "rollback_note": "Restore snapshot from archive before re-analysis of historical labels."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=phase4_phase39_small_label_bank_001",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "historical_phase4_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "21.28 MB",
    "reason": "Scenario inputs for small label bank run are not current corrected v2 proof artefacts and are superseded by limited valid-case scenario inputs.",
    "required_before_execution": "Manifest and ensure companion solver/report summary remains preserved.",
    "rollback_note": "Restore before re-running historical solver comparison."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "129.70 MB",
    "reason": "Superseded by corrected_assignment_v2; keep metadata/manifest/report, archive bulk geometry/net dumps.",
    "required_before_execution": "Diff metadata against v2 and preserve any unique report before archive.",
    "rollback_note": "Restore if v1/v2 regression investigation needs full snapshot."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_rehearsal_1000_topology_001",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "1.98 GB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_full_scope_fast_dryrun_050",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "122.23 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_4_high_ev_repair_010",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "91.44 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_2_high_ev_005_r2",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "43.23 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_2_high_ev_005",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "43.23 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_2_balanced_005_r3",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "10.72 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_2_balanced_005_r2",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "10.72 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_2_balanced_005",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "10.72 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_small_label_bank_020",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "historical_topology_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "16.61 MB",
    "reason": "Older Phase 3.9/RNM-lite or stress/rehearsal topology snapshot is superseded for current proof by corrected_assignment_v2 and v2 classification/selection artefacts.",
    "required_before_execution": "Preserve snapshot metadata, QA report, deprecation report, and source report references; manifest bulky parquet/csv/net files.",
    "rollback_note": "Restore full snapshot for historical comparison or rerun."
  },
  {
    "path": "implementation_root/topology/phase3_5",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "220.58 MB",
    "reason": "Generated RNM-lite/pre-v2 topology bulk is superseded for production LV geometry by corrected polygon-first PyLoVo-backed v2; retain deprecation/QA/report manifests, cold-archive bulky generated geometry/topology files.",
    "required_before_execution": "Preserve reports and metadata; verify no current v2 dashboard/solver manifest points into this folder.",
    "rollback_note": "Restore full folder before reproducing old RNM-lite comparisons."
  },
  {
    "path": "implementation_root/topology/phase3_6",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "1.77 GB",
    "reason": "Generated RNM-lite/pre-v2 topology bulk is superseded for production LV geometry by corrected polygon-first PyLoVo-backed v2; retain deprecation/QA/report manifests, cold-archive bulky generated geometry/topology files.",
    "required_before_execution": "Preserve reports and metadata; verify no current v2 dashboard/solver manifest points into this folder.",
    "rollback_note": "Restore full folder before reproducing old RNM-lite comparisons."
  },
  {
    "path": "implementation_root/topology/phase3_7",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "312.10 MB",
    "reason": "Generated RNM-lite/pre-v2 topology bulk is superseded for production LV geometry by corrected polygon-first PyLoVo-backed v2; retain deprecation/QA/report manifests, cold-archive bulky generated geometry/topology files.",
    "required_before_execution": "Preserve reports and metadata; verify no current v2 dashboard/solver manifest points into this folder.",
    "rollback_note": "Restore full folder before reproducing old RNM-lite comparisons."
  },
  {
    "path": "implementation_root/topology/phase3_8",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "expected_saving_active_repo": "397.78 MB",
    "reason": "Generated RNM-lite/pre-v2 topology bulk is superseded for production LV geometry by corrected polygon-first PyLoVo-backed v2; retain deprecation/QA/report manifests, cold-archive bulky generated geometry/topology files.",
    "required_before_execution": "Preserve reports and metadata; verify no current v2 dashboard/solver manifest points into this folder.",
    "rollback_note": "Restore full folder before reproducing old RNM-lite comparisons."
  },
  {
    "path": "implementation_root/dashboard/phase39_rehearsal_1000",
    "recommended_action": "compress_then_cold_archive",
    "archive_subfolder": "old_dashboard_tiles/",
    "risk_level": "medium",
    "expected_saving_active_repo": "2.54 GB",
    "reason": "Old rehearsal dashboard payload is superseded by phase39_pylovo_v2_comparison for current review.",
    "required_before_execution": "Ensure phase39_pylovo_v2_comparison manifest/readiness layers remain active.",
    "rollback_note": "Restore if old rehearsal dashboard review is needed."
  },
  {
    "path": "implementation_root/graph/ukpn/snapshot=20260424T205955Z",
    "recommended_action": "keep_manifest_archive_bulk",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "medium",
    "expected_saving_active_repo": "220.36 MB",
    "reason": "Old solver latest_snapshot points to this graph for rehearsal_1000, but current v2 proof does not; keep manifest and archive bulk only if old rehearsal is archived too.",
    "required_before_execution": "Confirm no current corrected v2 artefact depends on graph_snapshot_id 20260424T205955Z.",
    "rollback_note": "Restore graph snapshot before reproducing old rehearsal solver."
  },
  {
    "path": ".uv-cache",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "expected_saving_active_repo": "1.14 GB",
    "reason": "Rebuildable UV package cache; not project evidence.",
    "required_before_execution": "Confirm pyproject.toml/uv.lock or package-lock.json exists and no local uncommitted environment-only package is required.",
    "rollback_note": "Repopulate by reinstalling dependencies."
  },
  {
    "path": ".venv",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "medium",
    "expected_saving_active_repo": "559.42 MB",
    "reason": "Local virtualenv is rebuildable if lockfiles/env setup are sufficient; not evidence.",
    "required_before_execution": "Confirm pyproject.toml/uv.lock or package-lock.json exists and no local uncommitted environment-only package is required.",
    "rollback_note": "Recreate environment from lockfile/setup docs."
  },
  {
    "path": ".venvs",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "medium",
    "expected_saving_active_repo": "1.43 GB",
    "reason": "Local virtualenv collection is rebuildable but may include PyLoVo editable env; verify before deletion.",
    "required_before_execution": "Confirm pyproject.toml/uv.lock or package-lock.json exists and no local uncommitted environment-only package is required.",
    "rollback_note": "Recreate named envs from lockfiles and editable install instructions."
  },
  {
    "path": "dashboard/node_modules",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "expected_saving_active_repo": "159.71 MB",
    "reason": "Node dependency tree is reinstallable from package-lock.json.",
    "required_before_execution": "Confirm dashboard/package-lock.json exists.",
    "rollback_note": "Run npm install to restore."
  },
  {
    "path": ".pytest_cache",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "expected_saving_active_repo": "16.28 KB",
    "reason": "Disposable test cache.",
    "required_before_execution": "None beyond user approval.",
    "rollback_note": "Regenerated by pytest."
  },
  {
    "path": "__pycache__",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "expected_saving_active_repo": "31.70 KB",
    "reason": "Disposable bytecode cache.",
    "required_before_execution": "None beyond user approval.",
    "rollback_note": "Regenerated by Python."
  },
  {
    "path": "tools/os_data/__pycache__",
    "recommended_action": "delete_cache_only_after_lockfile_check",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "expected_saving_active_repo": "69.18 KB",
    "reason": "Disposable bytecode cache.",
    "required_before_execution": "None beyond user approval.",
    "rollback_note": "Regenerated by Python."
  },
  {
    "path": "implementation_root/canonical/ukpn",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "This folder mixes required active v2 support datasets with very large canonical reproducibility tables. Iterate at dataset subfolder level only.",
    "required_before_execution": "Use the subfolder rows; do not action the parent folder.",
    "rollback_note": "No parent-level rollback because parent-level action is blocked."
  },
  {
    "path": "implementation_root/solver",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Parent contains active limited v2 snapshot plus historical bulky snapshots; action only subfolders.",
    "required_before_execution": "Use subfolder-level recommendations.",
    "rollback_note": "No parent action."
  },
  {
    "path": "implementation_root/scenario_factory",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Parent contains active limited v2 scenario inputs plus historical generated inputs; action only subfolders.",
    "required_before_execution": "Use subfolder-level recommendations.",
    "rollback_note": "No parent action."
  },
  {
    "path": "implementation_root/topology/phase3_9",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Parent contains current v2 evidence files/snapshot plus old bulky snapshots; action only subfolders/files after preserve list check.",
    "required_before_execution": "Use subfolder-level recommendations and preserve active evidence list.",
    "rollback_note": "No parent action."
  },
  {
    "path": "implementation_root/topology",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Parent contains active v2 topology and historical generated bulk; action only subfolders.",
    "required_before_execution": "Use subfolder-level rows.",
    "rollback_note": "No parent action."
  },
  {
    "path": "implementation_root/graph/ukpn/snapshot=20260424T215712Z",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "May be newer graph export; dependency relation to active corrected v2 is unclear from current evidence.",
    "required_before_execution": "Manual review of graph latest pointers and builder dependencies.",
    "rollback_note": "No action until reviewed."
  },
  {
    "path": "implementation_root/graph/ukpn",
    "recommended_action": "investigate_before_action",
    "archive_subfolder": "",
    "risk_level": "blocked",
    "expected_saving_active_repo": "0.00 B",
    "reason": "Parent contains multiple graph snapshots; action only after resolving which, if any, supports current reproducibility.",
    "required_before_execution": "Manual review.",
    "rollback_note": "No parent action."
  }
]
'@
$Actions = $ActionsJson | ConvertFrom-Json
Write-Host "DRY RUN ONLY - no folders created, no files moved/deleted/compressed, no .gitignore edits."
Write-Host "Approval template: implementation_root/reports/repo_cleanup_user_approval_template_002.json"
Write-Host ""
foreach ($Action in $Actions) {
    Write-Host ("ACTION: {0}" -f $Action.recommended_action)
    Write-Host ("  Path: {0}" -f $Action.path)
    Write-Host ("  Risk: {0}" -f $Action.risk_level)
    Write-Host ("  Expected active-repo saving: {0}" -f $Action.expected_saving_active_repo)
    Write-Host ("  Archive subfolder: {0}" -f $Action.archive_subfolder)
    Write-Host ("  Reason: {0}" -f $Action.reason)
    Write-Host ("  Required before execution: {0}" -f $Action.required_before_execution)
    Write-Host ("  Rollback: {0}" -f $Action.rollback_note)
    Write-Host "  Command preview only: future executor must read approved=true from approval template and verify manifests/checksums."
    Write-Host ""
}
