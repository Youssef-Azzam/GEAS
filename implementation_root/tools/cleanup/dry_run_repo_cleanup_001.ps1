# Dry-run repository cleanup plan 001. Prints planned actions only; does not move, delete, or compress anything.
$ArchiveRoot = "../project_archive_not_for_git/"
$ActionsJson = @'
[
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment",
    "size": "177.38 MB",
    "size_bytes": 185996878,
    "category": "superseded corrected-assignment v1 snapshot",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "historical_failed_phase4/",
    "risk_level": "medium",
    "reason": "Appears superseded by corrected_assignment_v2; archive only after manifest confirms no unique evidence."
  },
  {
    "path": "implementation_root/topology/phase3_9/snapshot=phase39_rehearsal_1000_topology_001",
    "size": "2.03 GB",
    "size_bytes": 2177228599,
    "category": "old rehearsal topology bulk",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_rehearsal_bulk/",
    "risk_level": "medium",
    "reason": "Large rehearsal 1000 topology output; not active corrected v2 evidence."
  },
  {
    "path": "implementation_root/dashboard/phase39_rehearsal_1000",
    "size": "2.54 GB",
    "size_bytes": 2725373177,
    "category": "old rehearsal dashboard payload",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_dashboard_tiles/",
    "risk_level": "medium",
    "reason": "Large dashboard payload for old rehearsal, not active v2 comparison."
  },
  {
    "path": "implementation_root/solver/snapshot=20260426T005413Z",
    "size": "5.42 GB",
    "size_bytes": 5818583622,
    "category": "historical broad/old Phase 4 solver output",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "historical_failed_phase4/",
    "risk_level": "medium",
    "reason": "Largest old solver snapshot; not active limited v2 valid-case audit."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=20260426T005413Z",
    "size": "2.64 GB",
    "size_bytes": 2829674707,
    "category": "historical broad/old scenario factory output",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "historical_failed_phase4/",
    "risk_level": "medium",
    "reason": "Companion generated scenario inputs for old solver snapshot."
  },
  {
    "path": "implementation_root/solver/snapshot=phase4_phase39_high_ev_repair_pilot_001",
    "size": "3.47 GB",
    "size_bytes": 3725419995,
    "category": "historical failed/stress Phase 4 output",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "historical_failed_phase4/",
    "risk_level": "medium",
    "reason": "High-EV repair pilot is non-production/historical stress evidence."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=phase4_phase39_high_ev_repair_pilot_001",
    "size": "515.15 MB",
    "size_bytes": 540172496,
    "category": "historical failed/stress scenario inputs",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "historical_failed_phase4/",
    "risk_level": "medium",
    "reason": "Companion high-EV repair scenario inputs."
  },
  {
    "path": "implementation_root/solver/snapshot=phase4_rehearsal_1000_001",
    "size": "2.78 GB",
    "size_bytes": 2981681163,
    "category": "old rehearsal Phase 4 output",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_rehearsal_bulk/",
    "risk_level": "medium",
    "reason": "Large old rehearsal solver output; not corrected v2 evidence."
  },
  {
    "path": "implementation_root/scenario_factory/snapshot=phase4_rehearsal_1000_001",
    "size": "404.86 MB",
    "size_bytes": 424525488,
    "category": "old rehearsal scenario inputs",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_rehearsal_bulk/",
    "risk_level": "medium",
    "reason": "Companion old rehearsal scenario inputs."
  },
  {
    "path": "implementation_root/topology/phase3_6",
    "size": "1.82 GB",
    "size_bytes": 1954887806,
    "category": "old RNM-lite/synthetic cable bulk",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "reason": "Old generated cable geometry/feature bulk; RNM-lite chord topology is deprecated for production LV geometry."
  },
  {
    "path": "implementation_root/topology/phase3_5",
    "size": "268.27 MB",
    "size_bytes": 281296760,
    "category": "old materialized topology intermediate",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "reason": "Superseded intermediate topology materialization; archive after dependency check."
  },
  {
    "path": "implementation_root/topology/phase3_7",
    "size": "359.78 MB",
    "size_bytes": 377257514,
    "category": "old routed cable intermediate",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "reason": "Superseded road-constrained cable outputs; archive after dependency check."
  },
  {
    "path": "implementation_root/topology/phase3_8",
    "size": "445.46 MB",
    "size_bytes": 467102078,
    "category": "old electrical topology intermediate",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "old_rnm_lite_bulk/",
    "risk_level": "medium",
    "reason": "Older topology stage outputs are evidence but not active v2 chain; archive only with manifest."
  },
  {
    "path": "dashboard/dist/data",
    "size": "16.49 GB",
    "size_bytes": 17703749874,
    "category": "duplicate rendered dashboard export",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "medium",
    "reason": "Build output duplicates public dashboard payload data; generated export."
  },
  {
    "path": "dashboard/public/data/final-twin",
    "size": "13.29 GB",
    "size_bytes": 14267029433,
    "category": "old dashboard tiles",
    "plan_action": "compress_then_archive",
    "archive_subfolder": "old_dashboard_tiles/",
    "risk_level": "medium",
    "reason": "Large old final-twin dashboard tiles; not active v2 manifest path."
  },
  {
    "path": "dashboard/upload_stage",
    "size": "675.29 MB",
    "size_bytes": 708092690,
    "category": "duplicate upload staging export",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "low",
    "reason": "Generated upload staging payload."
  },
  {
    "path": "dashboard/dashboard-upload-no-simbench.tgz",
    "size": "185.92 MB",
    "size_bytes": 194951810,
    "category": "duplicate rendered archive",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "low",
    "reason": "Generated upload tarball; can be archived with checksum."
  },
  {
    "path": "implementation_root/graph/ukpn/snapshot=20260424T205955Z",
    "size": "268.05 MB",
    "size_bytes": 281068409,
    "category": "duplicate/superseded graph export",
    "plan_action": "archive_outside_repo",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "medium",
    "reason": "Older graph snapshot appears duplicated by later snapshot; verify latest pointer first."
  },
  {
    "path": "implementation_root/graph/ukpn/snapshot=20260424T215712Z",
    "size": "268.05 MB",
    "size_bytes": 281068392,
    "category": "graph export",
    "plan_action": "investigate_before_action",
    "archive_subfolder": "duplicate_exports/",
    "risk_level": "medium",
    "reason": "Large graph snapshot may be latest support data; investigate before action."
  },
  {
    "path": ".uv-cache",
    "size": "1.14 GB",
    "size_bytes": 1221616253,
    "category": "package manager cache",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "reason": "Disposable UV package cache; recommend delete cache only later."
  },
  {
    "path": ".pytest_cache",
    "size": "16.28 KB",
    "size_bytes": 16670,
    "category": "test cache",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "reason": "Disposable pytest cache."
  },
  {
    "path": "__pycache__",
    "size": "31.70 KB",
    "size_bytes": 32460,
    "category": "Python bytecode cache",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "reason": "Disposable Python bytecode cache."
  },
  {
    "path": "tools/os_data/__pycache__",
    "size": "69.18 KB",
    "size_bytes": 70838,
    "category": "Python bytecode cache",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "reason": "Disposable Python bytecode cache."
  },
  {
    "path": "dashboard/node_modules",
    "size": "159.71 MB",
    "size_bytes": 167464111,
    "category": "dependency install cache/tree",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "low",
    "reason": "Reinstallable dependency tree; delete only if package lock is preserved."
  },
  {
    "path": ".venv",
    "size": "559.42 MB",
    "size_bytes": 586596210,
    "category": "local virtualenv",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "medium",
    "reason": "Rebuildable local environment but may be convenient; delete only after confirming no irreplaceable local state."
  },
  {
    "path": ".venvs",
    "size": "1.43 GB",
    "size_bytes": 1534619199,
    "category": "local virtualenvs",
    "plan_action": "delete_cache_only",
    "archive_subfolder": "temp_and_cache/",
    "risk_level": "medium",
    "reason": "Rebuildable local environments; delete only after confirming named env setup is reproducible."
  }
]
'@
$Actions = $ActionsJson | ConvertFrom-Json
Write-Host "DRY RUN ONLY - no filesystem changes will be made."
Write-Host "Proposed archive root: $ArchiveRoot"
Write-Host ""
foreach ($Action in $Actions) {
    $target = if ($Action.archive_subfolder) { Join-Path $ArchiveRoot $Action.archive_subfolder } else { $ArchiveRoot }
    Write-Host ("ACTION: {0}" -f $Action.plan_action)
    Write-Host ("  Path: {0}" -f $Action.path)
    Write-Host ("  Size: {0}" -f $Action.size)
    Write-Host ("  Category: {0}" -f $Action.category)
    Write-Host ("  Risk: {0}" -f $Action.risk_level)
    Write-Host ("  Reason: {0}" -f $Action.reason)
    if ($Action.plan_action -eq 'archive_outside_repo') {
        Write-Host ("  Would archive to: {0}" -f $target)
        Write-Host ("  Command preview: Move-Item -LiteralPath '<repo>/{0}' -Destination '<archive>/{1}'" -f $Action.path, $Action.archive_subfolder)
    } elseif ($Action.plan_action -eq 'compress_then_archive') {
        Write-Host ("  Would compress then archive under: {0}" -f $target)
        Write-Host ("  Command preview: Compress-Archive -LiteralPath '<repo>/{0}' -DestinationPath '<archive>/{1}/<safe-name>.zip'" -f $Action.path, $Action.archive_subfolder)
    } elseif ($Action.plan_action -eq 'delete_cache_only') {
        Write-Host ("  Would delete cache only after approval: {0}" -f $Action.path)
        Write-Host ("  Command preview: Remove-Item -LiteralPath '<repo>/{0}' -Recurse -Force" -f $Action.path)
    } else {
        Write-Host "  Investigate before any action; no command preview beyond inventory/checksum."
    }
    Write-Host ""
}
Write-Host "Evidence checks that must pass before future execution are listed in implementation_root/reports/repo_cleanup_dry_run_plan_001.json."
