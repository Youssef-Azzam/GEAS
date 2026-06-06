# Phase 1 Ingestion Validation Report

**Report Date:** 2026-04-14
**Status:** PASS

## Acceptance Criteria

- `twin_definition_memo`: **PASS**
- `governance_registry`: **PASS**
- `all_required_source_files_ingested`: **PASS**
- `raw_storage_layout_implemented`: **PASS**
- `schema_registry_populated`: **PASS**
- `manifest_unique_and_complete`: **PASS**
- `no_modifications_detected`: **PASS**
- `scripts_reproducible`: **PASS**
- `data_manifest_versioned`: **PASS**
- `checksums_valid`: **PASS**

## Inventory Reconciliation

| Metric | Value |
|--------|-------|
| Expected files | 988 |
| Raw files present | 988 |
| Manifest entries | 988 |
| Manifest unique paths | 988 |
| Schema registry entries | 988 |
| Files verified | 988 |
| Files failed | 0 |
| Total data volume (GB) | 143.85 |

## Source Summary

| Source | Expected | Actual | Size (GB) | Total Rows | Status |
|--------|----------|--------|-----------|------------|--------|
| optimise_prime | 952 | 952 | 142.66 | 1,296,061,289 | PASS |
| simbench | 17 | 17 | 0.10 | 412,274 | PASS |
| ukpn | 19 | 19 | 1.09 | 18,771,209 | PASS |