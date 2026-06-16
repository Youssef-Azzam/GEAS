export const CHART_READY_REGION = 'phase3_9_secondary_area_LPN-S000000006019';
export const CHART_READY_SCENARIO = 'pf_surrogate_v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas_v3_online_011_batch_2::phase3_9_secondary_area_LPN_S000000006019::boundary_safe_2';
export const CHART_READY_STATION = '137778';
export const GOLDEN_DEMO_LABEL = 'Golden V3 physical support-backed case';

const GOLDEN_DEMO_BASE = {
  bundleKey: 'v3',
  regionKey: CHART_READY_REGION,
  scenarioId: CHART_READY_SCENARIO,
  stationId: CHART_READY_STATION,
  objectType: 'ev_station',
  viewScope: 'evArea',
  layerPreset: 'demand',
  timeIndex: 36,
  demoLabel: GOLDEN_DEMO_LABEL,
  sourceMode: 'v3_physical_support_api_area_ev_trace_fallback',
};

export const FINAL_TWIN_DEMO_PRESETS = {
  golden: {
    ...GOLDEN_DEMO_BASE,
    role: 'ev_operator',
    workspace: 'ev',
    stationTab: 'sessions',
  },
  golden_operator: {
    ...GOLDEN_DEMO_BASE,
    role: 'grid_operator',
    workspace: 'overview',
    viewScope: 'engineering',
    layerPreset: 'electrical',
    stationTab: 'summary',
  },
  golden_ev: {
    ...GOLDEN_DEMO_BASE,
    role: 'ev_operator',
    workspace: 'ev',
    stationTab: 'advisory',
  },
  golden_admin: {
    ...GOLDEN_DEMO_BASE,
    role: 'admin',
    workspace: 'overview',
    viewScope: 'engineering',
    layerPreset: 'electrical',
    stationTab: 'raw',
  },
  operator_solved_pf: {
    role: 'grid_operator',
    bundleKey: 'v3',
    regionKey: CHART_READY_REGION,
    scenarioId: CHART_READY_SCENARIO,
    workspace: 'overview',
    viewScope: 'engineering',
    layerPreset: 'electrical',
    timeIndex: 36,
  },
  ev_station_trace: {
    role: 'ev_operator',
    bundleKey: 'v3',
    regionKey: CHART_READY_REGION,
    scenarioId: CHART_READY_SCENARIO,
    stationId: CHART_READY_STATION,
    objectType: 'ev_station',
    workspace: 'ev',
    stationTab: 'sessions',
    viewScope: 'evArea',
    layerPreset: 'demand',
    timeIndex: 36,
  },
  admin_data_truth: {
    role: 'admin',
    bundleKey: 'v3',
    regionKey: CHART_READY_REGION,
    scenarioId: CHART_READY_SCENARIO,
    workspace: 'overview',
    viewScope: 'engineering',
    layerPreset: 'electrical',
    timeIndex: 36,
  },
  advisory_fixture: {
    role: 'ev_operator',
    bundleKey: 'v3',
    regionKey: CHART_READY_REGION,
    scenarioId: CHART_READY_SCENARIO,
    stationId: CHART_READY_STATION,
    objectType: 'ev_station',
    workspace: 'ev',
    stationTab: 'advisory',
    viewScope: 'evArea',
    layerPreset: 'demand',
    advisoryKind: 'OK',
    timeIndex: 36,
  },
  chart_ready: {
    role: 'grid_operator',
    bundleKey: 'v3',
    regionKey: CHART_READY_REGION,
    scenarioId: CHART_READY_SCENARIO,
    workspace: 'overview',
    viewScope: 'engineering',
    layerPreset: 'electrical',
    timeIndex: 36,
  },
};

export function normalizedDemoValue(value) {
  return String(value || '').trim().toLowerCase().replace(/[-\s]+/g, '_');
}

export function demoPresetConfig(value) {
  const key = normalizedDemoValue(value);
  return FINAL_TWIN_DEMO_PRESETS[key] || null;
}

export function demoPresetDisplayLabel(value, preset) {
  if (!value || !preset) return '';
  if (preset.demoLabel) return `Demo preset: ${preset.demoLabel}`;
  return `Demo preset: ${String(value).replaceAll('_', ' ')}`;
}
