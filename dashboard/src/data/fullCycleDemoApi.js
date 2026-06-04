import { buildEvCompanyScheduleRequest, evaluateEvCompanySchedule } from './advisoryApi';
import { buildEvsideRecommendationRequest, loadEvsideRecommendation, portableEvsideFallback } from './evsideApi';
import { createWhatIfSimulationJob, loadWhatIfSimulationJob } from './loadFinalTwin';
import { loadFallbackJob, loadScenarioOpfOverlay, submitFallbackJob } from './opfOverlayApi';
import { buildSchedulePreset, scheduleRowsForSimulation } from './schedulePresets';

const TRUTH_BOUNDARY = 'Presentation demo orchestration; not utility operational approval.';

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export function makeFullCycleId() {
  return `demo-cycle-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
}

export function cycleStep(name, status = 'pending', extra = {}) {
  return {
    name,
    status,
    elapsed_ms: extra.elapsed_ms ?? null,
    message: extra.message || '',
    ...extra,
  };
}

export async function timedCycleStep(name, runner) {
  const started = nowMs();
  try {
    const result = await runner();
    return {
      result,
      step: cycleStep(name, 'complete', {
        elapsed_ms: Math.round(nowMs() - started),
      }),
    };
  } catch (error) {
    return {
      result: null,
      error,
      step: cycleStep(name, 'failed', {
        elapsed_ms: Math.round(nowMs() - started),
        message: error?.message || String(error || 'step failed'),
      }),
    };
  }
}

export function initialCycleRecord({ scenarioId, stationId, schedulePreset = 'safe_like' } = {}) {
  return {
    cycle_id: makeFullCycleId(),
    scenario_id: scenarioId || null,
    station_id: stationId || null,
    schedule_preset: schedulePreset,
    steps: [
      cycleStep('evside_recommendation', 'pending'),
      cycleStep('schedule_intake', 'pending'),
      cycleStep('advisory_runtime', 'pending'),
      cycleStep('fallback_job', 'not_attempted'),
      cycleStep('pf_simulation', 'optional'),
    ],
    audit_id: null,
    fallback_job_id: null,
    truth_boundary: TRUTH_BOUNDARY,
  };
}

export function replaceCycleStep(cycle, nextStep) {
  const steps = cycle?.steps || [];
  const found = steps.some((step) => step.name === nextStep.name);
  return {
    ...(cycle || initialCycleRecord()),
    steps: found
      ? steps.map((step) => (step.name === nextStep.name ? { ...step, ...nextStep } : step))
      : [...steps, nextStep],
  };
}

export function buildFullCycleScheduleRequest(mapping, presetKey, options = {}) {
  const preset = buildSchedulePreset(mapping, presetKey, { station: options.station });
  const request = buildEvCompanyScheduleRequest(mapping, {
    request_id: options.request_id || `${preset.preset_key}-${Date.now()}`,
    client_id: options.client_id || 'ev-company-full-cycle-demo',
    schedule_kw: preset.schedule_kw,
    metadata: {
      full_cycle_demo: true,
      schedule_preset: preset.preset_key,
      schedule_source: preset.source,
      original_peak_kw: preset.original_peak_kw,
      requested_peak_kw: preset.metrics.peak_kw,
      requested_energy_kwh: preset.metrics.requested_energy_kwh,
      truth_boundary: preset.truth_boundary,
      ...(options.metadata || {}),
    },
  });
  return { request, preset };
}

export async function evaluateFullCycleSchedule(mapping, presetKey, options = {}) {
  const { request, preset } = buildFullCycleScheduleRequest(mapping, presetKey, options);
  const advisory = await evaluateEvCompanySchedule(request);
  return { request, preset, advisory };
}

export async function requestEvsideFullCycleRecommendation({
  selectedStation,
  stations = [],
  scenarioId,
  timeIndex = 0,
  advisoryResult = null,
  sessionContext = null,
} = {}) {
  const request = buildEvsideRecommendationRequest({
    selectedStation,
    stations,
    scenarioId,
    timeIndex,
    advisoryResult,
    sessionContext,
  });
  try {
    const response = await loadEvsideRecommendation(request);
    return { request, response };
  } catch (error) {
    return {
      request,
      response: portableEvsideFallback(error),
      error,
    };
  }
}

export async function submitFullCyclePfSimulation({
  mapping,
  preset,
  regionKey,
  scenarioId,
  station,
  runRealPf = false,
} = {}) {
  if (!mapping?.proposal || !preset?.schedule_kw) {
    throw new Error('A valid advisory proposal and schedule preset are required for PF simulation.');
  }
  const payload = {
    region_key: regionKey,
    scenario_id: scenarioId || mapping.scenario_id || mapping.proposal.metadata?.scenario_id,
    asset_id: station?.asset_id || mapping.station_id || mapping.proposal.metadata?.station_id,
    pcc_bus_id: station?.asset_pcc_synthetic_bus_id || mapping.proposal.submitted_schedule?.[0]?.node_id || null,
    run_real_pf: Boolean(runRealPf),
    schedule_rows: scheduleRowsForSimulation(preset.schedule_kw, { mapping, station }),
    source: 'full_cycle_demo',
    caveat: TRUTH_BOUNDARY,
  };
  const job = await createWhatIfSimulationJob(payload);
  return { payload, job };
}

export async function loadFullCyclePfSimulationJob(jobId) {
  return loadWhatIfSimulationJob(jobId);
}

export async function submitFullCycleFallbackJob(mapping) {
  if (!mapping?.proposal) {
    throw new Error('A valid advisory proposal is required before submitting OPF/AC-PF fallback.');
  }
  return submitFallbackJob(mapping.proposal);
}

export async function loadFullCycleFallbackJob(jobId) {
  return loadFallbackJob(jobId);
}

export async function loadFullCycleCachedOverlay(regionKey, scenarioId) {
  if (!regionKey || !scenarioId) throw new Error('regionKey and scenarioId are required to load cached OPF overlay.');
  return loadScenarioOpfOverlay(regionKey, scenarioId);
}

export function advisoryTimingSummary(advisory, uiElapsedMs = null) {
  return {
    ui_elapsed_ms: uiElapsedMs,
    advisory_latency_ms: advisory?.latency_ms ?? null,
    model_source: advisory?.execution?.model_source || advisory?.provenance?.model_source || advisory?.model_status || null,
    decision_source: advisory?.execution?.decision_source || advisory?.provenance?.decision_source || null,
    promotion_status: advisory?.execution?.promotion_status || advisory?.provenance?.promotion_status || null,
    fallback_status: advisory?.execution?.fallback_status || advisory?.provenance?.fallback_status || advisory?.fallback?.state || null,
    verdict: advisory?.verdict || null,
    audit_id: advisory?.audit_id || null,
  };
}

export const FULL_CYCLE_TRUTH_BOUNDARY = TRUTH_BOUNDARY;
