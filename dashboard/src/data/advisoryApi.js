import { ADVISORY_RESPONSE_FIXTURES } from './advisoryResponseFixtures';

const HORIZON = 48;
const DEFAULT_BASE_URL = 'http://127.0.0.1:8088';

export function getAdvisoryApiBaseUrl() {
  return (import.meta.env.VITE_ADVISORY_API_BASE_URL || DEFAULT_BASE_URL).replace(/\/$/, '');
}

export function makeProposalFromFixture(response) {
  const schedule = Array.from({ length: HORIZON }, (_, step) => ({
    step,
    ev_kw: Number(response.submitted_schedule_kw?.[step] ?? response.counter_offer.recommended_max_ev_kw_by_time?.[step] ?? 0),
    station_id: 'station-demo',
    node_id: 'node-ev-1',
  }));
  const requestedEnergy = schedule.reduce((total, item) => total + item.ev_kw * 0.5, 0);
  return {
    schema_version: 'grid_ev_advisory.v1',
    proposal_id: `dashboard-${response.proposal_id}-${Date.now()}`,
    client_id: 'operator-dashboard',
    area_id: response.provenance?.area_id || 'demo-area-001',
    snapshot_id: response.provenance?.snapshot_id || 'demo-snapshot-48',
    timebase_minutes: 30,
    horizon_steps: HORIZON,
    submitted_schedule: schedule,
    requested_energy_kwh: Number(requestedEnergy.toFixed(6)),
    metadata: {
      source_fixture: response.proposal_id,
      dashboard_mode: 'live',
    },
  };
}

function finiteNumber(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function firstPresent(...values) {
  return values.find((value) => value !== undefined && value !== null && String(value).trim() !== '');
}

function normalizeTraceSeriesRows(stationTraceResponse, selectedAssetScope) {
  const sourceRows = Array.isArray(stationTraceResponse?.time_series) && stationTraceResponse.time_series.length
    ? stationTraceResponse.time_series
    : Array.isArray(selectedAssetScope?.p_kw_series)
      ? selectedAssetScope.p_kw_series
      : [];
  const byStep = new Map();
  sourceRows.forEach((row) => {
    const step = Number(row.step ?? row.time_index);
    if (!Number.isInteger(step) || step < 0 || step >= HORIZON) return;
    const kw = finiteNumber(row.p_kw ?? row.ev_kw ?? row.active_power_kw);
    byStep.set(step, {
      step,
      ev_kw: kw === null ? 0 : Math.max(0, kw),
    });
  });
  return {
    rows: Array.from({ length: HORIZON }, (_, step) => byStep.get(step) || { step, ev_kw: 0 }),
    sourceRowCount: sourceRows.length,
  };
}

function snapshotContextForScenario(scenarioLoad, advisoryContext) {
  const summary = scenarioLoad?.scenario_summary || {};
  const metadata = scenarioLoad?.metadata || scenarioLoad?.provenance || {};
  const contextSafe = advisoryContext?.safe_for_live_advisory === true
    && String(advisoryContext?.match_status || '').toLowerCase() === 'exact'
    && advisoryContext?.snapshot_id;
  if (contextSafe) {
    return {
      snapshotId: advisoryContext.snapshot_id,
      sequenceId: advisoryContext.sequence_id || advisoryContext.snapshot_id,
      areaId: advisoryContext.area_id || advisoryContext.secondary_area_id,
      sourceKind: advisoryContext.source_kind || 'advisory_snapshot_bridge',
      advisoryContext,
    };
  }
  const snapshotId = firstPresent(
    scenarioLoad?.snapshot_id,
    summary.snapshot_id,
    summary.sequence_id,
    summary.runtime_snapshot_id,
    summary.advisory_snapshot_id,
    metadata.snapshot_id,
    metadata.sequence_id,
  );
  return {
    snapshotId,
    sequenceId: firstPresent(summary.sequence_id, metadata.sequence_id, snapshotId),
    areaId: null,
    sourceKind: snapshotId ? 'scenario_payload' : (advisoryContext?.source_kind || null),
    advisoryContext,
  };
}

export function buildSelectedStationAdvisoryProposal({
  asset,
  regionKey,
  scenarioId,
  timeIndex = 0,
  stationTraceResponse,
  selectedAssetScope,
  scenarioLoad,
  advisoryContext,
  requestedKw,
} = {}) {
  const stationId = firstPresent(asset?.station_id, asset?.asset_id);
  const resolvedScenarioId = firstPresent(
    stationTraceResponse?.resolved_scenario_id,
    stationTraceResponse?.scenario_id,
    scenarioLoad?.scenario_id,
    scenarioId,
  );
  if (!stationId) {
    return {
      status: 'missing_station_trace',
      source_mode: 'unavailable',
      safe_to_evaluate: false,
      message: 'No selected EV station is available for advisory proposal mapping.',
    };
  }
  if (!resolvedScenarioId) {
    return {
      status: 'missing_scenario_id',
      source_mode: 'unavailable',
      safe_to_evaluate: false,
      station_id: stationId,
      message: 'A full scenario_id is required before a station advisory proposal can be evaluated.',
    };
  }

  const sourceMode = stationTraceResponse?.mode || selectedAssetScope?.trace_scope || 'unavailable';
  const { rows: traceRows, sourceRowCount } = normalizeTraceSeriesRows(stationTraceResponse, selectedAssetScope);
  const finiteTraceCount = traceRows.filter((row) => Number.isFinite(Number(row.ev_kw))).length;
  if (!sourceRowCount || !finiteTraceCount || (!stationTraceResponse && !selectedAssetScope?.active_in_selected_scenario)) {
    return {
      status: stationTraceResponse === null || stationTraceResponse === undefined ? 'support_api_unavailable' : 'missing_station_trace',
      source_mode: sourceMode,
      safe_to_evaluate: false,
      station_id: stationId,
      scenario_id: resolvedScenarioId,
      message: 'A station/PCC 48-step trace is required to seed a selected-station advisory proposal.',
    };
  }

  const snapshotContext = snapshotContextForScenario(scenarioLoad, advisoryContext);
  const snapshotId = snapshotContext.snapshotId;
  if (!snapshotId) {
    return {
      status: 'missing_snapshot',
      source_mode: sourceMode,
      safe_to_evaluate: false,
      station_id: stationId,
      scenario_id: resolvedScenarioId,
      advisory_context: advisoryContext || null,
      message: advisoryContext?.message || 'The selected support payload does not expose an advisory runtime snapshot_id/sequence_id, and the advisory snapshot bridge has no exact mapping for this scenario.',
      trace_step_count: traceRows.length,
      finite_trace_count: finiteTraceCount,
    };
  }

  const stationRequestedKw = finiteNumber(requestedKw);
  const submittedSchedule = traceRows.map((row) => ({
    step: row.step,
    ev_kw: stationRequestedKw === null ? row.ev_kw : stationRequestedKw,
    station_id: stationId,
    node_id: firstPresent(asset?.asset_pcc_synthetic_bus_id, asset?.electrical_node_id, asset?.synthetic_bus_id) || null,
  }));
  const requestedEnergy = submittedSchedule.reduce((total, item) => total + Number(item.ev_kw || 0) * 0.5, 0);
  const areaId = firstPresent(
    snapshotContext.areaId,
    scenarioLoad?.secondary_area_id,
    scenarioLoad?.ukpn_region_id,
    asset?.secondary_area_id,
    regionKey,
  );
  const proposal = {
    schema_version: 'grid_ev_advisory.v1',
    proposal_id: `final-twin-${stationId}-${Date.now()}`,
    client_id: 'final-twin-dashboard',
    area_id: areaId,
    snapshot_id: snapshotId,
    timebase_minutes: 30,
    horizon_steps: HORIZON,
    submitted_schedule: submittedSchedule,
    requested_energy_kwh: Number(requestedEnergy.toFixed(6)),
    metadata: {
      source_mode: sourceMode,
      dashboard_source: 'selected_station_scenario_mapper',
      region_key: regionKey,
      scenario_id: resolvedScenarioId,
      requested_scenario_id: scenarioId,
      station_id: stationId,
      asset_id: asset?.asset_id || null,
      pcc_bus_id: asset?.asset_pcc_synthetic_bus_id || null,
      time_index: Number(timeIndex || 0),
      trace_message: stationTraceResponse?.message || selectedAssetScope?.trace_label || null,
      advisory_snapshot_bridge: advisoryContext ? {
        status: advisoryContext.status,
        source_kind: advisoryContext.source_kind,
        match_status: advisoryContext.match_status,
        sequence_id: advisoryContext.sequence_id || null,
      } : null,
      truth_boundary: 'Proposal is seeded from station/PCC scenario trace; it is not a real observed session ledger.',
    },
  };
  return {
    status: 'valid_proposal',
    source_mode: sourceMode,
    safe_to_evaluate: true,
    station_id: stationId,
    scenario_id: resolvedScenarioId,
    snapshot_id: snapshotId,
    sequence_id: snapshotContext.sequenceId,
    area_id: areaId,
    advisory_context: advisoryContext || null,
    snapshot_source_kind: snapshotContext.sourceKind,
    trace_step_count: traceRows.length,
    finite_trace_count: finiteTraceCount,
    proposal,
    message: advisoryContext?.status === 'available'
      ? 'Exact advisory snapshot bridge context is available for this selected station/scenario.'
      : 'Selected station/scenario can be converted into an advisory ProposalRequest.',
  };
}

export async function evaluateSelectedStationProposal(input) {
  const mapping = input?.proposal ? input : buildSelectedStationAdvisoryProposal(input);
  if (mapping.status !== 'valid_proposal' || !mapping.proposal) {
    const error = new Error(mapping.message || mapping.status || 'selected_station_mapper_unavailable');
    error.mapping = mapping;
    throw error;
  }
  let advisory;
  try {
    advisory = await fetchAdvisoryJson('/v1/proposals/evaluate', {
      method: 'POST',
      body: JSON.stringify(mapping.proposal),
    });
  } catch (error) {
    error.mapping = mapping;
    error.requestBody = mapping.proposal;
    throw error;
  }
  return {
    mapping,
    advisory: {
      ...advisory,
      source_status: 'live advisory',
      api_evaluation_status: 'live_selected_station_scenario',
      raw_request_body: mapping.proposal,
      raw_response_body: advisory,
      proposal_mapping: {
        status: mapping.status,
        source_mode: mapping.source_mode,
        scenario_id: mapping.scenario_id,
        station_id: mapping.station_id,
        snapshot_id: mapping.snapshot_id,
        sequence_id: mapping.sequence_id,
        area_id: mapping.area_id,
        snapshot_source_kind: mapping.snapshot_source_kind,
      },
    },
  };
}

export function buildEvCompanyScheduleRequest(mapping, overrides = {}) {
  const proposal = mapping?.proposal;
  if (!proposal || !mapping?.safe_to_evaluate) {
    throw new Error(mapping?.message || 'Selected station is not ready for external schedule intake.');
  }
  const scheduleKw = overrides.schedule_kw || proposal.submitted_schedule.map((step) => Number(step.ev_kw || 0));
  if (!Array.isArray(scheduleKw) || scheduleKw.length !== HORIZON || scheduleKw.some((value) => !Number.isFinite(Number(value)) || Number(value) < 0)) {
    throw new Error('EV-company schedule_kw must contain exactly 48 nonnegative numeric values.');
  }
  return {
    schema_version: 'grid_ev_company_schedule.v1',
    request_id: overrides.request_id || `presentation-${Date.now()}`,
    client_id: overrides.client_id || 'ev-company-presentation',
    area_id: proposal.area_id,
    scenario_id: mapping.scenario_id || proposal.metadata?.scenario_id,
    station_id: mapping.station_id || proposal.metadata?.station_id,
    snapshot_id: proposal.snapshot_id,
    node_id: proposal.submitted_schedule[0]?.node_id || null,
    timebase_minutes: proposal.timebase_minutes || 30,
    schedule_kw: scheduleKw.map(Number),
    metadata: {
      presentation: true,
      dashboard_source: 'final_twin_external_schedule_intake',
      ...(overrides.metadata || {}),
    },
  };
}

export async function evaluateEvCompanySchedule(requestBody) {
  const advisory = await fetchAdvisoryJson('/v1/integrations/ev-company/schedules/evaluate', {
    method: 'POST',
    body: JSON.stringify(requestBody),
  });
  return {
    ...advisory,
    source_status: 'live EV-company API request',
    api_evaluation_status: 'external_ev_company_schedule_evaluated',
    raw_request_body: requestBody,
    raw_response_body: advisory,
    external_schedule_intake: {
      schema_version: requestBody.schema_version,
      request_id: requestBody.request_id,
      client_id: requestBody.client_id,
      station_id: requestBody.station_id,
      scenario_id: requestBody.scenario_id,
    },
  };
}

export async function fetchAdvisoryJson(path, options = {}) {
  const response = await fetch(`${getAdvisoryApiBaseUrl()}${path}`, {
    ...options,
    headers: {
      Accept: 'application/json',
      ...(options.body ? { 'Content-Type': 'application/json' } : {}),
      ...(options.headers || {}),
    },
  });
  const contentType = response.headers.get('content-type') || '';
  const payload = contentType.includes('application/json') ? await response.json() : await response.text();
  if (!response.ok) {
    const error = new Error(payload?.detail?.error_code || response.statusText || 'advisory_api_error');
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

export async function loadAdvisoryOverview() {
  const [health, activeModel, snapshots, monitoring] = await Promise.all([
    fetchAdvisoryJson('/health'),
    fetchAdvisoryJson('/v1/models/active'),
    fetchAdvisoryJson('/v1/snapshots'),
    fetchAdvisoryJson('/v1/monitoring/summary'),
  ]);
  return { health, activeModel, snapshots: snapshots.snapshots || [], monitoring };
}

export async function loadAdvisoryEvaluationByAudit(auditId) {
  if (!auditId) return null;
  return fetchAdvisoryJson(`/v1/evaluations/${encodeURIComponent(auditId)}`);
}

export async function loadAdvisoryEvaluationDetail(auditId) {
  if (!auditId) return null;
  return fetchAdvisoryJson(`/v1/evaluations/${encodeURIComponent(auditId)}/detail`);
}

export async function findAdvisoryEvaluations({ stationId, scenarioId, limit = 10 } = {}) {
  const params = new URLSearchParams();
  if (stationId) params.set('station_id', stationId);
  if (scenarioId) params.set('scenario_id', scenarioId);
  params.set('limit', String(limit));
  return fetchAdvisoryJson(`/v1/evaluations?${params.toString()}`);
}

export async function restorePersistedAdvisory({ auditId, stationId, scenarioId } = {}) {
  let detail = null;
  if (auditId) {
    detail = await loadAdvisoryEvaluationDetail(auditId);
    const stationMatches = !stationId || String(detail?.station_id || '') === String(stationId);
    const scenarioMatches = !scenarioId || String(detail?.scenario_id || '') === String(scenarioId);
    if (!stationMatches || !scenarioMatches) detail = null;
  }
  if (!detail && stationId && scenarioId) {
    const search = await findAdvisoryEvaluations({ stationId, scenarioId, limit: 1 });
    const newest = search?.results?.[0];
    if (!newest?.audit_id) return null;
    detail = await loadAdvisoryEvaluationDetail(newest.audit_id);
  }
  if (!detail?.response) return null;
  return {
    ...detail.response,
    source_status: 'persisted live result',
    api_evaluation_status: 'persisted_exact_station_scenario',
    persisted_result: true,
    persisted_detail: detail,
    raw_request_body: detail.request || null,
    raw_response_body: detail.response || null,
  };
}

export async function evaluateFixtureResponse(response) {
  const proposal = makeProposalFromFixture(response);
  const advisory = await fetchAdvisoryJson('/v1/proposals/evaluate', {
    method: 'POST',
    body: JSON.stringify(proposal),
  });
  return {
    ...advisory,
    submitted_schedule_kw: proposal.submitted_schedule.map((step) => step.ev_kw),
  };
}

export function fixtureByVerdict(verdict) {
  return ADVISORY_RESPONSE_FIXTURES.find((item) => item.verdict === verdict) || ADVISORY_RESPONSE_FIXTURES[0];
}

export function fixtureByKind(kind) {
  const normalized = String(kind || 'OK').toUpperCase();
  return ADVISORY_RESPONSE_FIXTURES.find((item) => String(item.fixture_kind || item.verdict).toUpperCase() === normalized)
    || fixtureByVerdict(normalized)
    || ADVISORY_RESPONSE_FIXTURES[0];
}
