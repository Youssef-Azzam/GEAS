const DEFAULT_EVSIDE_BASE_URL = 'http://127.0.0.1:8090';

export function getEvsideApiBaseUrl() {
  return (import.meta.env.VITE_EVSIDE_API_BASE_URL || DEFAULT_EVSIDE_BASE_URL).replace(/\/$/, '');
}

async function fetchEvsideJson(path, options = {}) {
  const response = await fetch(`${getEvsideApiBaseUrl()}${path}`, {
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
    const error = new Error(payload?.detail || payload?.message || response.statusText || 'evside_api_error');
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

export async function loadEvsideStatus() {
  return fetchEvsideJson('/health');
}

export async function loadEvsideRecommendation(request) {
  return fetchEvsideJson('/v1/recommendations', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export function buildEvsideRecommendationRequest({
  selectedStation,
  stations = [],
  scenarioId,
  timeIndex = 0,
  advisoryResult = null,
  sessionContext = null,
} = {}) {
  const selectedStationId = selectedStation?.station_id || selectedStation?.asset_id || null;
  const candidates = stations
    .filter((station) => station?.station_id || station?.asset_id)
    .map((station) => ({
      station_id: String(station.station_id || station.asset_id),
      area_id: station.secondary_area_id || null,
      capacity_kw: Number(station.assigned_kw ?? station.p_ev_capacity_kw ?? 0),
      available: station.action_available !== false,
      connector_type: station.connector_type || station.charger_current_type || null,
    }));
  const advisoryByStation = {};
  if (selectedStationId && advisoryResult?.verdict) {
    const stress = (advisoryResult?.predictions?.stress_score || []).map(Number).filter(Number.isFinite);
    advisoryByStation[selectedStationId] = {
      verdict: advisoryResult.verdict,
      source: advisoryResult?.execution?.decision_source || advisoryResult?.source_status || null,
      stress_score: stress.length ? Math.max(...stress) : null,
      audit_id: advisoryResult.audit_id || null,
    };
  }
  return {
    request_id: `final-twin-evside-${Date.now()}`,
    scenario_id: scenarioId || null,
    time_index: Number(timeIndex || 0),
    current_station_id: selectedStationId,
    candidate_stations: candidates,
    advisory_by_station: advisoryByStation,
    session_context: sessionContext || {},
    driver_context: {
      source: 'final_twin_dashboard',
      truth_boundary: 'EV-side ranks stations; DigitalTwin supplies grid advisory truth.',
    },
  };
}

export function portableEvsideFallback(error) {
  return {
    mode: 'portable',
    selected_station_id: null,
    candidates: [],
    message: 'Portable context pending live integration.',
    limitations: [
      'does_not_solve_power_flow',
      'does_not_predict_voltage',
      'digitaltwin_advisory_is_grid_truth',
    ],
    error: error?.message || String(error || 'EV-side API unavailable'),
  };
}
