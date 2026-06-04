const AUTH_STORAGE_KEY = 'geas_auth_session';
const BUNDLE_STORAGE_KEY = 'geas_final_twin_bundle';
const DEFAULT_FINAL_TWIN_API_BASE_URL = 'http://127.0.0.1:5178';
const ENABLE_EMPIRICAL_TWIN =
  String(import.meta.env.VITE_ENABLE_EMPIRICAL_TWIN || '').toLowerCase() === '1'
  || String(import.meta.env.VITE_ENABLE_EMPIRICAL_TWIN || '').toLowerCase() === 'true';

export const FINAL_TWIN_BUNDLES = {
  v3: {
    key: 'v3',
    label: 'V3 Physical',
    base: '/data/final-twin-v3',
    description: 'Solved V3 physical PF bundle',
    bundle_truth_mode: 'v3_physical',
    source_kind: 'static_dashboard_bundle',
    pf_support_mode: 'support_api_optional',
    solved_pf_available: true,
    static_topology_only: false,
    training_diversity_bundle: false,
    fixture_advisory: false,
    truthLabel: 'V3 Physical - solved dashboard bundle',
    truthDetail: 'Default dashboard truth. Static topology, scenario summaries, and solved labels are allowed; detailed PF replay still depends on the support API payload for the selected scenario.',
  },
  'empirical-balanced': {
    key: 'empirical-balanced',
    label: 'Empirical Balanced',
    base: '/data/final-twin-v3-empirical-balanced',
    description: 'V3 empirical-balanced topology and planned scenario bundle',
    bundle_truth_mode: 'v3_empirical_balanced',
    source_kind: 'training_diversity_bundle',
    pf_support_mode: 'not_assumed',
    solved_pf_available: false,
    static_topology_only: true,
    training_diversity_bundle: true,
    fixture_advisory: false,
    truthLabel: 'Empirical Balanced - training/scenario diversity bundle',
    truthDetail: 'Useful for scenario diversity and topology coverage. Do not present it as solved PF dashboard truth unless a live support payload is loaded for the selected scenario.',
  },
};

export function getFinalTwinBundleKey() {
  try {
    const params = new URLSearchParams(window.location.search);
    const requested = params.get('twin') || params.get('bundle');
    const normalizedRequested = requested === 'empirical-balanced' && !ENABLE_EMPIRICAL_TWIN ? 'v3' : requested;
    if (normalizedRequested && FINAL_TWIN_BUNDLES[normalizedRequested]) {
      if (requested && requested !== normalizedRequested) {
        params.set('twin', normalizedRequested);
        const next = `${window.location.pathname}?${params.toString()}${window.location.hash || ''}`;
        window.history.replaceState({}, '', next);
      }
      localStorage.setItem(BUNDLE_STORAGE_KEY, normalizedRequested);
      return normalizedRequested;
    }
    const saved = localStorage.getItem(BUNDLE_STORAGE_KEY);
    if (saved === 'empirical-balanced' && !ENABLE_EMPIRICAL_TWIN) {
      localStorage.setItem(BUNDLE_STORAGE_KEY, 'v3');
      return 'v3';
    }
    return FINAL_TWIN_BUNDLES[saved] ? saved : 'v3';
  } catch {
    return 'v3';
  }
}

export function setFinalTwinBundleKey(bundleKey) {
  if (bundleKey === 'empirical-balanced' && !ENABLE_EMPIRICAL_TWIN) {
    localStorage.setItem(BUNDLE_STORAGE_KEY, 'v3');
    return 'v3';
  }
  if (!FINAL_TWIN_BUNDLES[bundleKey]) return 'v3';
  localStorage.setItem(BUNDLE_STORAGE_KEY, bundleKey);
  return bundleKey;
}

export function getVisibleFinalTwinBundles() {
  return Object.values(FINAL_TWIN_BUNDLES).filter((bundle) => bundle.key !== 'empirical-balanced' || ENABLE_EMPIRICAL_TWIN);
}

export function getFinalTwinBundleInfo(bundleKey = getFinalTwinBundleKey()) {
  return FINAL_TWIN_BUNDLES[bundleKey] || FINAL_TWIN_BUNDLES.v3;
}

export function resetFinalTwinBundleToPhysical() {
  try {
    localStorage.setItem(BUNDLE_STORAGE_KEY, 'v3');
  } catch {
    // localStorage can be unavailable in test or privacy contexts.
  }
  return 'v3';
}

/*
 * Public deployment boundary:
 * The empirical-balanced bundle is a research/training diversity view, not a
 * guaranteed solved-PF replay view. The public dashboard represents PowerFlow
 * evidence, so production defaults to V3 Physical and archives empirical mode
 * unless VITE_ENABLE_EMPIRICAL_TWIN is explicitly enabled for research builds.
 */
export function isEmpiricalTwinEnabled() {
  return ENABLE_EMPIRICAL_TWIN;
}

/*
 * Backward-compatible aliases are intentionally below the public helpers.
 * Stale browser URLs/localStorage entries from the old deployment are coerced
 * to V3 Physical above instead of leaving the dashboard in non-PF mode.
 */
export function __legacyGetFinalTwinBundleKeyForTestsOnly() {
  try {
    const params = new URLSearchParams(window.location.search);
    const requested = params.get('twin') || params.get('bundle');
    if (requested && FINAL_TWIN_BUNDLES[requested]) {
      localStorage.setItem(BUNDLE_STORAGE_KEY, requested);
      return requested;
    }
    const saved = localStorage.getItem(BUNDLE_STORAGE_KEY);
    return FINAL_TWIN_BUNDLES[saved] ? saved : 'v3';
  } catch {
    return 'v3';
  }
}

export function safeFinalTwinChunkName(value) {
  return String(value || 'unknown').replace(/[^A-Za-z0-9_.-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 160) || 'unknown';
}

export function resolveFinalTwinScenarioId(scenarios = [], requestedValue = '', regionKey = '') {
  const requested = String(requestedValue || '').trim();
  if (!requested) {
    return {
      status: 'missing',
      scenario: null,
      resolvedScenarioId: '',
      requested,
      ambiguity: false,
      candidateCount: 0,
      warning: 'No scenario was requested.',
    };
  }

  const normalize = (value) => String(value || '').trim().toLowerCase();
  const requestedNorm = normalize(requested);
  const requestedSafe = normalize(safeFinalTwinChunkName(requested));
  const regionNorm = normalize(regionKey);
  const all = Array.isArray(scenarios) ? scenarios.filter(Boolean) : [];
  const scoped = regionNorm
    ? all.filter((scenario) => [scenario.region_key, scenario.ukpn_region_id, scenario.secondary_area_id].some((value) => normalize(value) === regionNorm))
    : all;
  const searchSet = scoped.length ? scoped : all;

  const exact = searchSet.filter((scenario) => normalize(scenario.scenario_id) === requestedNorm);
  const safeExact = searchSet.filter((scenario) => normalize(safeFinalTwinChunkName(scenario.scenario_id)) === requestedSafe);
  const familyExact = searchSet.filter((scenario) => normalize(scenario.scenario_family || scenario.scenario_name) === requestedNorm);
  const familyContains = searchSet.filter((scenario) => {
    const family = normalize(scenario.scenario_family || scenario.scenario_name);
    return family && (family.includes(requestedNorm) || requestedNorm.includes(family));
  });
  const candidates = exact.length ? exact : safeExact.length ? safeExact : familyExact.length ? familyExact : familyContains;
  if (!candidates.length) {
    return {
      status: 'unresolved',
      scenario: null,
      resolvedScenarioId: '',
      requested,
      ambiguity: false,
      candidateCount: 0,
      warning: `Scenario "${requested}" did not match a full scenario_id or scenario family in the selected region.`,
    };
  }

  const sorted = [...candidates].sort((a, b) => (
    Number(b.stress_max || b.max_loading_percent || 0) - Number(a.stress_max || a.max_loading_percent || 0)
    || String(a.scenario_id || '').localeCompare(String(b.scenario_id || ''))
  ));
  const ambiguity = sorted.length > 1 && !exact.length && !safeExact.length;
  if (ambiguity) {
    return {
      status: 'ambiguous',
      scenario: null,
      resolvedScenarioId: '',
      requested,
      ambiguity: true,
      candidateCount: sorted.length,
      warning: `Scenario "${requested}" matched ${sorted.length} candidates in this region; select a full scenario_id.`,
      candidates: sorted.slice(0, 8).map((item) => ({
        scenario_id: item.scenario_id,
        scenario_family: item.scenario_family,
        region_key: item.region_key,
        overall_tier: item.overall_tier,
      })),
    };
  }
  const scenario = sorted[0];
  return {
    status: scenario.scenario_id === requested ? 'exact' : 'resolved',
    scenario,
    resolvedScenarioId: scenario.scenario_id,
    requested,
    ambiguity: false,
    candidateCount: sorted.length,
    warning: scenario.scenario_id === requested
      ? ''
      : `Scenario "${requested}" resolved to full scenario_id ${scenario.scenario_id}.`,
    candidates: sorted.slice(0, 8).map((item) => ({
      scenario_id: item.scenario_id,
      scenario_family: item.scenario_family,
      region_key: item.region_key,
      overall_tier: item.overall_tier,
    })),
  };
}

function finalTwinBase(bundleKey) {
  return getFinalTwinBundleInfo(bundleKey).base;
}

export function getFinalTwinApiBaseUrl() {
  const configured = import.meta.env.VITE_FINAL_TWIN_API_BASE_URL;
  if (configured !== undefined) return String(configured).replace(/\/$/, '');
  try {
    if (window.location.port === '5178') return window.location.origin;
    if (!['localhost', '127.0.0.1', '::1'].includes(window.location.hostname)) {
      return window.location.origin;
    }
  } catch {
    // Browser-only helper; keep default when window is not available.
  }
  return DEFAULT_FINAL_TWIN_API_BASE_URL;
}

export function authHeaders() {
  try {
    const saved = localStorage.getItem(AUTH_STORAGE_KEY);
    if (!saved) return {};
    const session = JSON.parse(saved);
    return session?.token ? { Authorization: `Bearer ${session.token}` } : {};
  } catch {
    return {};
  }
}

export async function loadFinalTwinStartup(bundleKey) {
  const base = finalTwinBase(bundleKey);
  const [manifest, summary, regionIndex, scenarioIndex] = await Promise.all([
    loadJson(`${base}/manifest.json`),
    loadJson(`${base}/summary.json`),
    loadJson(`${base}/region_index.json`),
    loadJson(`${base}/scenario_index.json`),
  ]);
  return { manifest, summary, regionIndex, scenarioIndex };
}

export async function loadFinalTwinRegion(regionKey, bundleKey) {
  const base = `${finalTwinBase(bundleKey)}/regions/${encodeURIComponent(regionKey)}`;
  const [
    nodes,
    edges,
    cables,
    assets,
    loads,
    transformers,
    scenarios,
    validation,
    gnn,
  ] = await Promise.all([
    loadJsonWithGzipFallback(`${base}/nodes.json`),
    loadJsonWithGzipFallback(`${base}/edges.json`),
    loadJsonWithGzipFallback(`${base}/cables.json`),
    loadJsonWithGzipFallback(`${base}/assets.json`),
    loadJsonWithGzipFallback(`${base}/loads.json`),
    loadJsonWithGzipFallback(`${base}/transformers.json`),
    loadJsonWithGzipFallback(`${base}/scenarios.json`),
    loadJsonWithGzipFallback(`${base}/validation.json`),
    loadJsonWithGzipFallback(`${base}/gnn.json`),
  ]);
  return { nodes, edges, cables, assets, loads, transformers, scenarios, validation, gnn };
}

const areaDetailCache = new Map();

export async function loadFinalTwinAreaDetail(regionKey) {
  return loadFinalTwinAreaDetailForBundle(regionKey, getFinalTwinBundleKey());
}

export async function loadFinalTwinAreaDetailForBundle(regionKey, bundleKey) {
  if (!regionKey) return null;
  const cacheKey = `${bundleKey || 'v3'}:${regionKey}`;
  if (areaDetailCache.has(cacheKey)) return areaDetailCache.get(cacheKey);
  const base = `${finalTwinBase(bundleKey)}/regions/${encodeURIComponent(regionKey)}/area-detail.json`;
  let payload = null;
  try {
    payload = await loadApiJsonWithRetry(`/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/detail`, 3);
  } catch {
    payload = await loadJsonWithGzipFallback(base);
  }
  areaDetailCache.set(cacheKey, payload);
  if (areaDetailCache.size > 10) {
    const firstKey = areaDetailCache.keys().next().value;
    areaDetailCache.delete(firstKey);
  }
  return payload;
}

const objectDetailCache = new Map();

export async function loadFinalTwinObjectDetailForBundle(regionKey, objectType, objectId, options = {}) {
  if (!regionKey || !objectType || !objectId) return null;
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  const params = new URLSearchParams();
  if (options.scenarioId) params.set('scenario_id', options.scenarioId);
  if (options.step !== undefined && options.step !== null) params.set('step', String(options.step));
  params.set('bundle_key', bundleKey);
  const cacheKey = `${bundleKey}:${regionKey}:${objectType}:${objectId}:${params.toString()}`;
  if (objectDetailCache.has(cacheKey)) return objectDetailCache.get(cacheKey);
  const payload = await loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/objects/${encodeURIComponent(objectType)}/${encodeURIComponent(objectId)}?${params.toString()}`,
    2,
  );
  objectDetailCache.set(cacheKey, payload);
  if (objectDetailCache.size > 60) {
    const firstKey = objectDetailCache.keys().next().value;
    objectDetailCache.delete(firstKey);
  }
  return payload;
}

const stationTraceCache = new Map();

export async function loadFinalTwinStationTraceForBundle(regionKey, stationId, options = {}) {
  if (!regionKey || !stationId) return null;
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  const params = new URLSearchParams();
  if (options.scenarioId) params.set('scenario_id', options.scenarioId);
  if (options.assetId) params.set('asset_id', options.assetId);
  if (options.syntheticBusId) params.set('synthetic_bus_id', options.syntheticBusId);
  if (options.pccBusId) params.set('pcc_bus_id', options.pccBusId);
  params.set('bundle_key', bundleKey);
  const cacheKey = `${bundleKey}:${regionKey}:${stationId}:${params.toString()}`;
  if (stationTraceCache.has(cacheKey)) return stationTraceCache.get(cacheKey);
  const payload = await loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/stations/${encodeURIComponent(stationId)}/trace?${params.toString()}`,
    2,
  );
  stationTraceCache.set(cacheKey, payload);
  if (stationTraceCache.size > 60) {
    const firstKey = stationTraceCache.keys().next().value;
    stationTraceCache.delete(firstKey);
  }
  return payload;
}

const advisoryContextCache = new Map();

export async function loadFinalTwinAdvisoryContextForBundle(regionKey, scenarioId, options = {}) {
  if (!regionKey || !scenarioId) return null;
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  const params = new URLSearchParams();
  params.set('bundle_key', bundleKey);
  const cacheKey = `${bundleKey}:${regionKey}:${scenarioId}:${params.toString()}`;
  if (advisoryContextCache.has(cacheKey)) return advisoryContextCache.get(cacheKey);
  const payload = await loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenarios/${encodeURIComponent(scenarioId)}/advisory-context?${params.toString()}`,
    2,
  );
  advisoryContextCache.set(cacheKey, payload);
  if (advisoryContextCache.size > 80) {
    const firstKey = advisoryContextCache.keys().next().value;
    advisoryContextCache.delete(firstKey);
  }
  return payload;
}

const coverageSummaryCache = new Map();
const regionScenarioCoverageCache = new Map();
const scenarioCoverageCache = new Map();

export async function loadFinalTwinCoverageSummary(options = {}) {
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  if (coverageSummaryCache.has(bundleKey)) return coverageSummaryCache.get(bundleKey);
  const payload = await loadApiJsonWithRetry('/api/pf-surrogate/coverage/summary', 2);
  coverageSummaryCache.set(bundleKey, payload);
  return payload;
}

export async function loadFinalTwinRegionScenarioCoverage(regionKey, options = {}) {
  if (!regionKey) return null;
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  const cacheKey = `${bundleKey}:${regionKey}`;
  if (regionScenarioCoverageCache.has(cacheKey)) return regionScenarioCoverageCache.get(cacheKey);
  const payload = await loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenario-coverage`,
    2,
  );
  regionScenarioCoverageCache.set(cacheKey, payload);
  if (regionScenarioCoverageCache.size > 24) {
    const firstKey = regionScenarioCoverageCache.keys().next().value;
    regionScenarioCoverageCache.delete(firstKey);
  }
  return payload;
}

export async function resolveFinalTwinScenarioWithSupport(regionKey, scenarioValue, options = {}) {
  if (!regionKey || !scenarioValue) return null;
  const params = new URLSearchParams();
  params.set('scenario', scenarioValue);
  if (options.bundleKey) params.set('bundle_key', options.bundleKey);
  return loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenario-resolve?${params.toString()}`,
    2,
  );
}

export async function loadFinalTwinScenarioCoverage(regionKey, scenarioId, options = {}) {
  if (!regionKey || !scenarioId) return null;
  const bundleKey = options.bundleKey || getFinalTwinBundleKey();
  const cacheKey = `${bundleKey}:${regionKey}:${scenarioId}`;
  if (scenarioCoverageCache.has(cacheKey)) return scenarioCoverageCache.get(cacheKey);
  const params = new URLSearchParams();
  params.set('bundle_key', bundleKey);
  const payload = await loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenarios/${encodeURIComponent(scenarioId)}/coverage?${params.toString()}`,
    2,
  );
  scenarioCoverageCache.set(cacheKey, payload);
  if (scenarioCoverageCache.size > 80) {
    const firstKey = scenarioCoverageCache.keys().next().value;
    scenarioCoverageCache.delete(firstKey);
  }
  return payload;
}

export async function loadFinalTwinOpfStatus() {
  try {
    return await loadApiJsonWithRetry('/api/pf-surrogate/opf/status', 2);
  } catch (error) {
    return {
      status: 'disabled',
      opf_controls_enabled: false,
      operator_label: 'OPF status unavailable',
      caveat: error?.message || 'Local PF support API is not running.',
    };
  }
}

export async function loadFinalTwinScenarioOpfEvidence(regionKey, scenarioId) {
  if (!regionKey || !scenarioId) return null;
  return loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenarios/${encodeURIComponent(scenarioId)}/opf-evidence`,
    2,
  );
}

export async function loadFinalTwinStationSessionsForBundle(regionKey, stationId, options = {}) {
  if (!regionKey || !stationId) return null;
  const params = new URLSearchParams();
  if (options.scenarioId) params.set('scenario_id', options.scenarioId);
  if (options.assetId) params.set('asset_id', options.assetId);
  if (options.syntheticBusId) params.set('synthetic_bus_id', options.syntheticBusId);
  if (options.pccBusId) params.set('pcc_bus_id', options.pccBusId);
  if (options.bundleKey) params.set('bundle_key', options.bundleKey);
  return loadApiJsonWithRetry(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/stations/${encodeURIComponent(stationId)}/sessions?${params.toString()}`,
    2,
  );
}

const scenarioLoadCache = new Map();
const scenarioBundleCache = new Map();

export async function loadFinalTwinScenarioLoad(regionKey, scenarioId) {
  return loadFinalTwinScenarioLoadForBundle(regionKey, scenarioId, getFinalTwinBundleKey());
}

export async function loadFinalTwinScenarioLoadForBundle(regionKey, scenarioId, bundleKey) {
  if (!regionKey || !scenarioId) return null;
  const safeScenarioId = safeChunkName(scenarioId);
  const cacheKey = `${bundleKey || 'v3'}:${regionKey}/${safeScenarioId}`;
  if (scenarioLoadCache.has(cacheKey)) return scenarioLoadCache.get(cacheKey);
  const base = `${finalTwinBase(bundleKey)}/regions/${encodeURIComponent(regionKey)}/scenario-loads/${encodeURIComponent(safeScenarioId)}.json`;
  let payload = null;
  try {
    payload = await loadApiJson(`/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenario-loads/${encodeURIComponent(safeScenarioId)}`);
    payload = await loadScenarioDetailParts(regionKey, safeScenarioId, payload);
  } catch (apiError) {
    if ((bundleKey || 'v3') === 'v3') {
      throw apiError;
    }
    try {
      payload = await loadJsonWithGzipFallback(base);
    } catch {
      payload = await loadFinalTwinScenarioBundleItem(regionKey, safeScenarioId, bundleKey);
    }
  }
  scenarioLoadCache.set(cacheKey, payload);
  if (scenarioLoadCache.size > 20) {
    const firstKey = scenarioLoadCache.keys().next().value;
    scenarioLoadCache.delete(firstKey);
  }
  return payload;
}

async function loadScenarioDetailParts(regionKey, safeScenarioId, payload) {
  if (!payload?.detail_endpoints) return payload;
  const merged = { ...payload };
  const partNames = ['injections', 'pf-buses', 'pf-edges'];
  const partChunkKeys = {
    injections: 'injections',
    'pf-buses': 'pf_buses',
    'pf-edges': 'pf_edges',
  };
  const chunkParts = payload?.detail_chunking?.parts || {};
  const loaded = [];
  const errors = [];

  for (const part of partNames) {
    const chunkInfo = chunkParts[partChunkKeys[part]];
    if (chunkInfo?.chunk_count > 0) {
      // Production note: chunk-by-chunk loading created 100+ concurrent/serial
      // support API requests per selected scenario on the 8 GiB droplet
      // (12 injection chunks + 48 bus chunks + 48 edge chunks), which could
      // restart the single-process support service and surface as Caddy 502s.
      // Ask for the whole logical part instead. The support server builds and
      // caches the full scenario payload once, then slices it into each part.
      await loadWholeScenarioPartFallback(regionKey, safeScenarioId, part, merged, loaded, errors);
    } else {
      await loadWholeScenarioPartFallback(regionKey, safeScenarioId, part, merged, loaded, errors);
    }
  }

  sortScenarioDetailRows(merged);
  merged.detail_parts_loaded = loaded;
  merged.detail_part_errors = errors;
  return merged;
}

async function loadWholeScenarioPartFallback(regionKey, safeScenarioId, part, merged, loaded, errors) {
  try {
    const partPayload = await loadApiJson(`/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenario-loads/${encodeURIComponent(safeScenarioId)}/${part}`);
    mergeScenarioDetailPart(merged, partPayload);
    loaded.push(part);
  } catch (error) {
    errors.push(`${part}: ${error?.message || error}`);
  }
}

const DETAIL_ARRAY_KEYS = new Set([
  'asset_step_loads',
  'injection_component_totals',
  'bus_step_results',
  'line_step_results',
  'trafo_step_results',
  'line_topology_index',
]);

function mergeScenarioDetailPart(target, partPayload) {
  if (!partPayload) return;
  Object.entries(partPayload).forEach(([key, value]) => {
    if (key === 'raw_tables') {
      target.raw_tables = { ...(target.raw_tables || {}), ...(value || {}) };
    } else if (DETAIL_ARRAY_KEYS.has(key) && Array.isArray(value)) {
      target[key] = [...(target[key] || []), ...value];
    } else if (key === 'ev_session_replay' && value && Object.keys(value).length) {
      target.ev_session_replay = value;
    } else if (key === 'ev_session_replay') {
      return;
    } else if (!['scenario_id', 'part', 'chunk_index', 'step_start', 'step_end'].includes(key)) {
      target[key] = value;
    }
  });
}

function sortScenarioDetailRows(payload) {
  const byStepThenId = (a, b) => {
    const stepDelta = Number(a?.step ?? a?.time_index ?? 0) - Number(b?.step ?? b?.time_index ?? 0);
    if (stepDelta) return stepDelta;
    return String(a?.asset_id || a?.synthetic_bus_id || a?.synthetic_cable_id || '').localeCompare(
      String(b?.asset_id || b?.synthetic_bus_id || b?.synthetic_cable_id || ''),
    );
  };
  ['asset_step_loads', 'injection_component_totals', 'bus_step_results', 'line_step_results', 'trafo_step_results'].forEach((key) => {
    if (Array.isArray(payload[key])) payload[key].sort(byStepThenId);
  });
}

async function loadFinalTwinScenarioBundleItem(regionKey, safeScenarioId, bundleKey) {
  const bundleCacheKey = `${bundleKey || 'v3'}:${regionKey}`;
  if (!scenarioBundleCache.has(bundleCacheKey)) {
    const bundlePath = `${finalTwinBase(bundleKey)}/regions/${encodeURIComponent(regionKey)}/scenario-loads/all.json`;
    const bundle = await loadJsonWithGzipFallback(bundlePath);
    scenarioBundleCache.set(bundleCacheKey, bundle?.scenarios || {});
    if (scenarioBundleCache.size > 8) {
      const firstKey = scenarioBundleCache.keys().next().value;
      scenarioBundleCache.delete(firstKey);
    }
  }
  const scenarios = scenarioBundleCache.get(bundleCacheKey) || {};
  const payload = scenarios[safeScenarioId];
  if (!payload) {
    throw new Error(`Scenario ${safeScenarioId} not found in ${regionKey} scenario bundle`);
  }
  return payload;
}

function safeChunkName(value) {
  return safeFinalTwinChunkName(value);
}

async function loadJson(path) {
  const response = await fetch(path, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Failed to load ${path}: ${response.status} ${response.statusText}`);
  }
  const contentType = response.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(`Failed to load ${path}: expected JSON but received ${contentType || 'unknown content type'}`);
  }
  return response.json();
}

async function loadApiJson(path) {
  const headers = authHeaders();
  const baseUrl = getFinalTwinApiBaseUrl();
  if (!baseUrl) return loadJsonWithInit(path, { headers });
  try {
    return await loadJsonWithInit(`${baseUrl}${path}`, { headers });
  } catch (error) {
    throw new Error(
      `Local PF support API unavailable at ${baseUrl}. Start it with: python scripts/serve_pf_surrogate_dashboard.py --port 5178. ${error?.message || ''}`.trim(),
    );
  }
}

async function loadJsonWithInit(path, init = {}) {
  const response = await fetch(path, { cache: 'no-cache', ...init });
  if (!response.ok) {
    let detail = '';
    try {
      const contentType = response.headers.get('content-type') || '';
      if (contentType.includes('application/json')) {
        const payload = await response.clone().json();
        detail = payload?.error || payload?.message || '';
      } else {
        detail = (await response.clone().text()).slice(0, 160).replace(/\s+/g, ' ');
      }
    } catch {
      detail = '';
    }
    const authHint = response.status === 401
      ? ' Dashboard login/session is missing or expired; log out and log in again as OPERATOR_ADMIN.'
      : '';
    throw new Error(`Failed to load ${path}: ${response.status} ${response.statusText}${detail ? ` - ${detail}` : ''}${authHint}`);
  }
  const contentType = response.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(`Failed to load ${path}: expected JSON but received ${contentType || 'unknown content type'}`);
  }
  return response.json();
}

async function loadApiJsonWithRetry(path, attempts = 3) {
  let lastError = null;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      return await loadApiJson(path);
    } catch (error) {
      lastError = error;
      if (attempt < attempts) {
        await new Promise((resolve) => setTimeout(resolve, 180 * attempt));
      }
    }
  }
  throw lastError;
}

async function loadJsonWithGzipFallback(path) {
  const response = await fetch(path, { cache: 'no-cache' });
  const contentType = response.headers.get('content-type') || '';
  if (response.ok && contentType.includes('application/json')) return response.json();
  const gzipPath = `${path}.gz`;
  const gzipResponse = await fetch(gzipPath, { cache: 'no-cache' });
  if (!gzipResponse.ok) {
    throw new Error(`Failed to load ${path} or ${gzipPath}: ${gzipResponse.status} ${gzipResponse.statusText}`);
  }
  const gzipContentEncoding = gzipResponse.headers.get('content-encoding') || '';
  const gzipContentType = gzipResponse.headers.get('content-type') || '';
  if (gzipContentEncoding.includes('gzip') || gzipContentType.includes('application/json')) {
    return gzipResponse.json();
  }
  if (typeof DecompressionStream === 'undefined') {
    throw new Error(`Browser cannot decompress ${gzipPath}; use a modern Chromium/Edge browser or serve precompressed JSON with Content-Encoding gzip.`);
  }
  const stream = gzipResponse.body.pipeThrough(new DecompressionStream('gzip'));
  const text = await new Response(stream).text();
  return JSON.parse(text);
}

export async function createWhatIfSimulationJob(payload) {
  const headers = { 'Content-Type': 'application/json', ...authHeaders() };
  const baseUrl = getFinalTwinApiBaseUrl();
  let response = await fetch(`${baseUrl || ''}/api/pf-surrogate/simulation-jobs`, {
    method: 'POST',
    headers,
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Simulation job submit failed: ${response.status} ${text}`);
  }
  return response.json();
}

export async function loadWhatIfSimulationJob(jobId) {
  return loadApiJson(`/api/pf-surrogate/simulation-jobs/${encodeURIComponent(jobId)}`);
}
