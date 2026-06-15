const PHASE39_BASE = '/data/phase39_rehearsal_1000';
const cache = new Map();
const MAX_CACHE_ENTRIES = 90;

export async function loadPhase39Startup() {
  const [manifest, areaIndex] = await Promise.all([
    loadJson('manifest.json'),
    loadJson('area_index.json'),
  ]);
  return { manifest, areaIndex };
}

export async function loadPhase39Area(areaOrId) {
  const path = typeof areaOrId === 'object' && areaOrId?.area_summary_path
    ? areaOrId.area_summary_path
    : `areas/${safeChunkName(areaOrId)}/summary.json`;
  return loadCachedJson(path);
}

export async function loadPhase39CandidateTopology(candidateOrId) {
  const path = typeof candidateOrId === 'object' && (candidateOrId.topology_path || candidateOrId.candidate_topology_path)
    ? (candidateOrId.topology_path || candidateOrId.candidate_topology_path)
    : `candidates/${safeChunkName(candidateOrId)}/topology.json`;
  return loadCachedJson(path);
}

export async function loadPhase39PylovoComparison(candidateOrId) {
  const safeId = typeof candidateOrId === 'object' && candidateOrId?.safe_candidate_id
    ? candidateOrId.safe_candidate_id
    : safeChunkName(typeof candidateOrId === 'object' ? candidateOrId?.topology_candidate_id : candidateOrId);
  if (!safeId) return null;
  return loadOptionalCachedJson(`pylovo_comparison/${safeId}.json`);
}

export async function loadPhase39ScenarioSummary(scenarioOrId) {
  const path = typeof scenarioOrId === 'object' && scenarioOrId?.scenario_summary_path
    ? scenarioOrId.scenario_summary_path
    : `scenarios/${safeChunkName(scenarioOrId)}/summary.json`;
  return loadCachedJson(path);
}

export async function loadPhase39ScenarioTimestepIndex(scenarioOrId) {
  const path = typeof scenarioOrId === 'object' && scenarioOrId?.timestep_index_path
    ? scenarioOrId.timestep_index_path
    : `scenarios/${safeChunkName(scenarioOrId)}/timestep_index.json`;
  return loadCachedJson(path);
}

export async function loadPhase39TimestepChunk(chunkOrPath) {
  const path = typeof chunkOrPath === 'object' && chunkOrPath?.path
    ? chunkOrPath.path
    : chunkOrPath;
  return loadCachedJson(path);
}

export async function loadPhase39AssetDetail(assetOrId) {
  const path = typeof assetOrId === 'object' && assetOrId?.asset_detail_path
    ? assetOrId.asset_detail_path
    : `detail/assets/${safeChunkName(assetOrId)}.json`;
  return loadCachedJson(path);
}

export function safeChunkName(value) {
  return String(value || 'unknown')
    .replace(/[^A-Za-z0-9_.-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 160) || 'unknown';
}

function normalizePath(path) {
  if (!path) throw new Error('Missing Phase 3.9 dashboard lake path');
  const text = String(path);
  if (text.startsWith('/')) return text;
  return `${PHASE39_BASE}/${text.replace(/^\/+/, '')}`;
}

async function loadCachedJson(path) {
  const normalized = normalizePath(path);
  if (cache.has(normalized)) return cache.get(normalized);
  const payload = await loadJson(path);
  cache.set(normalized, payload);
  if (cache.size > MAX_CACHE_ENTRIES) {
    const first = cache.keys().next().value;
    cache.delete(first);
  }
  return payload;
}

async function loadOptionalCachedJson(path) {
  const normalized = normalizePath(path);
  if (cache.has(normalized)) return cache.get(normalized);
  const payload = await loadJson(path, { optional: true });
  cache.set(normalized, payload);
  if (cache.size > MAX_CACHE_ENTRIES) {
    const first = cache.keys().next().value;
    cache.delete(first);
  }
  return payload;
}

async function loadJson(path, options = {}) {
  const response = await fetch(normalizePath(path), { cache: 'no-cache' });
  if (!response.ok) {
    if (options.optional && response.status === 404) return null;
    throw new Error(`Failed to load ${path}: ${response.status} ${response.statusText}`);
  }
  return response.json();
}
