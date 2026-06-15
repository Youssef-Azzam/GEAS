/**
 * Phase 1 Dashboard Data Loader
 *
 * Provides functions to load data from the dashboard bundle.
 * All data fetching is done through these functions to ensure consistency.
 * Optimized for handling large datasets with lazy loading.
 */

const BUNDLE_PATHS = {
    v2: '/data/phase1/dashboard_bundle0',
    v3: '/data/phase1/dashboard_bundle',
    smoke100: '/data/phase1/dashboard_bundle_v3_smoke100',
    simbench: '/data/phase1/SimBench_dashboard_bundle',
};

const BUNDLE_ALIASES = {
    v3: 'v3',
    presentation: 'v3',
    hybrid: 'v3',
    current: 'v3',
    default: 'v3',
    smoke100: 'smoke100',
    smoke_100: 'smoke100',
    v3smoke100: 'smoke100',
    physical100: 'smoke100',
    v2: 'v2',
    legacy: 'v2',
    old: 'v2',
    simbenchalone: 'v2',
    simbench_alone: 'v2',
    'simbench-only': 'v2',
};

function resolveBundleKey() {
    const pathname = window.location.pathname.toLowerCase();
    if (pathname === '/simbench' || pathname.startsWith('/simbench/')) {
        return 'simbench';
    }

    const params = new URLSearchParams(window.location.search);
    const queryBundle = params.get('bundle');
    const storedBundle = window.localStorage.getItem('phase1_bundle');
    const key = (queryBundle || storedBundle || 'v3').toLowerCase();
    return BUNDLE_ALIASES[key] || 'v3';
}

const ACTIVE_BUNDLE_KEY = resolveBundleKey();
const DATA_BASE_PATH = BUNDLE_PATHS[ACTIVE_BUNDLE_KEY];

export function getActiveBundleInfo() {
    return {
        key: ACTIVE_BUNDLE_KEY,
        path: DATA_BASE_PATH,
    };
}

// Cache scenarios to avoid re-fetching
let scenariosCache = null;

// LRU cache for scenario payloads (keep last 20 scenarios in memory)
const payloadCache = new Map();
const MAX_CACHED_PAYLOADS = 20;

function scenarioPayloadFilename(scenarioId) {
    const utf8 = new TextEncoder().encode(String(scenarioId));
    let binary = '';
    for (const byte of utf8) {
        binary += String.fromCharCode(byte);
    }
    return `${btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '')}.json`;
}

/**
 * Load the manifest with thresholds and metadata.
 * @returns {Promise<Object>} Manifest data including thresholds
 */
export async function loadManifest() {
    const response = await fetch(`${DATA_BASE_PATH}/manifest.json`);
    if (!response.ok) throw new Error('Failed to load manifest');
    return response.json();
}

/**
 * Load bus nodes with coordinates.
 * @returns {Promise<Array>} Array of node objects {bus, name, lat, lon, vn_kv}
 */
export async function loadNodes() {
    const response = await fetch(`${DATA_BASE_PATH}/nodes.json`);
    if (!response.ok) throw new Error('Failed to load nodes');
    return response.json();
}

/**
 * Load edges (lines and transformers).
 * @returns {Promise<Array>} Array of edge objects {edge_id, from_bus, to_bus, kind}
 */
export async function loadEdges() {
    const response = await fetch(`${DATA_BASE_PATH}/edges.json`);
    if (!response.ok) throw new Error('Failed to load edges');
    return response.json();
}

/**
 * Load scenario list with headline KPIs.
 * Uses caching to avoid re-fetching.
 * @returns {Promise<Array>} Array of scenario summaries
 */
export async function loadScenarios() {
    if (scenariosCache) {
        return scenariosCache;
    }
    const response = await fetch(`${DATA_BASE_PATH}/scenarios.json`);
    if (!response.ok) throw new Error('Failed to load scenarios');
    scenariosCache = await response.json();
    return scenariosCache;
}

/**
 * Get paginated scenarios for lazy loading large lists.
 * Useful for virtual scrolling of 100k+ scenarios.
 * @param {number} page - Page number (0-indexed)
 * @param {number} pageSize - Number of items per page (default 50)
 * @returns {Promise<Object>} {scenarios: Array, total: number, page: number}
 */
export async function loadScenariosPaginated(page = 0, pageSize = 50) {
    const allScenarios = await loadScenarios();
    const start = page * pageSize;
    const end = start + pageSize;
    return {
        scenarios: allScenarios.slice(start, end),
        total: allScenarios.length,
        page,
        pageSize,
    };
}

/**
 * Load demo scenario IDs (one safe, one near, one violation).
 * @returns {Promise<Object>} {safe: id, near: id, violation: id}
 */
export async function loadDemoScenarios() {
    const response = await fetch(`${DATA_BASE_PATH}/demo_scenarios.json`);
    if (!response.ok) throw new Error('Failed to load demo scenarios');
    return response.json();
}

/**
 * Load dataset-level KPIs summary.
 * @returns {Promise<Object>} KPIs including tier distribution
 */
export async function loadKpisDataset() {
    const response = await fetch(`${DATA_BASE_PATH}/kpis_dataset.json`);
    if (!response.ok) throw new Error('Failed to load KPIs');
    return response.json();
}

/**
 * Load full payload for a specific scenario.
 * This includes timeseries data and per-element worst-case arrays.
 * Uses LRU caching to keep last 20 scenarios in memory.
 *
 * @param {string} scenarioId - The scenario ID to load
 * @returns {Promise<Object>} Full scenario payload
 */
export async function loadScenarioPayload(scenarioId) {
    // Check cache first
    if (payloadCache.has(scenarioId)) {
        return payloadCache.get(scenarioId);
    }

    const safeScenarioFile = scenarioPayloadFilename(scenarioId);
    const encodedScenarioId = encodeURIComponent(scenarioId);
    let response = await fetch(`${DATA_BASE_PATH}/scenario_payloads/${safeScenarioFile}`);
    if (!response.ok) {
        response = await fetch(`${DATA_BASE_PATH}/scenario_payloads/${encodedScenarioId}.json`);
    }
    if (!response.ok && encodedScenarioId !== scenarioId) {
        response = await fetch(`${DATA_BASE_PATH}/scenario_payloads/${scenarioId}.json`);
    }
    if (!response.ok) throw new Error(`Failed to load scenario payload: ${scenarioId}`);
    const payload = await response.json();

    // Add to cache with LRU eviction
    payloadCache.set(scenarioId, payload);
    if (payloadCache.size > MAX_CACHED_PAYLOADS) {
        const firstKey = payloadCache.keys().next().value;
        payloadCache.delete(firstKey);
    }

    return payload;
}

/**
 * Helper function to determine voltage color tier based on value and thresholds.
 * 
 * @param {number} voltage - Voltage value in p.u.
 * @param {Object} thresholds - Thresholds from manifest
 * @returns {string} 'safe' | 'near' | 'violation'
 */
export function getVoltageTier(voltage, thresholds) {
    if (isNaN(voltage) || voltage === null) return 'unknown';

    const vMinLimit = thresholds.v_min_limit || 0.95;
    const vMaxLimit = thresholds.v_max_limit || 1.05;
    const vNearLow = thresholds.v_near_low || 0.97;
    const vNearHigh = thresholds.v_near_high || 1.03;

    // Check for violations
    if (voltage < vMinLimit || voltage > vMaxLimit) {
        return 'violation';
    }

    // Check for near-violation
    if (voltage < vNearLow || voltage > vNearHigh) {
        return 'near';
    }

    return 'safe';
}

/**
 * Helper function to determine loading color tier based on value and thresholds.
 * 
 * @param {number} loading - Loading percentage
 * @param {Object} thresholds - Thresholds from manifest
 * @returns {string} 'safe' | 'near' | 'violation'
 */
export function getLoadingTier(loading, thresholds) {
    if (isNaN(loading) || loading === null) return 'unknown';

    const limit = thresholds.line_loading_limit || 100.0;
    const nearLimit = thresholds.thermal_near_limit || 90.0;

    if (loading >= limit) {
        return 'violation';
    }

    if (loading >= nearLimit) {
        return 'near';
    }

    return 'safe';
}

/**
 * Get color for a tier.
 * 
 * @param {string} tier - 'safe' | 'near' | 'violation' | 'unknown'
 * @returns {string} CSS color value
 */
export function getTierColor(tier) {
    switch (tier) {
        case 'safe': return '#22c55e';      // Green
        case 'near': return '#eab308';      // Yellow
        case 'violation': return '#ef4444'; // Red
        case 'infeasible': return '#9333ea'; // Purple
        default: return '#6b7280';          // Gray
    }
}

/**
 * Load all initial data for the dashboard.
 * Optimized to load only critical data upfront, with lazy loading for scenarios.
 *
 * @returns {Promise<Object>} {manifest, nodes, edges, scenarios, demoScenarios, kpis}
 */
export async function loadAllInitialData() {
    const [manifest, scenarios, demoScenarios, kpis] = await Promise.all([
        loadManifest(),
        loadScenarios(),
        loadDemoScenarios(),
        loadKpisDataset(),
    ]);
    // The smoke100 topology JSON is large enough that concurrent local fetches
    // can trip Windows socket resets. Load heavy topology tables in sequence.
    const nodes = await loadNodes();
    const edges = await loadEdges();

    return { manifest, nodes, edges, scenarios, demoScenarios, kpis };
}
