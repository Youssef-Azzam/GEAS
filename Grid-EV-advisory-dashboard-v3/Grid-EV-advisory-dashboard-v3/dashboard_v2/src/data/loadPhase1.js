/**
 * Phase 1 Dashboard Data Loader
 * 
 * Provides functions to load data from the dashboard bundle.
 * All data fetching is done through these functions to ensure consistency.
 */

const DATA_BASE_PATH = '/data/phase1/dashboard_bundle';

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
 * @returns {Promise<Array>} Array of scenario summaries
 */
export async function loadScenarios() {
    const response = await fetch(`${DATA_BASE_PATH}/scenarios.json`);
    if (!response.ok) throw new Error('Failed to load scenarios');
    return response.json();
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
 * 
 * @param {string} scenarioId - The scenario ID to load
 * @returns {Promise<Object>} Full scenario payload
 */
export async function loadScenarioPayload(scenarioId) {
    const response = await fetch(`${DATA_BASE_PATH}/scenario_payloads/${scenarioId}.json`);
    if (!response.ok) throw new Error(`Failed to load scenario payload: ${scenarioId}`);
    return response.json();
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
 * 
 * @returns {Promise<Object>} {manifest, nodes, edges, scenarios, demoScenarios, kpis}
 */
export async function loadAllInitialData() {
    const [manifest, nodes, edges, scenarios, demoScenarios, kpis] = await Promise.all([
        loadManifest(),
        loadNodes(),
        loadEdges(),
        loadScenarios(),
        loadDemoScenarios(),
        loadKpisDataset(),
    ]);

    return { manifest, nodes, edges, scenarios, demoScenarios, kpis };
}
