/**
 * Centralized Threshold Constants
 * 
 * These are DEFAULT values used as fallbacks when manifest/payload data is unavailable.
 * Always prefer: manifest.thresholds.X ?? THRESHOLDS.X
 * 
 * Mock Fallback Pattern: payload?.field ?? manifest?.field ?? THRESHOLD_DEFAULT
 */

export const THRESHOLDS = {
  // Voltage thresholds (per-unit)
  VOLTAGE_MIN: 0.95,           // IEEE 1547 minimum voltage (0.95 p.u.)
  VOLTAGE_NEAR: 0.97,          // Warning threshold
  VOLTAGE_MAX: 1.05,           // Maximum voltage (1.05 p.u.)
  
  // Loading thresholds (percentage)
  LOADING_MAX: 100,            // 100% rated capacity
  LOADING_WARNING: 85,         // Warning at 85%
  
  // Transformer thresholds
  TRAFO_LOADING_MAX: 120,      // Emergency overload limit
  
  // Stress score thresholds
  STRESS_HIGH: 80,
  STRESS_MEDIUM: 50,
  STRESS_LOW: 30,
};

/**
 * Get voltage threshold from manifest with fallback
 * @param {Object} manifest - System manifest object
 * @returns {number} Voltage minimum threshold in p.u.
 */
export const getVoltageThreshold = (manifest) => {
  return manifest?.thresholds?.voltage_min 
    ?? manifest?.thresholds?.v_min_limit 
    ?? THRESHOLDS.VOLTAGE_MIN;
};

/**
 * Get loading threshold from manifest with fallback
 * @param {Object} manifest - System manifest object
 * @returns {number} Loading threshold in percentage
 */
export const getLoadingThreshold = (manifest) => {
  return manifest?.thresholds?.line_loading_limit 
    ?? manifest?.thresholds?.loading_max 
    ?? THRESHOLDS.LOADING_MAX;
};

/**
 * Determine voltage tier based on value
 * @param {number} voltage - Voltage in p.u.
 * @param {Object} manifest - System manifest object
 * @returns {'safe'|'near'|'violation'} Voltage tier
 */
export const getVoltageTierFromValue = (voltage, manifest) => {
  const minThreshold = getVoltageThreshold(manifest);
  const nearThreshold = manifest?.thresholds?.voltage_near ?? THRESHOLDS.VOLTAGE_NEAR;
  
  if (voltage < minThreshold) return 'violation';
  if (voltage < nearThreshold) return 'near';
  return 'safe';
};

export default THRESHOLDS;
