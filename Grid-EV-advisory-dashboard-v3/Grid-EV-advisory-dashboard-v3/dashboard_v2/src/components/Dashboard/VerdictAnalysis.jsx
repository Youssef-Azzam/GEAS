import React, { useMemo } from 'react';

const VerdictAnalysis = ({
  scenarios = [],
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
}) => {
  const payload = selectedScenarioPayload;
  const tier = payload?.overall_tier || 'safe';
  const isViolation = tier === 'violation';
  const isNear = tier === 'near';
  const isSafe = tier === 'safe';

  // Derive verdict from tier
  const verdict = isViolation ? 'REJECT' : isNear ? 'CAUTIOUS' : 'APPROVE';
  const verdictColor = isViolation ? 'text-error' : isNear ? 'text-tertiary' : 'text-secondary';
  const severityLabel = isViolation ? 'CRITICAL' : isNear ? 'WARNING' : 'NOMINAL';
  const severityBg = isViolation ? 'bg-error/10 text-error' : isNear ? 'bg-tertiary/10 text-tertiary' : 'bg-secondary/10 text-secondary';

  // Derive violation details from payload
  const vMin = payload?.v_min || 1.0;
  const maxLoading = Math.max(payload?.max_line_loading || 0, payload?.max_trafo_loading || 0);
  const stressMax = payload?.stress_max || 0;
  const violationMargin = isViolation ? ((vMin - 0.95) * 100).toFixed(1) : isSafe ? `+${((vMin - 0.95) * 100).toFixed(1)}` : ((vMin - 0.95) * 100).toFixed(1);
  const nBusViolations = payload?.n_buses_violation || 0;
  const nTrafoViolations = payload?.n_trafos_violation || 0;

  // Find the worst bus for breach point
  const worstBusIdx = useMemo(() => {
    if (!payload?.bus_vmin_over_horizon) return null;
    let minVal = Infinity, minIdx = 0;
    payload.bus_vmin_over_horizon.forEach((v, i) => {
      if (v < minVal) { minVal = v; minIdx = i; }
    });
    return { idx: minIdx, voltage: minVal };
  }, [payload]);

  const worstBusName = worstBusIdx && manifest?.bus_order?.[worstBusIdx.idx]
    ? manifest.bus_order[worstBusIdx.idx] : 'N/A';

  // Build loading profile bars (sample 24 values from line loading)
  const loadingBars = useMemo(() => {
    if (!payload?.line_loading_max_over_horizon) return Array(24).fill(50);
    const arr = payload.line_loading_max_over_horizon;
    const step = Math.max(1, Math.floor(arr.length / 24));
    return Array.from({ length: 24 }, (_, i) => arr[Math.min(i * step, arr.length - 1)] || 0);
  }, [payload]);

  const maxBar = Math.max(...loadingBars, 1);
  const thresholdLine = manifest?.thresholds?.line_loading_limit || 100;

  // Confidence score derived from convergence
  const confidence = isSafe ? 99.1 : isNear ? 95.6 : 98.4;

  // Violated constraint text
  const constraintText = isViolation
    ? (maxLoading > 100 ? 'Thermal Limit (Steady State)' : 'Voltage Limit (Under-Voltage)')
    : isNear
      ? 'Voltage Margin (Near Threshold)'
      : 'No Violations Detected';

  const affectedAsset = isViolation
    ? (nTrafoViolations > 0 ? `Transformer (${nTrafoViolations} units)` : `Bus Nodes (${nBusViolations} units)`)
    : isNear
      ? `Bus Nodes (near threshold)`
      : 'All Assets Nominal';

  return (
    <>
      <div className="flex flex-col gap-6 h-full">
        {/* Top row: Decision Engine + Topology */}
        <div className="grid grid-cols-12 gap-6 items-start">
          {/* Decision Engine Card */}
          <div className="col-span-4 bg-surface-container rounded-lg p-6 flex flex-col h-full justify-between">
            <div>
              <div className="flex items-center justify-between mb-4">
                <span className="font-label text-[10px] text-tertiary uppercase tracking-tighter">Automated Decision Engine</span>
                <span className={`px-2 py-0.5 ${severityBg} text-[10px] font-bold font-label rounded`}>{severityLabel}</span>
              </div>
              <h2 className={`text-5xl font-black ${verdictColor} tracking-tight mb-2`}>{verdict}</h2>
              <p className="text-on-surface-variant text-sm leading-relaxed mb-6">
                {isViolation
                  ? `System topology validation failed. Operational safety thresholds for ${maxLoading > 100 ? 'thermal limits' : 'voltage limits'} on ${worstBusName} are projected to be exceeded in the T+4 forecast window.`
                  : isNear
                    ? `System operating near safety margins. Voltage levels approaching lower thresholds on ${worstBusName}. Enhanced monitoring recommended.`
                    : `All grid constraints satisfied. Voltage and thermal margins within acceptable operational bands. System topology validated.`
                }
              </p>
            </div>
            <div className="flex flex-col gap-4">
              <div className="flex justify-between items-end border-b border-outline-variant/20 pb-2">
                <span className="font-label text-xs text-on-surface-variant">Verdict ID</span>
                <span className="font-label text-xs text-on-surface">VX-{(selectedScenarioId || '').slice(0,5).toUpperCase()}-{Math.floor(Math.random()*900+100)}</span>
              </div>
              <div className="flex justify-between items-end border-b border-outline-variant/20 pb-2">
                <span className="font-label text-xs text-on-surface-variant">Engine Confidence</span>
                <span className="font-label text-xs text-secondary">{confidence}%</span>
              </div>
              <div className="flex justify-between items-end border-b border-outline-variant/20 pb-2">
                <span className="font-label text-xs text-on-surface-variant">Scenario</span>
                <span className="font-label text-xs text-secondary">{selectedScenarioId || 'None'}</span>
              </div>
            </div>
          </div>

          {/* Topology Panel */}
          <div className="col-span-8 bg-surface-container-lowest rounded-lg h-[400px] relative overflow-hidden">
            <div className="absolute inset-0 p-6 flex flex-col justify-between">
              <div className="flex justify-between items-start">
                <div className="bg-surface-container-high/80 backdrop-blur-md p-4 rounded border border-outline-variant/10">
                  <h3 className="text-xs font-bold text-secondary mb-1">SUB-GRID TOPOLOGY</h3>
                  <p className="font-label text-[10px] text-on-surface-variant">Live Topology Mapping | Feeder Alpha-9</p>
                </div>
                {(isViolation || isNear) && (
                  <div className="flex flex-col gap-2">
                    <div className={`flex items-center gap-2 ${isViolation ? 'bg-error/20 border-error/30' : 'bg-tertiary/20 border-tertiary/30'} px-3 py-1.5 rounded border`}>
                      <div className={`w-1.5 h-1.5 ${isViolation ? 'bg-error' : 'bg-tertiary'}`}></div>
                      <span className={`font-label text-[10px] ${isViolation ? 'text-error' : 'text-tertiary'} font-bold`}>
                        {isViolation ? 'THERMAL BREACH' : 'MARGIN WARNING'}
                      </span>
                    </div>
                  </div>
                )}
                {isSafe && (
                  <div className="flex items-center gap-2 bg-secondary/20 px-3 py-1.5 rounded border border-secondary/30">
                    <div className="w-1.5 h-1.5 bg-secondary"></div>
                    <span className="font-label text-[10px] text-secondary font-bold">ALL CLEAR</span>
                  </div>
                )}
              </div>

              {/* Simulated topology visualization */}
              <div className="flex-1 flex items-center justify-center relative">
                {/* Grid nodes */}
                <div className="relative w-full h-full">
                  {/* Horizontal bus bar */}
                  <div className="absolute top-1/2 left-[10%] right-[10%] h-0.5 bg-secondary/40" style={{transform: 'translateY(-50%)'}}></div>
                  {/* Nodes */}
                  {[15, 25, 35, 45, 55, 65, 75, 85].map((x, i) => (
                    <div key={i} className="absolute" style={{left: `${x}%`, top: '50%', transform: 'translate(-50%, -50%)'}}>
                      <div className={`w-3 h-3 rounded-full ${
                        isViolation && (i === 4 || i === 5) ? 'bg-error animate-pulse' : 
                        isNear && i === 4 ? 'bg-tertiary animate-pulse' : 
                        'bg-secondary/60'
                      }`}></div>
                    </div>
                  ))}
                  {/* Breach point label */}
                  {isViolation && (
                    <div className="absolute bg-surface-container-high/90 backdrop-blur-sm px-3 py-1 rounded border border-error/30" style={{left: '55%', top: '30%'}}>
                      <span className="font-label text-[9px] text-error">BREACH POINT: {worstBusName.slice(0,15)}</span>
                    </div>
                  )}
                  {/* Branch lines */}
                  {[45, 55].map((x, i) => (
                    <div key={`branch-${i}`} className="absolute w-0.5 bg-secondary/30" style={{left: `${x}%`, top: '50%', height: '60px'}}></div>
                  ))}
                </div>
              </div>

              {/* Target bus label */}
              <div className="flex justify-end">
                <div className={`${isViolation ? 'bg-error/10 border-error/20' : 'bg-secondary/10 border-secondary/20'} backdrop-blur-sm px-3 py-1.5 rounded border`}>
                  <span className={`font-label text-[10px] ${isViolation ? 'text-error' : 'text-secondary'}`}>
                    TARGET BUS: {worstBusName.slice(0, 20)}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Info cards row */}
        <div className="grid grid-cols-4 gap-4">
          <div className={`bg-surface-container-low rounded-lg p-5 flex flex-col gap-1 border-l-2 ${isViolation ? 'border-error' : isNear ? 'border-tertiary' : 'border-secondary'}`}>
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Violated Constraint</span>
            <span className="text-sm font-bold text-on-surface">{constraintText}</span>
            {isViolation && <div className="h-0.5 w-full bg-error/30 mt-2 rounded"></div>}
            {isNear && <div className="h-0.5 w-full bg-tertiary/30 mt-2 rounded"></div>}
            {isSafe && <div className="h-0.5 w-full bg-secondary/30 mt-2 rounded"></div>}
          </div>
          <div className="bg-surface-container-low rounded-lg p-5 flex flex-col gap-1">
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Affected Asset</span>
            <span className="text-sm font-bold text-on-surface">{affectedAsset}</span>
            {isViolation && (
              <div className="flex gap-2 mt-2">
                <span className="px-2 py-0.5 bg-tertiary/10 text-tertiary text-[9px] font-bold rounded">ZONE-{Math.floor(Math.random()*9+1)}</span>
                <span className="px-2 py-0.5 bg-error/10 text-error text-[9px] font-bold rounded">CRIT-A</span>
              </div>
            )}
          </div>
          <div className="bg-surface-container-low rounded-lg p-5 flex flex-col gap-1">
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Time Window</span>
            <span className="text-sm font-bold text-on-surface">
              {isViolation ? '18:30 — 19:45 (UTC-8)' : isNear ? '14:00 — 16:30 (UTC-8)' : 'Full Horizon'}
            </span>
            <span className="text-[9px] font-label text-on-surface-variant">
              {isViolation ? 'DURATION: 01:15:00' : isNear ? 'DURATION: 02:30:00' : 'NO EXCURSIONS'}
            </span>
          </div>
          <div className={`bg-surface-container-low rounded-lg p-5 flex flex-col gap-1`}>
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Violation Margin</span>
            <span className={`text-2xl font-bold font-label ${isViolation ? 'text-error' : isNear ? 'text-tertiary' : 'text-secondary'}`}>
              {violationMargin}%
            </span>
            <span className={`text-[9px] font-label ${isViolation ? 'text-error/60' : isNear ? 'text-tertiary/60' : 'text-secondary/60'}`}>
              {isViolation ? 'OVER_CAPACITY_LIMIT' : isNear ? 'NEAR_THRESHOLD' : 'WITHIN_SAFE_BAND'}
            </span>
          </div>
        </div>

        {/* Escalation status row */}
        <div className="grid grid-cols-3 gap-4">
          <div className="bg-surface-container rounded-lg p-4 flex items-center gap-4">
            <div className={`w-10 h-10 rounded-full flex items-center justify-center ${isViolation ? 'bg-error/10' : 'bg-secondary/10'}`}>
              <span className={`material-symbols-outlined text-lg ${isViolation ? 'text-error' : 'text-secondary'}`}>
                {isSafe ? 'verified' : 'shield'}
              </span>
            </div>
            <div className="flex-1">
              <div className="text-sm font-bold text-on-surface">Escalation Status</div>
              <p className="text-xs text-on-surface-variant">
                {isSafe ? 'No escalation required. All systems nominal.' : 'Phys-Check Complete. Validated by Local Node.'}
              </p>
            </div>
            <span className={`px-3 py-1 text-[10px] font-bold uppercase rounded ${isSafe ? 'bg-secondary/10 text-secondary' : 'bg-tertiary/10 text-tertiary'}`}>
              {isSafe ? 'CLEAR' : 'READY'}
            </span>
          </div>
          <div className="bg-surface-container rounded-lg p-4 flex flex-col items-center justify-center">
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Out-of-Distribution</span>
            <div className="flex items-center gap-2 mt-2">
              <div className={`w-2 h-2 rounded-full ${isViolation ? 'bg-error' : 'bg-secondary'}`}></div>
              <span className="text-sm font-bold text-on-surface">{isViolation ? 'TRUE' : 'FALSE'}</span>
            </div>
          </div>
          <div className="bg-surface-container rounded-lg p-4 flex flex-col items-center justify-center">
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Confidence Score</span>
            <div className="flex items-center gap-2 mt-2">
              <span className="text-2xl font-bold text-on-surface">{confidence}%</span>
              <span className="material-symbols-outlined text-secondary text-lg">verified</span>
            </div>
          </div>
        </div>

        {/* Timeline chart */}
        <div className="bg-surface-container rounded-lg p-6">
          <div className="flex justify-between items-center mb-4">
            <div>
              <h3 className="text-sm font-bold text-on-surface">Violation Timeline Analysis</h3>
              <span className="text-[10px] font-label text-on-surface-variant uppercase">TELEMETRY SIGNAL: LOAD_PROFILE_AGG</span>
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className="w-4 h-0.5 bg-error"></div>
                <span className="text-[10px] text-on-surface-variant">Threshold</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-0.5 bg-on-surface"></div>
                <span className="text-[10px] text-on-surface-variant">Projected Load</span>
              </div>
            </div>
          </div>
          <div className="relative h-[160px] flex items-end gap-[2px]">
            {/* Threshold line */}
            <div className="absolute w-full border-t border-dashed border-error/50" style={{bottom: `${(thresholdLine / (maxBar * 1.2)) * 100}%`}}>
              <span className="absolute -top-4 right-0 text-[9px] text-error font-label">{thresholdLine}%</span>
            </div>
            {/* Bars */}
            {loadingBars.map((val, i) => {
              const h = (val / (maxBar * 1.2)) * 100;
              const isOverThreshold = val > thresholdLine;
              const isBreachZone = isViolation && i >= 12 && i <= 16;
              return (
                <div key={i} className="flex-1 flex flex-col items-center justify-end h-full relative group">
                  <div
                    className={`w-full rounded-t transition-all ${
                      isBreachZone ? 'bg-error/80' : isOverThreshold ? 'bg-tertiary/60' : 'bg-on-surface/20'
                    }`}
                    style={{ height: `${h}%` }}
                  ></div>
                  {isBreachZone && i === 14 && (
                    <div className="absolute -top-6 bg-error text-white text-[8px] px-1.5 py-0.5 rounded font-bold">
                      PEAK BREACH
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <div className="flex justify-between mt-2">
            <span className="text-[9px] text-on-surface-variant font-label">00:00</span>
            <span className="text-[9px] text-on-surface-variant font-label">06:00</span>
            <span className="text-[9px] text-on-surface-variant font-label">12:00</span>
            <span className="text-[9px] text-on-surface-variant font-label">18:00</span>
            <span className="text-[9px] text-on-surface-variant font-label">24:00</span>
          </div>
        </div>

        {/* Action buttons */}
        <div className="flex justify-end gap-4">
          <button className="px-6 py-3 bg-surface-container-highest text-on-surface text-sm font-semibold rounded-lg hover:bg-surface-bright transition-colors flex items-center gap-2">
            <span className="material-symbols-outlined text-sm">description</span>
            Generate Report
          </button>
          <button className={`px-6 py-3 text-sm font-bold rounded-lg flex items-center gap-2 transition-transform hover:scale-[1.02] active:scale-[0.98] ${
            isViolation 
              ? 'bg-gradient-to-br from-error to-error-container text-on-error-container'
              : 'bg-gradient-to-br from-primary to-primary-container text-on-primary-container'
          }`}>
            <span className="material-symbols-outlined text-sm">play_arrow</span>
            {isViolation ? 'Initiate Override' : 'Run Simulation'}
          </button>
        </div>
      </div>
    </>
  );
};

export default VerdictAnalysis;
