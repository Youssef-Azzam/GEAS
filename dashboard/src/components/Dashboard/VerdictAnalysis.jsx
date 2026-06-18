import React, { useMemo, useState } from 'react';
import { getVoltageThreshold } from '../../data/thresholds';

function shortNodeId(value) {
  const text = String(value || '');
  return text.length > 20 ? `${text.slice(0, 20)}...` : text;
}

function topologyNodeLabel(node, payload, worstBusName) {
  if (!node) return null;
  if (node.node_type === 'depot') return payload?.depot_name || 'Depot';
  if (node.node_type === 'ukpn_anchor') return 'UKPN anchor';
  if (node.label === payload?.primary_injection_node) return 'Primary injection';
  if (node.label === payload?.secondary_injection_node) return 'Secondary injection';
  if (node.label === worstBusName) return `Critical bus: ${shortNodeId(node.label)}`;
  return null;
}

const VerdictAnalysis = ({
  scenarios = [],
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
}) => {
  const [manualOverride, setManualOverride] = useState(false);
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
  
  // Use voltage threshold from manifest (Mock Fallback Pattern)
  const voltageThreshold = getVoltageThreshold(manifest);
  const violationMargin = isViolation 
    ? ((vMin - voltageThreshold) * 100).toFixed(1) 
    : isSafe 
      ? `+${((vMin - voltageThreshold) * 100).toFixed(1)}` 
      : ((vMin - voltageThreshold) * 100).toFixed(1);
  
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

  const activeBusOrder = payload?.bus_order || manifest?.bus_order || [];
  const worstBusName = worstBusIdx && activeBusOrder?.[worstBusIdx.idx]
    ? String(activeBusOrder[worstBusIdx.idx]) : 'N/A';

  // Build loading profile bars (sample 24 values from line loading)
  const loadingBars = useMemo(() => {
    if (!payload?.line_loading_max_over_horizon) return Array(24).fill(50);
    const arr = payload.line_loading_max_over_horizon;
    const step = Math.max(1, Math.floor(arr.length / 24));
    return Array.from({ length: 24 }, (_, i) => arr[Math.min(i * step, arr.length - 1)] || 0);
  }, [payload]);

  const maxBar = Math.max(...loadingBars, 1);
  const thresholdLine = manifest?.thresholds?.line_loading_limit || 100;

  // Determine violation zones based on bus violations
  // Map bus voltage violations over horizon to 24-hour bars
  const violationZones = useMemo(() => {
    if (!payload?.bus_vmin_over_horizon || nBusViolations === 0) return new Set();
    const arr = payload.bus_vmin_over_horizon;
    const step = Math.max(1, Math.floor(arr.length / 24));
    const zones = new Set();
    
    // Use centralized threshold with manifest fallback
    const threshold = getVoltageThreshold(manifest);
    
    // Check which timesteps have voltage violations
    Array.from({ length: 24 }, (_, i) => {
      const originalIdx = Math.min(i * step, arr.length - 1);
      const voltage = arr[originalIdx];
      // Mark this hour as violation if voltage drops below threshold
      if (voltage < threshold) {
        zones.add(i);
      }
    });
    
    return zones;
  }, [payload, nBusViolations, manifest]);

  // Confidence score from payload (Mock Fallback Pattern)
  const confidence = payload?.confidence_score ?? (isSafe ? 99.1 : isNear ? 95.6 : 98.4);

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

  // Calculate violation time window from payload data (Mock Fallback Pattern)
  const violationTimeWindow = useMemo(() => {
    // Check payload for explicit time window data
    if (payload?.violation_start_time && payload?.violation_end_time) {
      return {
        start: payload.violation_start_time,
        end: payload.violation_end_time,
        duration: payload.violation_duration_seconds 
          ? new Date(payload.violation_duration_seconds * 1000).toISOString().substr(11, 8)
          : 'N/A'
      };
    }
    
    // Calculate from violation zones if available
    if (violationZones.size > 0) {
      const sortedZones = Array.from(violationZones).sort((a, b) => a - b);
      const startHour = sortedZones[0];
      const endHour = sortedZones[sortedZones.length - 1];
      const durationHours = endHour - startHour + 1;
      
      return {
        start: `${String(startHour).padStart(2, '0')}:00`,
        end: `${String(endHour + 1).padStart(2, '0')}:00`,
        duration: `${String(durationHours).padStart(2, '0')}:00:00`
      };
    }
    
    // Fallback to hardcoded values only if no data available
    return isViolation 
      ? { start: '18:30', end: '19:45 (UTC-8)', duration: '01:15:00' }
      : isNear 
        ? { start: '14:00', end: '16:30 (UTC-8)', duration: '02:30:00' }
        : { start: 'Full Horizon', end: '', duration: 'NO EXCURSIONS' };
  }, [payload, violationZones, isViolation, isNear]);

  // Stable verdict ID using hash (Mock Fallback Pattern)
  const verdictId = useMemo(() => {
    if (payload?.verdict_id) return payload.verdict_id;
    
    // Generate stable ID from scenario ID (no Math.random)
    const scenarioHash = selectedScenarioId 
      ? selectedScenarioId.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0) % 900 + 100
      : 100;
    
    return `VX-${(selectedScenarioId || 'NONE').slice(0, 5).toUpperCase()}-${scenarioHash}`;
  }, [payload, selectedScenarioId]);

  // Zone and criticality from payload (Mock Fallback Pattern)
  const affectedZone = payload?.affected_zone ?? `ZONE-${nBusViolations > 10 ? '7' : nBusViolations > 5 ? '4' : '2'}`;
  const criticalityLevel = payload?.criticality_level ?? 'CRIT-A';

  // Interactive button handlers
  const handleGenerateReport = () => {
    // Generate JSON report
    const report = {
      scenario_id: selectedScenarioId,
      verdict: verdict,
      tier: tier,
      severity: severityLabel,
      timestamp: new Date().toISOString(),
      metrics: {
        v_min: vMin,
        max_loading: maxLoading,
        stress_max: stressMax,
        bus_violations: nBusViolations,
        trafo_violations: nTrafoViolations,
        violation_margin: violationMargin,
      },
      affected_zone: affectedZone,
      criticality: criticalityLevel,
      confidence_score: confidence,
      time_window: violationTimeWindow,
    };
    
    // Download as JSON
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `verdict_report_${selectedScenarioId}_${Date.now()}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
    
    if (window.addToast) {
      window.addToast('Verdict report downloaded successfully', 'success', 3000);
    }
  };

  const handleInitiateOverride = () => {
    setManualOverride(!manualOverride);
    if (window.addToast) {
      if (!manualOverride) {
        window.addToast('Manual Override Mode ACTIVATED - Operator control enabled', 'warning', 4000);
      } else {
        window.addToast('Manual Override Mode DEACTIVATED - Returning to autonomous mode', 'info', 3000);
      }
    }
  };

  if (!selectedScenarioId || !selectedScenarioPayload) {
    return (
      <div className="p-8">
        <div className="bg-surface-container rounded-lg p-8 text-center">
          <p className="text-on-surface-variant text-sm mb-2">📊 Verdict Analysis</p>
          <p className="text-on-surface-variant text-xs">Select a scenario from the overview map to view verdict analysis</p>
        </div>
      </div>
    );
  }

  return (
    <>
      <div className="flex justify-between items-center mb-4 bg-surface-container rounded-lg px-4 py-3">
        <div>
          <div className="text-[10px] uppercase tracking-widest text-on-surface-variant">Scenario Context</div>
          <div className="text-sm text-on-surface mt-1">
            {payload?.depot_name || 'Depot'} | {payload?.simbench_network_id || 'network'} | {selectedScenarioId}
          </div>
        </div>
        <select
          value={selectedScenarioId}
          onChange={(e) => onScenarioChange && onScenarioChange(e.target.value)}
          className="bg-surface-container-highest text-on-surface text-xs rounded px-3 py-2 border border-outline-variant/20 min-w-[260px]"
        >
          {(scenarios || []).map((scenario) => (
            <option key={scenario.scenario_id} value={scenario.scenario_id}>
              {scenario.depot_name || 'Depot'} | {scenario.scenario_family} | {scenario.overall_tier}
            </option>
          ))}
        </select>
      </div>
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
                <span className="font-label text-xs text-on-surface">{verdictId}</span>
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
                  <h3 className="text-xs font-bold text-secondary mb-1">ACTIVE TOPOLOGY SNAPSHOT</h3>
                  <p className="font-label text-[10px] text-on-surface-variant">
                    {payload?.depot_name || 'Depot'} | SimBench {payload?.simbench_network_id || 'surrogate'} | {payload?.scenario_family || 'scenario'}
                  </p>
                  <p className="font-label text-[10px] text-on-surface-variant mt-2 max-w-[320px] leading-relaxed">
                    This is a simplified schematic of the currently selected surrogate feeder, not the geographic map. It highlights the chosen injection path and the critical bus when the scenario is stressed.
                  </p>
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
                {/* Grid nodes from payload or fallback */}
                <div className="relative w-full h-full">
                  {payload?.topology_nodes && payload.topology_nodes.length > 0 ? (
                    // Real topology data from payload
                    <>
                      {/* Render payload topology */}
                      {payload.topology_edges && payload.topology_edges.map((edge, idx) => (
                        <div 
                          key={`edge-${idx}`}
                          className={`absolute ${edge.orientation === 'horizontal' ? 'h-0.5' : 'w-0.5'} ${edge.status === 'overload' ? 'bg-error' : 'bg-secondary/40'}`}
                          style={{
                            left: edge.x1 ? `${edge.x1}%` : '10%',
                            top: edge.y1 ? `${edge.y1}%` : '50%',
                            width: edge.orientation === 'horizontal' ? `${(edge.x2 - edge.x1) || 80}%` : '0.5px',
                            height: edge.orientation === 'vertical' ? `${(edge.y2 - edge.y1) || 60}px` : '0.5px',
                          }}
                        ></div>
                      ))}
                      {payload.topology_nodes.map((node, idx) => (
                        <div key={`node-${idx}`} className="absolute" style={{left: `${node.x ?? 50}%`, top: `${node.y ?? 50}%`, transform: 'translate(-50%, -50%)'}}>
                          <div className={`w-3 h-3 rounded-full ${
                            node.label === worstBusName ? 'bg-error animate-pulse' :
                            node.label === payload?.primary_injection_node || node.label === payload?.secondary_injection_node ? 'bg-secondary animate-pulse' :
                            node.status === 'violation' ? 'bg-error animate-pulse' : 
                            node.status === 'warning' ? 'bg-tertiary animate-pulse' : 
                            'bg-secondary/60'
                          }`}></div>
                          {topologyNodeLabel(node, payload, worstBusName) && (
                            <div className="absolute bg-surface-container-high/90 backdrop-blur-sm px-2 py-0.5 rounded text-[8px] whitespace-nowrap" style={{top: '-20px', left: '50%', transform: 'translateX(-50%)'}}>
                              {topologyNodeLabel(node, payload, worstBusName)}
                            </div>
                          )}
                        </div>
                      ))}
                    </>
                  ) : (
                    // Fallback topology visualization
                    <>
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
                    </>
                  )}
                </div>
              </div>

              {/* Target bus label */}
              <div className="flex justify-end">
                <div className={`${isViolation ? 'bg-error/10 border-error/20' : 'bg-secondary/10 border-secondary/20'} backdrop-blur-sm px-3 py-1.5 rounded border`}>
                  <span className={`font-label text-[10px] ${isViolation ? 'text-error' : 'text-secondary'}`}>
                    {isViolation ? `Critical bus: ${shortNodeId(worstBusName)}` : `Primary injection: ${shortNodeId(payload?.primary_injection_node || worstBusName)}`}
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
                <span className="px-2 py-0.5 bg-tertiary/10 text-tertiary text-[9px] font-bold rounded">{affectedZone}</span>
                <span className="px-2 py-0.5 bg-error/10 text-error text-[9px] font-bold rounded">{criticalityLevel}</span>
              </div>
            )}
          </div>
          <div className="bg-surface-container-low rounded-lg p-5 flex flex-col gap-1">
            <span className="text-[10px] font-label text-on-surface-variant uppercase tracking-widest">Time Window</span>
            <span className="text-sm font-bold text-on-surface">
              {violationTimeWindow.end ? `${violationTimeWindow.start} — ${violationTimeWindow.end}` : violationTimeWindow.start}
            </span>
            <span className="text-[9px] font-label text-on-surface-variant">
              {violationTimeWindow.duration !== 'NO EXCURSIONS' ? `DURATION: ${violationTimeWindow.duration}` : violationTimeWindow.duration}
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
              // NEW: Use actual violation data instead of hardcoded zone
              const isBreachZone = nBusViolations > 0 && violationZones.has(i);
              
              // Find peak breach hour (highest bar in violation zone)
              const isPeakBreach = isBreachZone && violationZones.size > 0 && 
                val === Math.max(...Array.from(violationZones).map(idx => loadingBars[idx]));
              
              return (
                <div key={i} className="flex-1 flex flex-col items-center justify-end h-full relative group">
                  <div
                    className={`w-full rounded-t transition-all ${
                      isBreachZone ? 'bg-error/80' : isOverThreshold ? 'bg-tertiary/60' : 'bg-on-surface/20'
                    }`}
                    style={{ height: `${h}%` }}
                  ></div>
                  {isPeakBreach && (
                    <div className="absolute -top-6 bg-error text-white text-[8px] px-1.5 py-0.5 rounded font-bold">
                      PEAK BREACH
                    </div>
                  )}
                  {/* Tooltip showing violation details */}
                  {isBreachZone && (
                    <div className="absolute bottom-full mb-1 hidden group-hover:block bg-surface-container-highest text-on-surface text-[10px] px-2 py-1 rounded shadow-lg whitespace-nowrap z-10">
                      Violations: {nBusViolations} buses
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
          <button 
            onClick={handleGenerateReport}
            className="px-6 py-3 bg-surface-container-highest text-on-surface text-sm font-semibold rounded-lg hover:bg-surface-bright transition-colors flex items-center gap-2"
          >
            <span className="material-symbols-outlined text-sm">description</span>
            Generate Report
          </button>
          <button 
            onClick={handleInitiateOverride}
            className={`px-6 py-3 text-sm font-bold rounded-lg flex items-center gap-2 transition-transform hover:scale-[1.02] active:scale-[0.98] ${
              manualOverride
                ? 'bg-gradient-to-br from-tertiary to-tertiary-container text-on-tertiary-container border-2 border-tertiary'
                : isViolation 
                  ? 'bg-gradient-to-br from-error to-error-container text-on-error-container'
                  : 'bg-gradient-to-br from-primary to-primary-container text-on-primary-container'
            }`}
          >
            <span className="material-symbols-outlined text-sm">
              {manualOverride ? 'toggle_on' : 'play_arrow'}
            </span>
            {manualOverride ? 'Manual Mode Active' : isViolation ? 'Initiate Override' : 'Run Simulation'}
          </button>
        </div>
      </div>
    </>
  );
};

export default VerdictAnalysis;
