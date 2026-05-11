import React, { useState, useMemo } from 'react';
import { getVoltageThreshold } from '../../data/thresholds';

const RepairSuggestions = ({
  scenarios = [],
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
}) => {
  const [repairState, setRepairState] = useState('pending'); // pending | accepted | rejected | simulated
  const payload = selectedScenarioPayload;
  const tier = payload?.overall_tier || 'safe';
  const isViolation = tier === 'violation';
  const isNear = tier === 'near';
  const isSafe = tier === 'safe';

  const vMin = payload?.v_min || 1.0;
  const maxLoading = Math.max(payload?.max_line_loading || 0, payload?.max_trafo_loading || 0);
  const nBusViolations = payload?.n_buses_violation || 0;
  const nTrafoViolations = payload?.n_trafos_violation || 0;
  const voltageThreshold = getVoltageThreshold(manifest);

  // MOCK FALLBACK PATTERN: Metrics improvement from payload or calculated
  const operationalMargin = payload?.repair_metrics?.operational_margin 
    ?? (isSafe ? '+12%' : isNear ? '+6%' : '+6%');
  
  const energyServed = payload?.repair_metrics?.energy_served 
    ?? (isSafe ? '99%' : isNear ? '96%' : '94%');
  
  const violationsCount = isViolation ? nBusViolations + nTrafoViolations : isNear ? 1 : 0;
  const violationsRemoved = repairState === 'simulated' 
    ? `${violationsCount}/${violationsCount}` 
    : `0/${violationsCount}`;

  // Original schedule violations (MOCK FALLBACK PATTERN)
  const originalIssues = useMemo(() => {
    // Use payload if available
    if (payload?.original_issues) return payload.original_issues;
    
    if (isSafe) return [
      { icon: 'check_circle', color: 'text-secondary', label: 'All Systems Nominal', desc: 'No violations detected in current schedule.' }
    ];
    const issues = [];
    if (nTrafoViolations > 0) {
      const breachTime = payload?.violation_start_time ?? '14:00';
      issues.push({ 
        icon: 'warning', 
        color: 'text-error', 
        label: 'Substation Overload', 
        desc: `Projected breach at ${breachTime} UTC during peak thermal load.` 
      });
    }
    if (nBusViolations > 0) {
      issues.push({ 
        icon: 'warning', 
        color: 'text-error', 
        label: 'Phase Imbalance', 
        desc: `${(100 - vMin * 100).toFixed(1)}% deviation detected on secondary feeder segment.` 
      });
    }
    if (issues.length === 0) {
      issues.push({ 
        icon: 'warning', 
        color: 'text-tertiary', 
        label: 'Voltage Margin Low', 
        desc: `Voltage at ${vMin.toFixed(3)} p.u., approaching lower threshold (${voltageThreshold} p.u.).` 
      });
    }
    return issues;
  }, [payload, isSafe, nBusViolations, nTrafoViolations, vMin, voltageThreshold]);

  // Repaired schedule actions (MOCK FALLBACK PATTERN)
  const repairActions = useMemo(() => {
    // Use payload if available
    if (payload?.repair_actions) return payload.repair_actions;
    
    if (isSafe) return [
      { icon: 'check_circle', color: 'text-secondary', label: 'Schedule Optimal', desc: 'No repair actions required.' }
    ];
    const actions = [];
    if (nTrafoViolations > 0) {
      const rerouted = payload?.repair_metrics?.rerouted_mw ?? (maxLoading / 25).toFixed(1);
      actions.push({ 
        icon: 'check_circle', 
        color: 'text-secondary', 
        label: 'Auto-Shunting Active', 
        desc: `Rerouted ${rerouted}MW through Substation bypass line.` 
      });
    }
    actions.push({ 
      icon: 'check_circle', 
      color: 'text-secondary', 
      label: 'Capacitor Bank Sync', 
      desc: 'Phase correction sequence initiated for Feeder B.' 
    });
    actions.push({ 
      icon: 'check_circle', 
      color: 'text-secondary', 
      label: 'Voltage Stabilization', 
      desc: 'Maintained within 1% of nominal across all nodes.' 
    });
    return actions;
  }, [payload, isSafe, nTrafoViolations, maxLoading]);

  // Advisory log entries
  const logEntries = useMemo(() => {
    const base = [];
    if (repairState === 'simulated') {
      base.push({ time: '14:02:15', text: 'Repair simulation completed successfully.', tag: 'SYSTEM', tagColor: 'text-on-surface-variant' });
    }
    if (repairState === 'accepted') {
      base.push({ time: '14:02:13', text: 'Operator accepted repair suggestion.', tag: 'OPERATOR', tagColor: 'text-secondary' });
    }
    base.push({ time: '14:02:11', text: 'Suggested repair logic generated via Heuristic-Engine-v4.', tag: 'SYSTEM', tagColor: 'text-on-surface-variant' });
    base.push({
      time: '14:02:08',
      text: `Grid ${isViolation ? 'violation' : isNear ? 'margin warning' : 'check'} detected on surrogate feeder ${payload?.simbench_network_id || 'N/A'} at ${payload?.primary_injection_node || 'selected injection node'}.`,
      tag: 'SENSOR',
      tagColor: 'text-tertiary',
    });
    return base;
  }, [payload, repairState, isViolation, isNear]);

  // Bar chart data for original vs repaired (MOCK FALLBACK PATTERN)
  const origBars = payload?.original_schedule_bars ?? [65, 80, 55, 90, 70, 45];
  const repairedBars = payload?.repaired_schedule_bars ?? [50, 55, 48, 60, 52, 42];

  // Interactive button handlers with Toast notifications
  const handleReject = () => {
    setRepairState('rejected');
    if (window.addToast) {
      window.addToast('Repair suggestion rejected by operator', 'warning', 3000);
    }
  };
  
  const handleAccept = () => {
    setRepairState('accepted');
    if (window.addToast) {
      window.addToast('Repair suggestion accepted. Awaiting deployment confirmation.', 'success', 3000);
    }
  };
  
  const handleSimulate = () => {
    setRepairState('simulated');
    if (window.addToast) {
      window.addToast('Simulation complete: All violations resolved in optimized schedule', 'success', 4000);
    }
  };

  if (!selectedScenarioId || !selectedScenarioPayload) {
    return (
      <div className="p-8">
        <div className="bg-surface-container rounded-lg p-8 text-center">
          <p className="text-on-surface-variant text-sm mb-2">🔧 Repair Suggestions</p>
          <p className="text-on-surface-variant text-xs">Select a scenario from the overview map to view repair suggestions</p>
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
      {/* Header */}
      <div className="flex justify-between items-end mb-6">
        <div>
          <h2 className="text-3xl font-extrabold text-on-surface tracking-tight">Repair Suggestions</h2>
          <p className="text-on-surface-variant mt-1">
            {isSafe
              ? 'No contingency detected. System operating within optimal parameters.'
              : `Autonomous optimization logic for ${payload?.simbench_network_id || 'the selected surrogate feeder'} around ${payload?.primary_injection_node || 'the active injection node'}.`
            }
          </p>
        </div>
        <div className="flex gap-3">
          <button
            onClick={handleReject}
            disabled={isSafe}
            className={`px-6 py-2 text-sm font-semibold rounded-lg transition-colors ${
              repairState === 'rejected' ? 'bg-error/20 text-error border border-error/30' :
              isSafe ? 'bg-surface-container-highest text-on-surface-variant/50 cursor-not-allowed' :
              'bg-surface-container-highest text-on-surface hover:bg-surface-bright'
            }`}
          >Reject Suggestion</button>
          <button
            onClick={handleAccept}
            disabled={isSafe}
            className={`px-6 py-2 text-sm font-semibold rounded-lg transition-colors ${
              repairState === 'accepted' ? 'bg-secondary/20 text-secondary border border-secondary/30' :
              isSafe ? 'border border-outline-variant/10 text-on-surface-variant/50 cursor-not-allowed' :
              'border border-outline-variant/30 text-on-surface hover:bg-surface-container-high'
            }`}
          >Accept Suggestion</button>
          <button
            onClick={handleSimulate}
            disabled={isSafe}
            className={`px-6 py-2 text-sm font-bold rounded-lg transition-transform hover:scale-[1.02] active:scale-[0.98] ${
              repairState === 'simulated' ? 'bg-secondary text-surface-container-lowest' :
              isSafe ? 'bg-surface-container-highest text-on-surface-variant/50 cursor-not-allowed' :
              'bg-gradient-to-br from-primary to-primary-container text-on-primary-container'
            }`}
          >Simulate Repaired Schedule</button>
        </div>
      </div>

      {/* Main content grid */}
      <div className="grid grid-cols-12 gap-6">
        {/* Left column: Metrics + Topology */}
        <div className="col-span-4 space-y-6">
          {/* Metrics Improvement */}
          <div className="bg-surface-container rounded-xl p-6 relative overflow-hidden">
            {/* Decorative chart icon */}
            <div className="absolute top-4 right-4 opacity-20">
              <span className="material-symbols-outlined text-4xl text-secondary">monitoring</span>
            </div>
            <h3 className="text-secondary text-xs font-bold uppercase tracking-widest mb-5">Metrics Improvement</h3>
            <div className="space-y-5">
              <div className="flex justify-between items-end">
                <span className="text-on-surface-variant text-sm">Operational Margin</span>
                <div className="text-right">
                  <span className="mono text-2xl font-bold text-secondary">{operationalMargin}</span>
                  <div className="h-1 w-24 bg-surface-container-lowest mt-1 rounded-full overflow-hidden">
                    <div className="h-full bg-secondary" style={{width: isSafe ? '100%' : '60%'}}></div>
                  </div>
                </div>
              </div>
              <div className="flex justify-between items-end">
                <span className="text-on-surface-variant text-sm">Energy Served</span>
                <div className="text-right">
                  <span className="mono text-2xl font-bold text-secondary">{energyServed}</span>
                  <div className="h-1 w-24 bg-surface-container-lowest mt-1 rounded-full overflow-hidden">
                    <div className="h-full bg-secondary" style={{width: energyServed}}></div>
                  </div>
                </div>
              </div>
              <div className="flex justify-between items-end">
                <span className="text-on-surface-variant text-sm">Violations Removed</span>
                <div className="text-right">
                  <span className="mono text-2xl font-bold text-secondary">{violationsRemoved}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Topology Impact */}
          <div className="bg-surface-container rounded-xl p-6">
            <h3 className="text-secondary text-xs font-bold uppercase tracking-widest mb-4">Topology Impact</h3>
            <div className="relative bg-surface-container-lowest rounded-lg h-[200px] overflow-hidden">
              {/* Dark grid background */}
              <div className="absolute inset-0 opacity-10"
                style={{backgroundImage: 'radial-gradient(circle, #94a3b8 1px, transparent 1px)', backgroundSize: '20px 20px'}}>
              </div>
              
              {/* Topology nodes from payload or fallback */}
              {payload?.topology_nodes && payload.topology_nodes.length > 0 ? (
                // Real topology data
                payload.topology_nodes.map((node, idx) => (
                  <div 
                    key={idx}
                    className={`absolute w-4 h-4 rounded-full ${node.status === 'violation' ? 'bg-error animate-pulse' : node.status === 'repaired' ? 'bg-secondary' : 'bg-tertiary'}`}
                    style={{
                      left: `${node.x ?? 50}%`, 
                      top: `${node.y ?? 50}%`,
                      transform: 'translate(-50%, -50%)'
                    }}
                  >
                    {node.status === 'violation' && (
                      <div className="absolute inset-0 rounded-full bg-error/30 animate-ping"></div>
                    )}
                  </div>
                ))
              ) : (
                // Fallback visualization
                <>
                  {/* Risk point (current) */}
                  {!isSafe && (
                    <div className="absolute w-4 h-4 rounded-full bg-error/80 animate-pulse" style={{left: '30%', top: '35%'}}>
                      <div className="absolute inset-0 rounded-full bg-error/30 animate-ping"></div>
                    </div>
                  )}
                  {/* Fix point (projected) */}
                  {repairState === 'simulated' && (
                    <div className="absolute w-4 h-4 rounded-full bg-secondary" style={{left: '60%', top: '60%'}}></div>
                  )}
                  {/* Green node for safe */}
                  {isSafe && (
                    <div className="absolute w-4 h-4 rounded-full bg-secondary" style={{left: '50%', top: '50%'}}></div>
                  )}
                </>
              )}
              
              {/* Legend */}
              <div className="absolute bottom-3 left-3 flex gap-2">
                {!isSafe && (
                  <span className="px-2 py-0.5 bg-error/20 text-error text-[9px] font-bold rounded">CURRENT RISK</span>
                )}
                {repairState === 'simulated' && (
                  <span className="px-2 py-0.5 bg-secondary/20 text-secondary text-[9px] font-bold rounded">PROJECTED FIX</span>
                )}
                {isSafe && (
                  <span className="px-2 py-0.5 bg-secondary/20 text-secondary text-[9px] font-bold rounded">NOMINAL</span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right column: Original vs Repaired */}
        <div className="col-span-8 grid grid-cols-2 gap-6">
          {/* Original Schedule */}
          <div className="bg-surface-container-low rounded-xl flex flex-col border border-outline-variant/5">
            <div className="p-5 border-b border-outline-variant/10 flex justify-between items-center">
              <h3 className="text-on-surface-variant text-xs font-bold uppercase tracking-widest">Original Schedule</h3>
              <span className="mono text-[10px] px-2 py-1 bg-surface-container-highest text-on-surface-variant rounded">ID: 994-ORG</span>
            </div>
            <div className="p-5 space-y-4">
              {/* Mini bar chart */}
              <div className="flex items-end gap-1 h-[60px]">
                {origBars.map((v, i) => (
                  <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
                    <div className={`w-full rounded-t ${v > 80 ? 'bg-error/60' : 'bg-on-surface/20'}`} style={{height: `${v}%`}}></div>
                  </div>
                ))}
              </div>
              <div className="flex justify-between items-center px-1">
                <span className="text-[10px] text-on-surface-variant">Load Balancing</span>
                <span className={`text-[10px] font-bold ${isViolation ? 'text-error' : isNear ? 'text-tertiary' : 'text-secondary'}`}>
                  {isViolation ? 'Unstable' : isNear ? 'Marginal' : 'Stable'}
                </span>
              </div>
              <div className="border-t border-outline-variant/10 pt-4 space-y-3">
                {originalIssues.map((issue, i) => (
                  <div key={i} className="flex items-start gap-3">
                    <span className={`material-symbols-outlined text-lg ${issue.color}`}>{issue.icon}</span>
                    <div>
                      <div className="text-sm font-bold text-on-surface">{issue.label}</div>
                      <p className="text-xs text-on-surface-variant">{issue.desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Repaired Schedule */}
          <div className="bg-surface-container-high rounded-xl flex flex-col shadow-xl border border-primary/20">
            <div className="p-5 border-b border-primary/10 flex justify-between items-center bg-primary/5">
              <h3 className="text-primary text-xs font-bold uppercase tracking-widest">Repaired Schedule</h3>
              <span className="mono text-[10px] px-2 py-1 bg-primary/20 text-primary rounded">OPTIMIZED</span>
            </div>
            <div className="p-5 space-y-4">
              {/* Mini bar chart */}
              <div className="flex items-end gap-1 h-[60px]">
                {repairedBars.map((v, i) => (
                  <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
                    <div className="w-full rounded-t bg-secondary/40" style={{height: `${v}%`}}></div>
                  </div>
                ))}
              </div>
              <div className="flex justify-between items-center px-1">
                <span className="text-[10px] text-on-surface-variant">Load Balancing</span>
                <span className="text-[10px] font-bold text-secondary">Optimized</span>
              </div>
              <div className="border-t border-outline-variant/10 pt-4 space-y-3">
                {repairActions.map((action, i) => (
                  <div key={i} className="flex items-start gap-3 bg-secondary/5 p-3 rounded-lg border border-secondary/10">
                    <span className={`material-symbols-outlined text-lg ${action.color}`}>{action.icon}</span>
                    <div>
                      <div className="text-sm font-bold text-on-surface">{action.label}</div>
                      <p className="text-xs text-on-surface-variant">{action.desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Automation Advisory Log */}
      <div className="bg-surface-container rounded-lg overflow-hidden mt-6">
        <div className="p-5 border-b border-outline-variant/10 flex justify-between items-center">
          <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Automation Advisory Log</h3>
          <button className="flex items-center gap-1 text-[10px] text-on-surface-variant hover:text-on-surface">
            <span className="material-symbols-outlined text-sm">refresh</span> Full History
          </button>
        </div>
        <div className="p-5 space-y-4">
          {logEntries.map((entry, i) => (
            <div key={i} className="flex items-start gap-4">
              <span className="text-[10px] mono text-on-surface-variant whitespace-nowrap">{entry.time}</span>
              <span className="text-xs text-on-surface flex-1">
                {entry.text.split(/(Heuristic-Engine-v4|MV\d+\.\d+|LV\d+\.\d+|EHV\d+|HV\d+)/g).map((part, j) =>
                  (part === 'Heuristic-Engine-v4' || /^(MV\d+\.\d+|LV\d+\.\d+|EHV\d+|HV\d+)$/.test(part))
                    ? <strong key={j} className="text-secondary">{part}</strong>
                    : part
                )}
              </span>
              <span className={`text-[10px] font-label ${entry.tagColor}`}>{entry.tag}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Bottom status bar */}
      <div className="mt-6 bg-surface-container rounded-xl p-4 flex items-center justify-center gap-3">
        <div className="flex items-center gap-1">
          <div className="w-6 h-6 rounded-full bg-primary/20 flex items-center justify-center">
            <span className="material-symbols-outlined text-xs text-primary">smart_toy</span>
          </div>
          <div className="w-6 h-6 rounded-full bg-secondary/20 flex items-center justify-center -ml-1">
            <span className="material-symbols-outlined text-xs text-secondary">bolt</span>
          </div>
        </div>
        <span className="text-sm text-on-surface">
          <strong>Autonomous mode standby.</strong>{' '}
          <span className="text-on-surface-variant">
            {isSafe ? 'No operator action required.' : 'Operator confirmation required for dispatch.'}
          </span>
        </span>
      </div>
    </>
  );
};

export default RepairSuggestions;
