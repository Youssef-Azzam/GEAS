import React, { useMemo } from 'react';
import { getVoltageThreshold } from '../../data/thresholds';

function shortNodeId(value) {
  const text = String(value || '');
  return text.length > 20 ? `${text.slice(0, 20)}...` : text;
}

function topologyNodeLabel(node, payload) {
  if (!node) return null;
  if (node.node_type === 'depot') return payload?.depot_name || 'Depot';
  if (node.node_type === 'ukpn_anchor') return 'UKPN anchor';
  if (node.label === payload?.primary_injection_node) return 'Primary injection';
  if (node.label === payload?.secondary_injection_node) return 'Secondary injection';
  return null;
}

const AuditMonitoring = ({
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
  const voltageThreshold = getVoltageThreshold(manifest);

  // MOCK FALLBACK PATTERN: Telemetry metrics from payload or calculated
  const networkLatency = payload?.telemetry?.network_latency_ms 
    ?? (isSafe ? 45 : isNear ? 62 : 128);
  const latencyPercent = Math.min(networkLatency / 200, 1) * 100;
  
  const oodRate = payload?.telemetry?.ood_rate 
    ?? (isViolation ? (payload?.stress_max / 25 || 3.2).toFixed(1) : isNear ? '1.4' : '0.3');
  const oodPercent = parseFloat(oodRate) / 10 * 100;
  
  const escalation = payload?.telemetry?.escalation_rate 
    ?? (isViolation ? ((payload?.n_buses_violation || 1) * 0.3).toFixed(1) : isNear ? '0.4' : '0.0');
  const escalationPercent = parseFloat(escalation) / 5 * 100;

  const vMin = payload?.v_min || 1.0;
  const maxLoading = Math.max(payload?.max_line_loading || 0, payload?.max_trafo_loading || 0);

  // Build audit trail entries from scenario data (MOCK FALLBACK PATTERN)
  const auditEntries = useMemo(() => {
    // Use payload audit trail if available
    if (payload?.audit_trail && Array.isArray(payload.audit_trail)) {
      return payload.audit_trail;
    }
    
    // Generate from scenario data
    const entries = [];
    
    if (isViolation) {
      entries.push({
        id: '#REQ-2051-X', model: 'v2.4.1', action: 'Emergency Override Initiated',
        timestamp: '2023-10-24 14:22:45.12', status: 'Active', statusColor: 'text-error', statusBg: 'bg-error-container/10'
      });
      entries.push({
        id: '#REQ-2050-X', model: 'v2.4.1', action: 'Thermal Limit Breach Detected',
        timestamp: '2023-10-24 14:22:01.04', status: 'Escalated', statusColor: 'text-tertiary', statusBg: 'bg-tertiary-container/10'
      });
    }
    if (isNear) {
      entries.push({
        id: '#REQ-2050-X', model: 'v2.4.1', action: 'Voltage Margin Warning Issued',
        timestamp: '2023-10-24 14:18:33.22', status: 'Pending', statusColor: 'text-tertiary', statusBg: 'bg-tertiary-container/10'
      });
    }
    entries.push({
      id: '#REQ-2049-X', model: 'v2.4.1', action: 'Relay Re-closure Initialization',
      timestamp: '2023-10-24 14:22:01.04', status: 'Verified', statusColor: 'text-secondary', statusBg: 'bg-secondary-container/10'
    });
    entries.push({
      id: '#REQ-2048-X', model: 'v2.3.9', action: `Scenario ${selectedScenarioId || 'baseline'} Loaded`,
      timestamp: '2023-10-24 14:15:22.88', status: 'Verified', statusColor: 'text-secondary', statusBg: 'bg-secondary-container/10'
    });
    entries.push({
      id: '#REQ-2047-X', model: 'v2.3.9', action: 'Load Profile Ingestion Complete',
      timestamp: '2023-10-24 13:55:01.00', status: 'Verified', statusColor: 'text-secondary', statusBg: 'bg-secondary-container/10'
    });
    entries.push({
      id: '#REQ-2046-X', model: 'v2.3.9', action: 'Grid Topology Sync',
      timestamp: '2023-10-24 13:50:44.17', status: 'Verified', statusColor: 'text-secondary', statusBg: 'bg-secondary-container/10'
    });
    return entries;
  }, [payload, isViolation, isNear, selectedScenarioId]);

  if (!selectedScenarioId || !selectedScenarioPayload) {
    return (
      <div className="p-8">
        <div className="bg-surface-container rounded-lg p-8 text-center">
          <p className="text-on-surface-variant text-sm mb-2">📋 Audit Monitoring</p>
          <p className="text-on-surface-variant text-xs">Select a scenario from the overview map to view audit monitoring</p>
        </div>
      </div>
    );
  }

  // Interactive button handler: Export Audit Trail
  const handleExportAudit = () => {
    // Create CSV content
    const csvHeader = 'Request ID,Model,Action,Timestamp,Status\n';
    const csvRows = auditEntries.map(entry => 
      `"${entry.id}","${entry.model}","${entry.action}","${entry.timestamp}","${entry.status}"`
    ).join('\n');
    const csvContent = csvHeader + csvRows;
    
    // Create blob and download
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `audit_trail_${selectedScenarioId || 'export'}_${Date.now()}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
    
    if (window.addToast) {
      window.addToast('Audit trail exported successfully', 'success', 3000);
    }
  };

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
      <div className="flex items-end justify-between mb-8">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-on-surface uppercase mb-1">Audit &amp; Monitoring</h1>
          <p className="text-xs text-on-surface-variant/70 mono">REAL-TIME TELEMETRY STREAM // SESSION: 882-QX-9 // SCENARIO: {selectedScenarioId?.toUpperCase() || 'NONE'}</p>
        </div>
        <div className="flex space-x-2">
          <button 
            onClick={handleExportAudit}
            className="bg-gradient-to-br from-primary to-primary-container text-on-primary-container text-[10px] font-bold px-4 py-2 rounded-lg uppercase tracking-wider flex items-center hover:scale-[1.02] active:scale-[0.98] transition-transform"
          >
            <span className="material-symbols-outlined text-sm mr-2">download</span> Export Audit Trail
          </button>
        </div>
      </div>
      
      <div className="grid grid-cols-12 gap-6 relative">
        {/* Metrics row */}
        <div className="col-span-12 lg:col-span-8 grid grid-cols-3 gap-4">
          <div className="bg-surface-container p-5 rounded-lg">
            <div className="text-[10px] text-secondary uppercase font-bold tracking-widest mb-4">Network Latency</div>
            <div className="flex items-baseline space-x-2">
              <span className="text-3xl font-bold mono">{networkLatency}</span>
              <span className="text-sm text-on-surface-variant mono">ms</span>
            </div>
            <div className="mt-4 h-1 w-full bg-surface-container-low rounded-full overflow-hidden">
              <div className={`h-full ${networkLatency > 100 ? 'bg-error' : 'bg-secondary'} transition-all duration-500`} style={{width: `${latencyPercent}%`}}></div>
            </div>
          </div>
          <div className="bg-surface-container p-5 rounded-lg">
            <div className="text-[10px] text-tertiary-fixed-dim uppercase font-bold tracking-widest mb-4">OOD Rate</div>
            <div className="flex items-baseline space-x-2">
              <span className="text-3xl font-bold mono">{oodRate}</span>
              <span className="text-sm text-on-surface-variant mono">%</span>
            </div>
            <div className="mt-4 h-1 w-full bg-surface-container-low rounded-full overflow-hidden">
              <div className={`h-full ${parseFloat(oodRate) > 3 ? 'bg-error' : 'bg-tertiary-container'} transition-all duration-500`} style={{width: `${Math.min(oodPercent, 100)}%`}}></div>
            </div>
          </div>
          <div className="bg-surface-container p-5 rounded-lg">
            <div className="text-[10px] text-error uppercase font-bold tracking-widest mb-4">Escalation</div>
            <div className="flex items-baseline space-x-2">
              <span className="text-3xl font-bold mono">{escalation}</span>
              <span className="text-sm text-on-surface-variant mono">%</span>
            </div>
            <div className="mt-4 h-1 w-full bg-surface-container-low rounded-full overflow-hidden">
              <div className={`h-full ${parseFloat(escalation) > 1 ? 'bg-error' : parseFloat(escalation) > 0 ? 'bg-tertiary' : 'bg-secondary'} transition-all duration-500`} style={{width: `${Math.min(escalationPercent, 100)}%`}}></div>
            </div>
          </div>
        </div>

        {/* Active Topology Panel */}
        <div className="col-span-12 lg:col-span-4 bg-surface-container rounded-lg overflow-hidden flex flex-col">
          <div className="p-4 border-b border-outline-variant/10 flex justify-between items-center">
            <span className="text-[10px] font-bold uppercase tracking-widest text-on-surface-variant">Active Topology</span>
            <span className="text-[10px] mono px-2 py-0.5 bg-secondary-container/10 text-secondary rounded">
              NET: {payload?.simbench_network_id ?? 'N/A'}
            </span>
          </div>
          <div className="flex-1 relative min-h-[160px] bg-[#0d1117] flex items-center justify-center p-4">
            <div className="z-10 w-full h-full flex items-center justify-center">
              {/* Topology visualization from payload or fallback */}
              {payload?.topology_svg ? (
                // Real SVG topology from payload
                <div dangerouslySetInnerHTML={{ __html: payload.topology_svg }} className="w-full h-full" />
              ) : payload?.topology_nodes && payload.topology_nodes.length > 0 ? (
                // Node-based topology from payload
                <svg className="w-full h-full" viewBox="0 0 100 100">
                  {payload.topology_nodes.map((node, idx) => (
                    <g key={idx}>
                      <circle
                        cx={node.x ?? 50}
                        cy={node.y ?? 50}
                        r="3"
                        fill={
                          node.label === payload?.primary_injection_node || node.label === payload?.secondary_injection_node
                            ? '#60a5fa'
                            : node.status === 'violation'
                              ? '#ef4444'
                              : node.status === 'warning'
                                ? '#f59e0b'
                                : '#22c55e'
                        }
                        className={node.status === 'violation' ? 'animate-pulse' : ''}
                      />
                      {topologyNodeLabel(node, payload) && (
                        <text x={node.x ?? 50} y={(node.y ?? 50) + 8} fontSize="4" fill="#94a3b8" textAnchor="middle">
                          {topologyNodeLabel(node, payload)}
                        </text>
                      )}
                    </g>
                  ))}
                  {payload.topology_edges && payload.topology_edges.map((edge, idx) => (
                    <line
                      key={idx}
                      x1={edge.x1 ?? 0}
                      y1={edge.y1 ?? 0}
                      x2={edge.x2 ?? 100}
                      y2={edge.y2 ?? 100}
                      stroke={edge.status === 'overload' ? '#ef4444' : '#475569'}
                      strokeWidth="0.5"
                    />
                  ))}
                </svg>
              ) : (
                // Fallback diagram
                <div className="w-full h-full border border-secondary/20 rounded flex items-center justify-center backdrop-blur-sm bg-surface/40">
                  <span className={`material-symbols-outlined text-4xl ${isViolation ? 'text-error' : 'text-secondary'} opacity-50`}>
                    account_tree
                  </span>
                </div>
              )}
            </div>
            {/* Status indicator */}
            {isViolation && (
              <div className="absolute top-3 right-3 w-2 h-2 rounded-full bg-error animate-pulse"></div>
            )}
          </div>
          <div className="p-4 bg-surface-container-high grid grid-cols-2 gap-2">
            <div className="text-center p-2 bg-surface-container-lowest rounded">
              <div className="text-[8px] uppercase text-outline">Selected Node</div>
              <div className={`text-xs mono ${isViolation ? 'text-error' : 'text-secondary'}`}>{shortNodeId(payload?.primary_injection_node || payload?.active_node_id || 'N/A')}</div>
            </div>
            <div className="text-center p-2 bg-surface-container-lowest rounded">
              <div className="text-[8px] uppercase text-outline">Load Cap</div>
              <div className={`text-xs mono ${isViolation ? 'text-error' : 'text-secondary'}`}>{maxLoading.toFixed(1)}%</div>
            </div>
            <div className="text-center p-2 bg-surface-container-lowest rounded col-span-2">
              <div className="text-[8px] uppercase text-outline">V Min</div>
              <div className={`text-xs mono ${vMin < voltageThreshold ? 'text-error' : vMin < (voltageThreshold + 0.02) ? 'text-tertiary' : 'text-secondary'}`}>
                {vMin.toFixed(3)} pu
              </div>
              <div className="text-[9px] text-on-surface-variant mt-2">
                Simplified schematic of the selected surrogate feeder, not the geographic city map.
              </div>
            </div>
          </div>
        </div>

        {/* System Audit Trail */}
        <div className="col-span-12 bg-surface-container rounded-lg overflow-hidden">
          <div className="p-6 border-b border-outline-variant/10 flex justify-between items-center">
            <h2 className="text-sm font-bold uppercase tracking-widest text-on-surface">System Audit Trail</h2>
            <div className="flex items-center gap-2">
              <span className={`w-2 h-2 rounded-full ${isViolation ? 'bg-error animate-pulse' : 'bg-secondary'}`}></span>
              <span className="text-[10px] mono text-on-surface-variant">{tier.toUpperCase()}</span>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-surface-container-low text-[10px] uppercase tracking-widest text-outline">
                  <th className="px-6 py-4 font-semibold">Request ID</th>
                  <th className="px-6 py-4 font-semibold">Model / Cal</th>
                  <th className="px-6 py-4 font-semibold">Operator Action</th>
                  <th className="px-6 py-4 font-semibold">Timestamp</th>
                  <th className="px-6 py-4 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant/5">
                {auditEntries.map((entry, i) => (
                  <tr key={i} className="hover:bg-surface-container-high/50 transition-colors">
                    <td className="px-6 py-4 mono text-xs text-on-surface">{entry.id}</td>
                    <td className="px-6 py-4">
                      <div className="text-xs mono text-secondary">{entry.model}</div>
                    </td>
                    <td className="px-6 py-4">
                      <span className="text-xs text-on-surface">{entry.action}</span>
                    </td>
                    <td className="px-6 py-4 text-[10px] mono text-outline">{entry.timestamp}</td>
                    <td className="px-6 py-4">
                      <span className={`${entry.statusBg} ${entry.statusColor} text-[10px] px-2 py-1 rounded-sm uppercase font-bold tracking-tighter`}>{entry.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </>
  );
};

export default AuditMonitoring;
