import React from 'react';
import MapView from '../Map/MapView';

const FeederOverview = ({
  nodes,
  edges,
  scenarios,
  demoScenarios,
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
  onClusterSelect,
  currentTimestep
}) => {
  // Aggregate Metrics based on the selected payload (Mock Fallback Pattern)
  const stressScore = selectedScenarioPayload?.stress_max || 0;
  
  // Calculate base load from payload data instead of Math.random()
  const loadScoreMw = selectedScenarioPayload?.base_load_mw 
    ?? ((selectedScenarioPayload?.max_line_loading ?? 50) / 10).toFixed(2);
  
  // Mock fallback for recent events (use payload data if available)
  const MOCK_EVENTS = [
    { 
      type: 'switching', 
      icon: 'flash_on', 
      color: 'secondary',
      asset_id: 'SW_412', 
      timestamp: '12:44:02 UTC',
      description: 'Switching operation completed on'
    },
    { 
      type: 'thermal', 
      icon: 'warning', 
      color: 'error',
      asset_id: null, 
      timestamp: '12:38:15 UTC',
      description: 'Thermal excursion detected'
    },
    { 
      type: 'forecast', 
      icon: 'update', 
      color: 'tertiary',
      asset_id: null, 
      timestamp: '11:50:00 UTC',
      description: 'New forecast model injected'
    }
  ];
  
  const recentEvents = selectedScenarioPayload?.recent_events ?? MOCK_EVENTS;
  
  return (
    <>
      <div className="flex justify-between items-end">
        <div>
          <h2 className="text-3xl font-extrabold tracking-tight text-on-surface">Feeder Overview</h2>
          <p className="text-on-surface-variant text-sm mt-1">Real-time distribution topology and asset metrics for Sector 47.</p>
        </div>
        <div className="flex gap-3">
          <button className="px-5 py-2 bg-gradient-to-br from-primary to-primary-container text-surface-container-lowest text-[11px] font-bold uppercase tracking-widest rounded shadow-sm hover:brightness-110 transition-all flex items-center gap-2">
            <span className="material-symbols-outlined text-sm">download</span> Export Dataset
          </button>
        </div>
      </div>

      <div className="grid grid-cols-12 gap-6 relative">
        {/* Central Topology Visualization */}
        <div className="col-span-8 bg-surface-container rounded-lg p-6 flex flex-col relative min-h-[500px]">
          <div className="flex justify-between items-start mb-4">
            <h3 className="text-sm font-bold uppercase tracking-widest text-secondary">Distribution Topology</h3>
            <div className="flex gap-2">
              <span className="flex items-center gap-1 text-[10px] mono text-on-surface-variant"><span className="w-2 h-2 bg-secondary rounded-full"></span> NOMINAL</span>
              <span className="flex items-center gap-1 text-[10px] mono text-on-surface-variant"><span className="w-2 h-2 bg-error rounded-full"></span> CRITICAL</span>
            </div>
          </div>
          
          <div className="flex-1 flex items-center justify-center bg-surface-container-lowest rounded overflow-hidden relative">
            <MapView
              nodes={nodes}
              edges={edges}
              scenarios={scenarios}
              demoScenarios={demoScenarios}
              selectedScenarioId={selectedScenarioId}
              selectedScenarioPayload={selectedScenarioPayload}
              manifest={manifest}
              onScenarioChange={onScenarioChange}
              onClusterSelect={onClusterSelect}
              currentTimestep={currentTimestep}
            />
            {/* Data Overlays */}
            <div className="absolute bottom-4 left-4 bg-surface-container-highest/80 backdrop-blur-md p-3 rounded-lg border-l-2 border-secondary z-[400] pointer-events-none">
              <p className="text-[10px] font-label text-on-surface-variant uppercase">Current Load</p>
              <p className="text-xl font-bold text-secondary font-label">{loadScoreMw} MW</p>
            </div>
          </div>
        </div>

        {/* Metrics Sidebar */}
        <div className="col-span-4 flex flex-col gap-6">
          <div className="bg-surface-container rounded-lg p-6 flex flex-col gap-4">
            <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Network Health Summary</h3>
            <div className="flex items-center gap-6">
              <div className="relative w-24 h-24 flex items-center justify-center">
                <svg className="w-full h-full transform -rotate-90">
                  <circle className="text-surface-container-highest" cx="48" cy="48" fill="transparent" r="36" stroke="currentColor" strokeWidth="8"></circle>
                  <circle className="text-primary" cx="48" cy="48" fill="transparent" r="36" stroke="currentColor" strokeDasharray="226.2" strokeDashoffset={226.2 - (226.2 * stressScore / 100)} strokeWidth="8"></circle>
                </svg>
                <div className="absolute flex flex-col items-center">
                  <span className="text-2xl font-bold mono">{stressScore.toFixed(0)}</span>
                  <span className="text-[8px] mono uppercase text-on-surface-variant">Stress</span>
                </div>
              </div>
              <div className="flex-1 space-y-3">
                <div>
                  <div className="flex justify-between text-[10px] font-label font-bold mb-1 tracking-widest">
                    <span className="text-on-surface-variant">VOLTAGE MARGIN</span>
                    <span className="text-secondary">{(selectedScenarioPayload?.v_min || 1).toFixed(2)}</span>
                  </div>
                  <div className="h-1 bg-surface-container-highest rounded-full overflow-hidden">
                    <div className="h-full bg-secondary w-full"></div>
                  </div>
                </div>
                <div>
                  <div className="flex justify-between text-[10px] font-label font-bold mb-1 tracking-widest">
                    <span className="text-on-surface-variant">THERMAL MARGIN</span>
                    <span className="text-tertiary">{selectedScenarioPayload?.max_line_loading?.toFixed(1) || 0}%</span>
                  </div>
                  <div className="h-1 bg-surface-container-highest rounded-full overflow-hidden">
                    <div className="h-full bg-tertiary" style={{ width: `${Math.min(selectedScenarioPayload?.max_line_loading || 0, 100)}%` }}></div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Recent Activity */}
          <div className="bg-surface-container rounded-lg p-6 flex-1">
            <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant mb-4">Recent Activity Feed</h3>
            <div className="space-y-4">
              {recentEvents.map((event, index) => (
                <div key={index} className="flex gap-3">
                  <span className={`material-symbols-outlined text-sm text-${event.color}`}>{event.icon}</span>
                  <div>
                    <p className="text-[11px] text-on-surface leading-tight">
                      {event.description}
                      {event.asset_id && <span className={`text-${event.color} mono`}> {event.asset_id}</span>}
                    </p>
                    <p className="text-[9px] mono text-on-surface-variant mt-1">{event.timestamp}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Proposal Queue Table */}
      <div className="bg-surface-container rounded-lg overflow-hidden">
        <div className="p-6 border-b border-[#424655]/15 flex justify-between items-center">
          <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Proposal Queue</h3>
          <div className="flex gap-4">
            <div className="px-3 py-1.5 flex items-center gap-2 border-b-2 border-primary w-48">
              <span className="material-symbols-outlined text-xs text-primary">search</span>
              <input className="bg-transparent border-none focus:ring-0 text-[10px] font-label text-on-surface w-full uppercase outline-none placeholder:text-primary/40" placeholder="FILTER QUEUE..." type="text" />
            </div>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-surface-container-lowest text-[10px] font-label uppercase tracking-widest text-on-surface-variant border-none">
                <th className="px-6 py-4 font-medium">Scenario ID</th>
                <th className="px-6 py-4 font-medium">Feeder ID</th>
                <th className="px-6 py-4 font-medium">Type</th>
                <th className="px-6 py-4 font-medium">Stress</th>
                <th className="px-6 py-4 font-medium">Verdict</th>
                <th className="px-6 py-4 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="text-xs">
              {scenarios.slice(0, 5).map(s => {
                const isViolation = s.overall_label === 2 || s.overall_tier === 'violation';
                const isNear = s.overall_label === 1 || s.overall_tier === 'near';
                return (
                  <tr key={s.scenario_id} className="bg-surface-container hover:bg-surface-container-high transition-colors cursor-pointer border-b-4 border-surface" onClick={() => onScenarioChange(s.scenario_id)}>
                    <td className="px-6 py-4 font-label font-bold text-secondary">{s.scenario_id}</td>
                    <td className="px-6 py-4 font-label">ALPHA-9</td>
                    <td className="px-6 py-4">Evaluation</td>
                    <td className="px-6 py-4">
                      {isViolation ? (
                         <span className="px-2 py-0.5 bg-error-container text-on-error-container rounded text-[10px] uppercase font-bold">High</span>
                      ) : (
                         <span className="px-2 py-0.5 bg-surface-container-highest rounded text-[10px] uppercase font-bold">Low</span>
                      )}
                    </td>
                    <td className="px-6 py-4">
                      {isViolation ? (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-error">
                          <span className="w-1.5 h-1.5 bg-error"></span> REJECT
                        </span>
                      ) : isNear ? (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-tertiary">
                          <span className="w-1.5 h-1.5 bg-tertiary"></span> CAUTIOUS
                        </span>
                      ) : (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-secondary">
                          <span className="w-1.5 h-1.5 bg-secondary"></span> OK
                        </span>
                      )}
                    </td>
                    <td className="px-6 py-4 text-right">
                      <button className="text-on-surface-variant hover:text-on-surface" onClick={(e) => { e.stopPropagation(); onScenarioChange(s.scenario_id); }}>
                        <span className="material-symbols-outlined text-sm">visibility</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
};

export default FeederOverview;
