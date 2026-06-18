import React, { useEffect, useMemo, useState } from 'react';
import MapView, { VoltageStatusBar } from '../Map/MapView';
import SlidingPanel from '../Panel/SlidingPanel';

function exportDataset({ scenarios, selectedScenarioId, selectedScenarioPayload, nodes, edges }) {
  const payload = selectedScenarioPayload;
  if (!payload && !scenarios.length) {
    alert('No data loaded yet to export.');
    return;
  }

  const exportObj = {
    exported_at: new Date().toISOString(),
    selected_scenario_id: selectedScenarioId,
    selected_scenario: payload
      ? {
          scenario_id: payload.scenario_id,
          overall_tier: payload.overall_tier,
          overall_label: payload.overall_label,
          v_min: payload.v_min,
          stress_max: payload.stress_max,
          max_line_loading: payload.max_line_loading,
          max_trafo_loading: payload.max_trafo_loading,
          n_buses_violation: payload.n_buses_violation,
          n_trafos_violation: payload.n_trafos_violation,
          buses_safe_pct: payload.buses_safe_pct,
          worst_timestep: payload.worst_timestep,
          worst_trafo_id: payload.worst_trafo_id,
        }
      : null,
    all_scenarios_summary: scenarios.map((s) => ({
      scenario_id: s.scenario_id,
      overall_tier: s.overall_tier,
      overall_label: s.overall_label,
    })),
    network_summary: {
      total_nodes: nodes.length,
      total_edges: edges.length,
    },
  };

  const json = JSON.stringify(exportObj, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `grid_export_${selectedScenarioId ? selectedScenarioId.slice(0, 8) : 'all'}_${Date.now()}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function MetricTile({ label, value, sublabel, accent = 'text-primary' }) {
  return (
    <div className="bg-surface-container-highest rounded-xl p-4 border border-outline-variant/10 min-h-[112px]">
      <div className="text-[9px] uppercase tracking-[0.22em] text-on-surface-variant">{label}</div>
      <div className={`text-2xl font-bold mt-3 ${accent}`}>{value}</div>
      <div className="text-[11px] text-on-surface-variant mt-2 leading-relaxed">{sublabel}</div>
    </div>
  );
}

function ToolbarButton({ active, onClick, children }) {
  return (
    <button
      onClick={onClick}
      className={`px-3 py-2 rounded-lg border text-[11px] font-bold uppercase tracking-[0.16em] transition-all ${
        active
          ? 'bg-primary/18 text-primary border-primary/40'
          : 'bg-surface-container-highest text-on-surface-variant border-outline-variant/15 hover:text-on-surface'
      }`}
    >
      {children}
    </button>
  );
}

const FeederOverview = ({
  nodes = [],
  edges = [],
  scenarios = [],
  demoScenarios,
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
  onClusterSelect,
  selectedCluster,
  onCloseCluster,
  currentTimestep,
}) => {
  const [filterText, setFilterText] = useState('');
  const [mapExpanded, setMapExpanded] = useState(false);
  const [mapFullscreen, setMapFullscreen] = useState(false);
  const [viewMode, setViewMode] = useState('selected');
  const [baseMap, setBaseMap] = useState('roads');
  const [showEdges, setShowEdges] = useState(true);

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    if (mapFullscreen) {
      document.body.style.overflow = 'hidden';
    }
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, [mapFullscreen]);

  const selectedScenario = useMemo(
    () => (scenarios || []).find((s) => s.scenario_id === selectedScenarioId) || null,
    [scenarios, selectedScenarioId]
  );
  const selectedDepotName = selectedScenarioPayload?.depot_name || selectedScenario?.depot_name || '';
  const selectedFamily = selectedScenario?.scenario_family || selectedScenarioPayload?.scenario_family || null;
  const depotOptions = useMemo(
    () => Array.from(new Set((scenarios || []).map((s) => s.depot_name).filter(Boolean))).sort(),
    [scenarios]
  );
  const depotCount = depotOptions.length;
  const currentBackgroundKw = selectedScenarioPayload?.timeseries?.background_kw?.[currentTimestep] ?? 0;
  const currentEvKw = selectedScenarioPayload?.timeseries?.ev_kw?.[currentTimestep] ?? 0;
  const currentTotalMw = (currentBackgroundKw + currentEvKw) / 1000;
  const telemetryActivity = selectedScenarioPayload?.telemetry_activity || null;
  const vehiclePresence = selectedScenarioPayload?.vehicle_presence || null;
  const vehicleStep = vehiclePresence?.timeline?.[currentTimestep] || null;
  const telemetryMoving = telemetryActivity?.moving_event_count?.[currentTimestep] ?? 0;
  const telemetryCharging = telemetryActivity?.charging_event_count?.[currentTimestep] ?? 0;
  const peakTotalMw = useMemo(() => {
    const bg = selectedScenarioPayload?.timeseries?.background_kw || [];
    const ev = selectedScenarioPayload?.timeseries?.ev_kw || [];
    const len = Math.max(bg.length, ev.length);
    if (len === 0) return 0;
    let maxKw = 0;
    for (let i = 0; i < len; i += 1) {
      maxKw = Math.max(maxKw, (bg[i] || 0) + (ev[i] || 0));
    }
    return maxKw / 1000;
  }, [selectedScenarioPayload]);

  const jumpToDepot = (depotName) => {
    if (!depotName) return;
    const exactMatch = (scenarios || []).find(
      (s) => s.depot_name === depotName && selectedFamily && s.scenario_family === selectedFamily
    );
    const nearMatch = (scenarios || []).find((s) => s.depot_name === depotName && s.overall_tier === 'near');
    const firstMatch = (scenarios || []).find((s) => s.depot_name === depotName);
    const nextScenario = exactMatch || nearMatch || firstMatch;
    if (nextScenario) onScenarioChange(nextScenario.scenario_id);
  };

  const filteredScenarios = (scenarios || []).filter(
    (s) =>
      !filterText ||
      s.scenario_id.toLowerCase().includes(filterText.toLowerCase()) ||
      (s.overall_tier || '').includes(filterText.toLowerCase()) ||
      (s.depot_name || '').toLowerCase().includes(filterText.toLowerCase())
  );

  const recentEvents = selectedScenarioPayload?.recent_events || [];
  const stepMinutes = manifest?.time_resolution_minutes || 30;
  const summaryPanelClass = mapExpanded
    ? 'grid lg:grid-cols-2 xl:grid-cols-4 gap-4'
    : 'flex flex-col gap-6';
  const mapCardClass = mapFullscreen
    ? 'fixed inset-4 z-[70] bg-surface-container rounded-2xl p-6 flex flex-col shadow-[0_24px_80px_rgba(0,0,0,0.45)] border border-outline-variant/20'
    : 'bg-surface-container rounded-2xl p-6 flex flex-col relative min-h-[68vh] xl:min-h-[74vh] shadow-[0_18px_40px_rgba(0,0,0,0.22)] border border-outline-variant/10';
  const mapCanvasClass = mapFullscreen
    ? 'bg-surface-container-lowest rounded-2xl overflow-hidden relative border border-outline-variant/10'
    : mapExpanded
      ? 'bg-surface-container-lowest rounded-2xl overflow-hidden relative border border-outline-variant/10'
      : 'bg-surface-container-lowest rounded-2xl overflow-hidden relative border border-outline-variant/10';
  const mapHeight = mapFullscreen ? 'calc(100vh - 220px)' : mapExpanded ? '70vh' : '540px';

  return (
    <>
      <div className="rounded-2xl border border-outline-variant/10 bg-gradient-to-br from-surface-container via-surface-container to-surface-container-low p-6 shadow-[0_20px_60px_rgba(0,0,0,0.25)]">
        <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-3">
              <h2 className="text-3xl font-extrabold tracking-tight text-on-surface">Feeder Overview</h2>
              <span className="rounded-full border border-secondary/30 bg-secondary/10 px-3 py-1 text-[10px] font-bold uppercase tracking-[0.2em] text-secondary">
                {depotCount}/9 depots live in city context
              </span>
              <span className="rounded-full border border-outline-variant/15 bg-surface-container-highest px-3 py-1 text-[10px] font-bold uppercase tracking-[0.2em] text-on-surface-variant">
                {viewMode === 'selected' ? 'Focused feeder view' : 'City context view'}
              </span>
            </div>
            <p className="text-on-surface-variant text-sm mt-2 max-w-4xl">
              Representative hybrid twin across depot truth, UKPN anchor context, and surrogate SimBench feeders. The map now keeps every depot visible in city mode and supports a presentation-safe vehicle-presence layer when the time slider moves.
            </p>
            <p className="text-on-surface-variant text-[11px] mt-3 max-w-4xl">
              {manifest?.representative_disclaimer || 'Representative hybrid twin only. The displayed feeder is a surrogate SimBench realization anchored to UKPN public context, not exact feeder truth.'}
            </p>
          </div>
          <button
            onClick={() => exportDataset({ scenarios, selectedScenarioId, selectedScenarioPayload, nodes, edges })}
            className="px-5 py-2 bg-gradient-to-br from-primary to-primary-container text-surface-container-lowest text-[11px] font-bold uppercase tracking-widest rounded-lg shadow-sm hover:brightness-110 transition-all flex items-center gap-2"
          >
            <span className="material-symbols-outlined text-sm">download</span> Export Dataset
          </button>
        </div>

        <div className="mt-6 rounded-2xl border border-outline-variant/10 bg-surface-container-low/70 p-4 backdrop-blur-sm">
          <div className="grid gap-3 xl:grid-cols-[1.2fr_1.1fr_1fr_auto]">
            <div className="grid gap-2 md:grid-cols-2">
              <div className="flex flex-col gap-1">
                <label className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Jump To Depot</label>
                <select
                  value={selectedDepotName}
                  onChange={(e) => jumpToDepot(e.target.value)}
                  className="bg-surface-container-highest text-on-surface text-xs rounded-lg px-3 py-2 border border-outline-variant/20 min-w-[180px]"
                >
                  {depotOptions.map((depotName) => (
                    <option key={depotName} value={depotName}>{depotName}</option>
                  ))}
                </select>
              </div>
              <div className="flex flex-col gap-1">
                <label className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Scenario</label>
                <select
                  value={selectedScenarioId || ''}
                  onChange={(e) => onScenarioChange(e.target.value)}
                  className="bg-surface-container-highest text-on-surface text-xs rounded-lg px-3 py-2 border border-outline-variant/20"
                >
                  {(scenarios || []).map((scenario) => (
                    <option key={scenario.scenario_id} value={scenario.scenario_id}>
                      {scenario.depot_name} | {scenario.scenario_family} | {scenario.overall_tier}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-end gap-2">
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">View</span>
                <div className="flex gap-2">
                  <ToolbarButton active={viewMode === 'selected'} onClick={() => setViewMode('selected')}>Selected</ToolbarButton>
                  <ToolbarButton active={viewMode === 'city'} onClick={() => setViewMode('city')}>City</ToolbarButton>
                </div>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Basemap</span>
                <div className="flex gap-2">
                  <ToolbarButton active={baseMap === 'roads'} onClick={() => setBaseMap('roads')}>Roads</ToolbarButton>
                  <ToolbarButton active={baseMap === 'dark'} onClick={() => setBaseMap('dark')}>Dark</ToolbarButton>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-end gap-2">
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Geometry</span>
                <ToolbarButton active={showEdges} onClick={() => setShowEdges((prev) => !prev)}>
                  {showEdges ? 'Lines on' : 'Lines off'}
                </ToolbarButton>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Layout</span>
                <ToolbarButton active={mapExpanded} onClick={() => setMapExpanded((prev) => !prev)}>
                  {mapExpanded ? 'Focused' : 'Balanced'}
                </ToolbarButton>
              </div>
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Screen</span>
                <ToolbarButton active={mapFullscreen} onClick={() => setMapFullscreen((prev) => !prev)}>
                  {mapFullscreen ? 'Exit full' : 'Full screen'}
                </ToolbarButton>
              </div>
            </div>

            <div className="rounded-xl bg-surface-container-highest px-4 py-3 border border-outline-variant/10 self-stretch flex flex-col justify-center">
              <div className="text-[10px] uppercase tracking-[0.18em] text-on-surface-variant">Current step</div>
              <div className="text-xl font-bold text-secondary mt-1">{currentTimestep + 1}</div>
              <div className="text-[11px] text-on-surface-variant mt-1">{selectedScenarioPayload?.scenario_family || 'Scenario'} | {selectedScenarioPayload?.overall_tier || 'Awaiting'}</div>
            </div>
          </div>
        </div>
      </div>

      {mapFullscreen && <div className="fixed inset-0 z-[60] bg-black/60 backdrop-blur-sm" onClick={() => setMapFullscreen(false)} />}

      <div className={`grid gap-6 ${mapExpanded ? 'grid-cols-1' : 'xl:grid-cols-12'}`}>
        <div className={mapExpanded ? 'col-span-1' : 'xl:col-span-8'}>
          <div className={mapCardClass}>
            <div className="flex flex-col gap-3 lg:flex-row lg:justify-between lg:items-start mb-4">
              <div>
                <h3 className="text-sm font-bold uppercase tracking-widest text-secondary">Distribution Topology</h3>
                <p className="text-[11px] text-on-surface-variant mt-1">
                  {selectedDepotName || 'No depot selected'} | {selectedScenario?.scenario_family || 'scenario'} | {selectedScenarioPayload?.simbench_network_id || 'no surrogate'}
                </p>
                <p className="text-[11px] text-on-surface-variant mt-2 max-w-2xl">
                  Selected mode shows the chosen surrogate feeder for the active scenario. City mode shows all depot hubs and their feeder anchors. Full screen is now a separate toggle so the normal page layout stays readable.
                </p>
              </div>
              <div className="flex items-start gap-3">
                {mapFullscreen && (
                  <button
                    onClick={() => setMapFullscreen(false)}
                    className="px-3 py-2 rounded-lg border border-outline-variant/15 bg-surface-container-highest text-[11px] font-bold uppercase tracking-[0.16em] text-on-surface-variant hover:text-on-surface"
                  >
                    Exit Full
                  </button>
                )}
                <div className="grid grid-cols-2 gap-3 min-w-[240px]">
                <div className="rounded-xl bg-surface-container-highest p-3 border border-outline-variant/10">
                  <div className="text-[9px] uppercase tracking-[0.18em] text-on-surface-variant">Injected load</div>
                  <div className="text-lg font-bold text-primary mt-2">{currentTotalMw.toFixed(3)} MW</div>
                  <div className="text-[10px] text-on-surface-variant">BG {(currentBackgroundKw / 1000).toFixed(3)} | EV {(currentEvKw / 1000).toFixed(3)}</div>
                </div>
                <div className="rounded-xl bg-surface-container-highest p-3 border border-outline-variant/10">
                  <div className="text-[9px] uppercase tracking-[0.18em] text-on-surface-variant">Vehicle layer</div>
                  <div className="text-lg font-bold text-secondary mt-2">
                    {vehiclePresence?.assigned_vehicle_count ?? 0}
                  </div>
                  <div className="text-[10px] text-on-surface-variant">assigned vehicles</div>
                </div>
                </div>
              </div>
            </div>

            <div className={mapCanvasClass} style={{ height: mapHeight }}>
              <div className="absolute inset-0">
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
                  viewMode={viewMode}
                  onViewModeChange={setViewMode}
                  baseMap={baseMap}
                  onBaseMapChange={setBaseMap}
                  showEdges={showEdges}
                  onToggleEdges={() => setShowEdges((prev) => !prev)}
                  onJumpToDepot={jumpToDepot}
                  sizeKey={`${selectedScenarioId || 'none'}:${viewMode}:${baseMap}:${showEdges}:${mapExpanded}:${mapFullscreen}`}
                  containerHeight={mapHeight}
                />
              </div>
            </div>

            <div className="mt-4 flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
              <VoltageStatusBar />
              <div className="text-[11px] text-on-surface-variant rounded-xl border border-outline-variant/10 bg-surface-container-highest px-4 py-3">
                City context contains <span className="text-secondary font-bold">{depotCount}</span> depots in the live bundle. If you zoom out, depot summary markers remain visible even when feeder buses are simplified.
              </div>
            </div>
          </div>
        </div>

        {!mapExpanded && (
          <div className="xl:col-span-4 flex flex-col gap-6">
            <div className={summaryPanelClass}>
              <MetricTile label="Stress" value={selectedScenarioPayload?.stress_max?.toFixed(1) || '0.0'} sublabel="Scenario max stress score" accent="text-primary" />
              <MetricTile label="Voltage margin" value={selectedScenarioPayload?.v_min?.toFixed(4) || '1.0000'} sublabel="Worst minimum voltage in the current scenario" accent="text-secondary" />
              <MetricTile label="Peak load" value={`${peakTotalMw.toFixed(3)} MW`} sublabel="Peak total load over the day" accent="text-[#f59e0b]" />
              <MetricTile label="Vehicle activity" value={`${Math.round(telemetryMoving)} / ${Math.round(telemetryCharging)}`} sublabel="moving / charging activity signals at this step" accent="text-[#60a5fa]" />
            </div>

            <div className="bg-surface-container rounded-2xl p-6 flex flex-col gap-4 border border-outline-variant/10">
              <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Load Injection</h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricTile label="Background" value={`${(currentBackgroundKw / 1000).toFixed(3)} MW`} sublabel="current step" accent="text-[#60a5fa]" />
                <MetricTile label="EV" value={`${(currentEvKw / 1000).toFixed(3)} MW`} sublabel="current step" accent="text-secondary" />
                <MetricTile label="Peak" value={`${peakTotalMw.toFixed(3)} MW`} sublabel="day peak" accent="text-primary" />
              </div>
              <div className="text-[11px] text-on-surface-variant">
                Loads shown here come from the live Phase 4 scenario payload: real WS2 background demand plus EV charging demand injected into the chosen SimBench surrogate network.
              </div>
            </div>

            <div className="bg-surface-container rounded-2xl p-6 flex flex-col gap-4 border border-outline-variant/10">
              <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Vehicle Presence</h3>
              <div className="grid grid-cols-2 gap-3">
                <MetricTile label="Charging" value={vehicleStep ? String(vehicleStep.charging_count) : '0'} sublabel="simulated around depot" accent="text-secondary" />
                <MetricTile label="At depot" value={vehicleStep ? String(vehicleStep.at_depot_idle_count) : '0'} sublabel="idle or queued" accent="text-primary" />
                <MetricTile label="Transit" value={vehicleStep ? String(vehicleStep.in_transit_count) : '0'} sublabel="pseudo corridor markers" accent="text-[#f59e0b]" />
                <MetricTile label="Unknown" value={vehicleStep ? String(vehicleStep.offsite_unknown_count) : '0'} sublabel="offsite, no exact route" accent="text-on-surface" />
              </div>
              <div className="text-[11px] text-on-surface-variant leading-relaxed">
                {vehiclePresence?.notes || 'Vehicle presence simulation is not available for this scenario.'}
              </div>
            </div>

            <div className="bg-surface-container rounded-2xl p-6 flex-1 border border-outline-variant/10">
              <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant mb-4">Recent Activity Feed</h3>
              <div className="space-y-4">
                {recentEvents.map((event, index) => (
                  <div key={`${event.type}-${index}`} className="flex gap-3">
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
        )}
      </div>

      {mapExpanded && (
        <div className="grid lg:grid-cols-2 xl:grid-cols-4 gap-4">
          <MetricTile label="Current load" value={`${currentTotalMw.toFixed(3)} MW`} sublabel="real injected load at the active time step" accent="text-primary" />
          <MetricTile label="Peak load" value={`${peakTotalMw.toFixed(3)} MW`} sublabel="highest total load over the scenario horizon" accent="text-secondary" />
          <MetricTile label="Stress" value={selectedScenarioPayload?.stress_max?.toFixed(1) || '0.0'} sublabel="solver-derived scenario max stress" accent="text-[#f59e0b]" />
          <MetricTile label="Vehicles" value={`${vehiclePresence?.assigned_vehicle_count ?? 0}`} sublabel="simulated presence based on real telemetry intensity" accent="text-[#60a5fa]" />
        </div>
      )}

      {selectedCluster && (
        <SlidingPanel
          isOpen={!!selectedCluster}
          cluster={selectedCluster}
          scenarioPayload={selectedScenarioPayload}
          currentTimestep={currentTimestep}
          stepMinutes={stepMinutes}
          onClose={onCloseCluster}
          placement="right-fixed"
        />
      )}

      <div className="bg-surface-container rounded-2xl overflow-hidden border border-outline-variant/10">
        <div className="p-6 border-b border-outline-variant/10 flex flex-col gap-3 lg:flex-row lg:justify-between lg:items-center">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-widest text-on-surface-variant">Proposal Queue</h3>
            <p className="text-[11px] text-on-surface-variant mt-1">Use this as a fast scenario switcher without hunting around the map.</p>
          </div>
          <div className="px-3 py-1.5 flex items-center gap-2 border rounded-lg border-primary/20 bg-surface-container-highest w-full max-w-[300px]">
            <span className="material-symbols-outlined text-xs text-primary">search</span>
            <input
              className="bg-transparent border-none focus:ring-0 text-[11px] font-label text-on-surface w-full uppercase outline-none placeholder:text-primary/40"
              placeholder="Filter scenarios or depots"
              type="text"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
            />
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-surface-container-lowest text-[10px] font-label uppercase tracking-widest text-on-surface-variant">
                <th className="px-6 py-4 font-medium">Depot</th>
                <th className="px-6 py-4 font-medium">Scenario</th>
                <th className="px-6 py-4 font-medium">Feeder</th>
                <th className="px-6 py-4 font-medium">Stress</th>
                <th className="px-6 py-4 font-medium">Verdict</th>
                <th className="px-6 py-4 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="text-xs">
              {filteredScenarios.slice(0, 8).map((scenario) => {
                const isViolation = scenario.overall_label === 2 || scenario.overall_tier === 'violation';
                const isNear = scenario.overall_label === 1 || scenario.overall_tier === 'near';
                const isSelected = scenario.scenario_id === selectedScenarioId;
                return (
                  <tr
                    key={scenario.scenario_id}
                    className={`hover:bg-surface-container-high transition-colors cursor-pointer border-b border-outline-variant/10 ${isSelected ? 'bg-primary/6' : 'bg-surface-container'}`}
                    onClick={() => onScenarioChange(scenario.scenario_id)}
                  >
                    <td className="px-6 py-4 font-semibold text-secondary">{scenario.depot_name}</td>
                    <td className="px-6 py-4 font-label">{scenario.scenario_family}</td>
                    <td className="px-6 py-4 font-label">{scenario.simbench_network_id || 'N/A'}</td>
                    <td className="px-6 py-4 font-mono">{scenario.stress_max?.toFixed(2) || '0.00'}</td>
                    <td className="px-6 py-4">
                      {isViolation ? (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-error"><span className="w-1.5 h-1.5 bg-error rounded-full"></span> Reject</span>
                      ) : isNear ? (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-tertiary"><span className="w-1.5 h-1.5 bg-tertiary rounded-full"></span> Cautious</span>
                      ) : (
                        <span className="flex items-center gap-2 text-[10px] mono uppercase font-bold text-secondary"><span className="w-1.5 h-1.5 bg-secondary rounded-full"></span> OK</span>
                      )}
                    </td>
                    <td className="px-6 py-4 text-right">
                      <button className="text-on-surface-variant hover:text-on-surface" onClick={(e) => { e.stopPropagation(); onScenarioChange(scenario.scenario_id); }}>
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
