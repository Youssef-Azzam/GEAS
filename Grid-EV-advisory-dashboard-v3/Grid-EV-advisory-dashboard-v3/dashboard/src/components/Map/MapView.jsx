import React, { useMemo, useState } from 'react';
import { MapContainer, TileLayer, CircleMarker, Polyline, Popup, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';

// Fix for default Leaflet marker icons in React
import L from 'leaflet';
import icon from 'leaflet/dist/images/marker-icon.png';
import iconShadow from 'leaflet/dist/images/marker-shadow.png';

import { getVoltageTier, getLoadingTier, getTierColor } from '../../data/loadPhase1';

let DefaultIcon = L.icon({
  iconUrl: icon,
  shadowUrl: iconShadow,
  iconSize: [25, 41],
  iconAnchor: [12, 41]
});
L.Marker.prototype.options.icon = DefaultIcon;

// Constants for default center (will be computed from data if available)
const DEFAULT_CENTER = [53.407, 11.705];
const DEFAULT_ZOOM = 9;

/**
 * Scenario selector dropdown component.
 */
const ScenarioSelector = ({ scenarios, demoScenarios, selectedScenarioId, onScenarioChange }) => {
  return (
    <div className="scenario-selector" style={{
      position: 'absolute',
      top: '10px',
      right: '10px',
      zIndex: 1000,
      background: 'rgba(15, 23, 42, 0.9)',
      padding: '12px',
      borderRadius: '8px',
      boxShadow: '0 4px 6px rgba(0, 0, 0, 0.3)',
      minWidth: '220px',
    }}>
      <label style={{ color: '#94a3b8', fontSize: '12px', display: 'block', marginBottom: '6px' }}>
        Scenario
      </label>
      <select
        value={selectedScenarioId || ''}
        onChange={(e) => onScenarioChange(e.target.value)}
        style={{
          width: '100%',
          padding: '8px',
          background: '#1e293b',
          color: '#f1f5f9',
          border: '1px solid #334155',
          borderRadius: '4px',
          fontSize: '14px',
        }}
      >
        {scenarios.map((s) => (
          <option key={s.scenario_id} value={s.scenario_id}>
            {s.scenario_id} ({s.overall_tier})
          </option>
        ))}
      </select>

      {/* Demo quick-select buttons */}
      <div style={{ marginTop: '8px', display: 'flex', gap: '4px' }}>
        {demoScenarios.safe && (
          <button
            onClick={() => onScenarioChange(demoScenarios.safe)}
            style={{
              flex: 1,
              padding: '4px 8px',
              background: '#22c55e',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              fontSize: '11px',
              cursor: 'pointer',
            }}
          >
            Safe
          </button>
        )}
        {demoScenarios.near && (
          <button
            onClick={() => onScenarioChange(demoScenarios.near)}
            style={{
              flex: 1,
              padding: '4px 8px',
              background: '#eab308',
              color: 'black',
              border: 'none',
              borderRadius: '4px',
              fontSize: '11px',
              cursor: 'pointer',
            }}
          >
            Near
          </button>
        )}
        {demoScenarios.violation && (
          <button
            onClick={() => onScenarioChange(demoScenarios.violation)}
            style={{
              flex: 1,
              padding: '4px 8px',
              background: '#ef4444',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              fontSize: '11px',
              cursor: 'pointer',
            }}
          >
            Violation
          </button>
        )}
      </div>
    </div>
  );
};

/**
 * Legend component showing color scale.
 */
const MapLegend = () => (
  <div className="map-legend" style={{
    position: 'absolute',
    bottom: '20px',
    left: '10px',
    zIndex: 1000,
    background: 'rgba(15, 23, 42, 0.9)',
    padding: '10px',
    borderRadius: '6px',
    fontSize: '11px',
    color: '#e2e8f0',
  }}>
    <div style={{ fontWeight: 'bold', marginBottom: '6px' }}>Voltage Status</div>
    <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
      <span style={{ width: '12px', height: '12px', borderRadius: '50%', background: '#22c55e' }}></span>
      <span>Safe (v ≥ 0.97)</span>
    </div>
    <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
      <span style={{ width: '12px', height: '12px', borderRadius: '50%', background: '#eab308' }}></span>
      <span>Near (0.95 ≤ v &lt; 0.97)</span>
    </div>
    <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
      <span style={{ width: '12px', height: '12px', borderRadius: '50%', background: '#ef4444' }}></span>
      <span>Violation (v &lt; 0.95)</span>
    </div>
  </div>
);

/**
 * Main MapView component.
 */
const MapView = ({
  nodes = [],
  edges = [],
  scenarios = [],
  demoScenarios = {},
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
  onClusterSelect
}) => {
  const [showEdges, setShowEdges] = useState(true);

  // Get thresholds from manifest
  const thresholds = manifest?.thresholds || {
    v_min_limit: 0.95,
    v_max_limit: 1.05,
    v_near_low: 0.97,
    v_near_high: 1.03,
    line_loading_limit: 100.0,
    thermal_near_limit: 90.0,
  };

  // Build bus ID to index mapping for payload arrays
  const busOrderMap = useMemo(() => {
    if (!manifest?.bus_order) return {};
    const map = {};
    manifest.bus_order.forEach((busId, idx) => {
      map[busId] = idx;
    });
    return map;
  }, [manifest]);

  const lineOrderMap = useMemo(() => {
    if (!manifest?.line_order) return {};
    const map = {};
    manifest.line_order.forEach((lineId, idx) => {
      map[lineId] = idx;
    });
    return map;
  }, [manifest]);

  // Compute center from nodes
  const center = useMemo(() => {
    const validNodes = nodes.filter(n => n.lat && n.lon);
    if (validNodes.length === 0) return DEFAULT_CENTER;

    const avgLat = validNodes.reduce((sum, n) => sum + n.lat, 0) / validNodes.length;
    const avgLon = validNodes.reduce((sum, n) => sum + n.lon, 0) / validNodes.length;
    return [avgLat, avgLon];
  }, [nodes]);

  // Create a map from bus ID to node for edge rendering
  const busMap = useMemo(() => {
    const map = {};
    nodes.forEach(node => {
      map[node.bus] = node;
    });
    return map;
  }, [nodes]);

  // Get voltage for a bus from the payload
  const getBusVoltage = (busId) => {
    if (!selectedScenarioPayload?.bus_vmin_over_horizon) return null;
    const idx = busOrderMap[busId];
    if (idx === undefined) return null;
    return selectedScenarioPayload.bus_vmin_over_horizon[idx];
  };

  // Compute stress score for a bus based on voltage deviation
  const getBusStress = (busId) => {
    const voltage = getBusVoltage(busId);
    if (voltage === null) return null;

    const vMin = thresholds.v_min_limit || 0.95;
    const vNear = thresholds.v_near_low || 0.97;

    // Stress = 0 if safe, proportional to deviation otherwise
    if (voltage >= vNear) {
      return 0; // Safe
    } else if (voltage >= vMin) {
      // Near: 0-50% stress
      return ((vNear - voltage) / (vNear - vMin)) * 50;
    } else {
      // Violation: 50-100% stress
      const violationDepth = (vMin - voltage) / 0.05; // Normalized by 5% deviation
      return Math.min(50 + violationDepth * 50, 100);
    }
  };

  // Get loading for an edge from the payload
  const getEdgeLoading = (edgeId, kind) => {
    if (!selectedScenarioPayload) return null;

    // Parse the edge index from edge_id (e.g., "line_123" -> 123)
    const idMatch = edgeId.match(/_(\\d+)$/);
    if (!idMatch) return null;
    const elementIdx = parseInt(idMatch[1], 10);

    if (kind === 'line') {
      const idx = lineOrderMap[elementIdx];
      if (idx === undefined) return null;
      return selectedScenarioPayload.line_loading_max_over_horizon?.[idx];
    } else if (kind === 'trafo') {
      // Similar for trafos
      return selectedScenarioPayload.trafo_loading_max_over_horizon?.[elementIdx];
    }
    return null;
  };

  return (
    <div className="map-container" style={{ height: '100%', width: '100%', position: 'relative' }}>
      <MapContainer
        center={center}
        zoom={DEFAULT_ZOOM}
        style={{ height: '100%', width: '100%', background: '#0f172a' }}
        zoomControl={false}
      >
        {/* Dark Mode Tiles (CartoDB Dark Matter) */}
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
          url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
        />

        {/* Render edges (lines/trafos) */}
        {showEdges && edges.map(edge => {
          const fromNode = busMap[edge.from_bus];
          const toNode = busMap[edge.to_bus];

          if (!fromNode?.lat || !fromNode?.lon || !toNode?.lat || !toNode?.lon) {
            return null;
          }

          const loading = getEdgeLoading(edge.edge_id, edge.kind);
          const tier = loading !== null ? getLoadingTier(loading, thresholds) : 'unknown';
          const color = getTierColor(tier);

          return (
            <Polyline
              key={edge.edge_id}
              positions={[[fromNode.lat, fromNode.lon], [toNode.lat, toNode.lon]]}
              pathOptions={{
                color: color,
                weight: edge.kind === 'trafo' ? 3 : 1.5,
                opacity: tier === 'unknown' ? 0.3 : 0.7,
              }}
            >
              <Popup>
                <div style={{ color: '#000', minWidth: '150px' }}>
                  <strong>{edge.edge_id}</strong><br />
                  Type: {edge.kind}<br />
                  {loading !== null && (
                    <>Loading: {loading.toFixed(1)}%<br /></>
                  )}
                  Status: <span style={{ color }}>{tier}</span>
                </div>
              </Popup>
            </Polyline>
          );
        })}

        {/* Render nodes (buses) */}
        {nodes.map(node => {
          if (!node.lat || !node.lon) return null;

          const voltage = getBusVoltage(node.bus);
          const tier = voltage !== null ? getVoltageTier(voltage, thresholds) : 'unknown';
          const color = getTierColor(tier);

          return (
            <CircleMarker
              key={node.bus}
              center={[node.lat, node.lon]}
              pathOptions={{
                color: color,
                fillColor: color,
                fillOpacity: tier === 'unknown' ? 0.3 : 0.6,
                weight: 1,
              }}
              radius={4}
              eventHandlers={{
                click: () => {
                  const stress = getBusStress(node.bus);
                  onClusterSelect && onClusterSelect({
                    cluster_id: node.name,
                    bus_id: node.bus,
                    voltage: voltage,
                    stress_score: stress,
                    tier: tier,
                    verdict: tier === 'safe' ? 'OK' : tier === 'near' ? 'CAUTIOUS' : 'REJECT',
                  });
                },
              }}
            >
              <Popup>
                <div style={{ color: '#000', minWidth: '160px' }}>
                  <strong>Bus {node.bus}</strong><br />
                  Name: {node.name}<br />
                  Voltage Level: {node.vn_kv} kV<br />
                  {voltage !== null && (
                    <>Min Voltage: {voltage.toFixed(4)} p.u.<br /></>
                  )}
                  {(() => {
                    const stress = getBusStress(node.bus);
                    return stress !== null && (
                      <>Stress Score: <span style={{
                        color: stress > 50 ? '#ef4444' : stress > 0 ? '#eab308' : '#22c55e',
                        fontWeight: 'bold'
                      }}>{stress.toFixed(1)}%</span><br /></>
                    );
                  })()}
                  Status: <span style={{ color }}>{tier}</span>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>

      {/* Scenario selector */}
      {scenarios.length > 0 && (
        <ScenarioSelector
          scenarios={scenarios}
          demoScenarios={demoScenarios}
          selectedScenarioId={selectedScenarioId}
          onScenarioChange={onScenarioChange}
        />
      )}

      {/* Legend */}
      <MapLegend />

      {/* Toggle edges button */}
      <button
        onClick={() => setShowEdges(!showEdges)}
        style={{
          position: 'absolute',
          bottom: '20px',
          right: '10px',
          zIndex: 1000,
          padding: '8px 12px',
          background: showEdges ? '#334155' : '#1e293b',
          color: '#e2e8f0',
          border: '1px solid #475569',
          borderRadius: '4px',
          cursor: 'pointer',
          fontSize: '12px',
        }}
      >
        {showEdges ? 'Hide Lines' : 'Show Lines'}
      </button>

      {/* Selected scenario info */}
      {selectedScenarioPayload && (
        <div style={{
          position: 'absolute',
          top: '10px',
          left: '10px',
          zIndex: 1000,
          background: 'rgba(15, 23, 42, 0.9)',
          padding: '12px',
          borderRadius: '8px',
          color: '#e2e8f0',
          fontSize: '12px',
          maxWidth: '200px',
        }}>
          <div style={{ fontWeight: 'bold', marginBottom: '8px' }}>
            {selectedScenarioPayload.scenario_id?.slice(0, 8)}...
          </div>
          <div style={{
            display: 'inline-block',
            padding: '2px 8px',
            borderRadius: '4px',
            background: getTierColor(selectedScenarioPayload.overall_tier),
            color: 'white',
            marginBottom: '6px',
          }}>
            {selectedScenarioPayload.overall_tier}
          </div>

          {/* Health summary */}
          <div style={{
            marginTop: '8px',
            padding: '6px',
            background: 'rgba(34, 197, 94, 0.1)',
            borderRadius: '4px',
            border: '1px solid rgba(34, 197, 94, 0.3)',
          }}>
            <div style={{ color: '#22c55e', fontWeight: 'bold', fontSize: '11px' }}>
              Grid Health
            </div>
            <div>
              {selectedScenarioPayload.buses_safe_pct?.toFixed(0) || 100}% buses healthy
            </div>
            {selectedScenarioPayload.n_buses_violation > 0 && (
              <div style={{ color: '#ef4444' }}>
                {selectedScenarioPayload.n_buses_violation} bus violations
              </div>
            )}
            {selectedScenarioPayload.n_trafos_violation > 0 && (
              <div style={{ color: '#ef4444' }}>
                {selectedScenarioPayload.n_trafos_violation} trafo overloaded
              </div>
            )}
          </div>

          {/* Key metrics */}
          <div style={{ marginTop: '6px' }}>
            <div>V_min: {selectedScenarioPayload.v_min?.toFixed(4)} p.u.</div>
            <div>Max Loading: {Math.max(
              selectedScenarioPayload.max_line_loading || 0,
              selectedScenarioPayload.max_trafo_loading || 0
            ).toFixed(1)}%</div>
            <div>Stress: {selectedScenarioPayload.stress_max?.toFixed(1)}</div>
          </div>
        </div>
      )}
    </div>
  );
};

export default MapView;
