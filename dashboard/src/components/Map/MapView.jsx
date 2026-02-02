import React, { useMemo, useState, useCallback, useEffect } from 'react';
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

const DEFAULT_CENTER = [53.407, 11.705];
const DEFAULT_ZOOM = 9;

// Padding (in degrees) around viewport to load data
const VIEWPORT_PADDING = 0.03;

// Maximum elements to render at once to prevent performance death at zoom-out
const MAX_NODES_TO_RENDER = 500;
const MAX_EDGES_TO_RENDER = 1000;

/**
 * Helper: Check if lat/lon is within bounds with padding
 */
function isPointInBounds(lat, lon, bounds, padding = VIEWPORT_PADDING) {
  if (!bounds) return true;
  const padLat = (bounds.getNorth() - bounds.getSouth()) * padding;
  const padLon = (bounds.getEast() - bounds.getWest()) * padding;

  return (
    lat >= bounds.getSouth() - padLat &&
    lat <= bounds.getNorth() + padLat &&
    lon >= bounds.getWest() - padLon &&
    lon <= bounds.getEast() + padLon
  );
}

/**
 * Hook to track map viewport and trigger renders
 */
function useMapViewport() {
  const map = useMap();
  const [bounds, setBounds] = useState(null);

  useEffect(() => {
    if (!map) return;

    const handleMove = () => {
      setBounds(map.getBounds());
    };

    map.on('moveend', handleMove);
    setBounds(map.getBounds());

    return () => {
      map.off('moveend', handleMove);
    };
  }, [map]);

  return bounds;
}

/**
 * Component that updates viewport state
 */
function MapUpdater({ onViewportChange }) {
  const bounds = useMapViewport();

  useEffect(() => {
    onViewportChange(bounds);
  }, [bounds, onViewportChange]);

  return null;
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true };
  }

  componentDidCatch(error, errorInfo) {
    this.setState({ error, errorInfo });
    console.error("ErrorBoundary caught an error", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: '20px', background: '#333', color: 'white', overflow: 'auto', height: '100%' }}>
          <h2>Something went wrong in MapView.</h2>
          <details style={{ whiteSpace: 'pre-wrap' }}>
            {this.state.error && this.state.error.toString()}
            <br />
            {this.state.errorInfo && this.state.errorInfo.componentStack}
          </details>
        </div>
      );
    }
    return this.props.children;
  }
}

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
 * Main MapView component with viewport-based rendering.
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
  const [viewportBounds, setViewportBounds] = useState(null);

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

  const trafoOrderMap = useMemo(() => {
    if (!manifest?.trafo_order) return {};
    const map = {};
    manifest.trafo_order.forEach((trafoId, idx) => {
      map[trafoId] = idx;
    });
    return map;
  }, [manifest]);

  // Create a map from bus ID to node for edge rendering
  const busMap = useMemo(() => {
    const map = {};
    nodes.forEach(node => {
      // support both proper nodes (node.bus) and mock_nodes (node.node_id)
      const busKey = node.bus || node.node_id;
      if (busKey) map[busKey] = node;
    });
    return map;
  }, [nodes]);

  // Filter nodes visible in viewport, capped at MAX_NODES_TO_RENDER
  const visibleNodes = useMemo(() => {
    if (!viewportBounds || nodes.length === 0) return [];
    const filtered = nodes.filter(node => {
      const lon = node.lon || node.lng;
      return node.lat && lon && isPointInBounds(node.lat, lon, viewportBounds);
    });
    // Cap rendering to prevent zoom-out lag
    return filtered.slice(0, MAX_NODES_TO_RENDER);
  }, [nodes, viewportBounds]);

  // Filter edges visible in viewport, capped at MAX_EDGES_TO_RENDER
  const visibleEdges = useMemo(() => {
    if (!viewportBounds || edges.length === 0) return [];
    const filtered = edges.filter(edge => {
      const fromNode = busMap[edge.from_bus];
      const toNode = busMap[edge.to_bus];
      if (!fromNode || !toNode) return false;

      const fromLon = fromNode.lon || fromNode.lng;
      const toLon = toNode.lon || toNode.lng;
      if (!fromNode.lat || !fromLon || !toNode.lat || !toLon) return false;

      const fromInBounds = isPointInBounds(fromNode.lat, fromLon, viewportBounds);
      const toInBounds = isPointInBounds(toNode.lat, toLon, viewportBounds);
      return fromInBounds || toInBounds; // Show if either endpoint is visible
    });
    // Cap rendering to prevent zoom-out lag
    return filtered.slice(0, MAX_EDGES_TO_RENDER);
  }, [edges, viewportBounds, busMap]);

  // Compute center from nodes
  const center = useMemo(() => {
    const validNodes = nodes.filter(n => n.lat && (n.lon || n.lng));
    if (validNodes.length === 0) return DEFAULT_CENTER;

    const avgLat = validNodes.reduce((sum, n) => sum + n.lat, 0) / validNodes.length;
    const avgLon = validNodes.reduce((sum, n) => sum + (n.lon || n.lng), 0) / validNodes.length;
    return [avgLat, avgLon];
  }, [nodes]);

  // Get voltage for a bus from the payload
  const getBusVoltage = (busId) => {
    if (!selectedScenarioPayload?.bus_vmin_over_horizon) return null;
    const idx = busOrderMap[busId];
    if (idx === undefined) return null;
    const val = selectedScenarioPayload.bus_vmin_over_horizon[idx];
    return val === undefined ? null : val;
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
      // Violation: >50% stress
      const violationDepth = (vMin - voltage) / 0.05; // Normalized by 5% deviation
      return 50 + violationDepth * 50; 
    }
  };

  // Get loading for an edge from the payload
  const getEdgeLoading = (edgeId, kind) => {
    if (!selectedScenarioPayload) return null;

    if (kind === 'line') {
      const idx = lineOrderMap[edgeId];
      if (idx === undefined) return null;
      const val = selectedScenarioPayload.line_loading_max_over_horizon?.[idx];
      return val === undefined ? null : val;
    } else if (kind === 'trafo') {
      const idx = trafoOrderMap[edgeId];
      if (idx === undefined) return null;
      const val = selectedScenarioPayload.trafo_loading_max_over_horizon?.[idx];
      return val === undefined ? null : val;
    }
    return null;
  };

  const handleViewportChange = useCallback((bounds) => {
    setViewportBounds(bounds);
  }, []);

  return (
    <ErrorBoundary>
      <div className="map-container" style={{ height: '100%', width: '100%', position: 'relative', overflow: 'hidden' }}>
        <MapContainer
          center={center}
          zoom={DEFAULT_ZOOM}
          style={{ height: '100%', width: '100%', background: '#0f172a' }}
          zoomControl={false}
          scrollWheelZoom={true}
        >
        {/* Dark Mode Tiles (CartoDB Dark Matter) */}
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
          url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
        />

        {/* Viewport tracker */}
        <MapUpdater onViewportChange={handleViewportChange} />

        {/* Render edges (lines/trafos) */}
        {showEdges && visibleEdges.map(edge => {
          const fromNode = busMap[edge.from_bus];
          const toNode = busMap[edge.to_bus];

          const fromLon = fromNode?.lon || fromNode?.lng;
          const toLon = toNode?.lon || toNode?.lng;

          if (!fromNode?.lat || !fromLon || !toNode?.lat || !toLon) {
            return null;
          }

          const loading = getEdgeLoading(edge.edge_id, edge.kind);
          const tier = loading !== null ? getLoadingTier(loading, thresholds) : 'unknown';
          const color = getTierColor(tier);

          return (
            <Polyline
              key={edge.edge_id}
              positions={[[fromNode.lat, fromLon], [toNode.lat, toLon]]}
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
        {visibleNodes.map(node => {
          const lon = node.lon || node.lng;
          if (!node.lat || !lon) return null;
          
          const busKey = node.bus || node.node_id;
          const voltage = getBusVoltage(busKey);
          const tier = voltage !== null ? getVoltageTier(voltage, thresholds) : 'unknown';
          // Only render tracked nodes
          if (tier === 'unknown') return null;
          const color = getTierColor(tier);

          return (
            <CircleMarker
              key={busKey}
              center={[node.lat, lon]}
              pathOptions={{
                color: color,
                fillColor: color,
                fillOpacity: 0.6,
                weight: 1,
              }}
              radius={4}
              eventHandlers={{
                click: () => {
                  const stress = getBusStress(busKey);
                  onClusterSelect && onClusterSelect({
                    cluster_id: node.name || node.cluster_id,
                    bus_id: busKey,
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
                  <strong>Bus {busKey}</strong><br />
                  Name: {node.name || node.cluster_id}<br />
                  Voltage Level: {node.vn_kv || 0.4} kV<br />
                  {voltage !== null && (
                    <>Min Voltage: {voltage.toFixed(4)} p.u.<br /></>
                  )}
                  {(() => {
                    const stress = getBusStress(busKey);
                    return stress !== null && (
                      <>Stress Score: <span style={{
                        color: stress > 50 ? '#ef4444' : stress > 0 ? '#eab308' : '#22c55e',
                        fontWeight: 'bold'
                      }}>{stress.toFixed(1)}%</span><br /></>
                    );
                  })()}
                  Status: <span style={{ color: getTierColor(tier) }}>{tier}</span>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>

      {/* Scenario selector */}
      {scenarios.length > 0 && (
        <div style={{
          position: 'absolute',
          top: '10px',
          right: '10px',
          zIndex: 9999,
          pointerEvents: 'auto',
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
      )}

      {/* Legend */}
      <MapLegend />

      {/* Toggle edges button */}
      <button
        onClick={() => setShowEdges(!showEdges)}
        style={{
          position: 'absolute',
          bottom: '60px',
          right: '10px',
          zIndex: 800,
          pointerEvents: 'auto',
          padding: '6px 14px',
          background: showEdges ? 'rgba(51, 65, 85, 0.9)' : 'rgba(30, 41, 59, 0.9)',
          color: '#e2e8f0',
          border: '1px solid #475569',
          borderRadius: '6px',
          cursor: 'pointer',
          fontSize: '11px',
          backdropFilter: 'blur(4px)',
          transition: 'background 0.2s',
        }}
      >
        {showEdges ? '⊘ Hide Lines' : '⊕ Show Lines'}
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
    </ErrorBoundary>
  );
};

export default MapView;
