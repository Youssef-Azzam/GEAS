import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { CircleMarker, MapContainer, Marker, Polyline, Popup, TileLayer, Tooltip, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';

import L from 'leaflet';
import icon from 'leaflet/dist/images/marker-icon.png';
import iconShadow from 'leaflet/dist/images/marker-shadow.png';

import { getLoadingTier, getTierColor, getVoltageTier } from '../../data/loadPhase1';

const DEFAULT_CENTER = [51.5074, -0.1278];
const DEFAULT_ZOOM = 10;
const MAX_SELECTED_NODES_TO_RENDER = 1800;
const MAX_SELECTED_EDGES_TO_RENDER = 2800;
const MAX_CITY_NODES_TO_RENDER = 850;
const MAX_CITY_EDGES_TO_RENDER = 1400;
const GEOMETRY_ZOOM_THRESHOLD = 12;

const BASEMAPS = {
  roads: {
    url: 'https://{s}.basemaps.cartocdn.com/voyager/{z}/{x}/{y}{r}.png',
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
  },
  dark: {
    url: 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
  },
};

let DefaultIcon = L.icon({
  iconUrl: icon,
  shadowUrl: iconShadow,
  iconSize: [25, 41],
  iconAnchor: [12, 41],
});
L.Marker.prototype.options.icon = DefaultIcon;

function hasCoordinates(node) {
  const lon = node?.lon ?? node?.lng;
  return Number.isFinite(node?.lat) && Number.isFinite(lon);
}

function nodeVisual(node, tier, selectedScenarioPayload) {
  const type = node?.node_type || 'simbench_bus';
  if (type === 'depot') {
    return { color: '#60d4fb', fillColor: '#60d4fb', fillOpacity: 0.98, weight: 2.4, radius: 7.5 };
  }
  if (type === 'ukpn_anchor') {
    return { color: '#f59e0b', fillColor: '#f59e0b', fillOpacity: 0.92, weight: 2, radius: 6.5 };
  }
  if (node?.name === selectedScenarioPayload?.secondary_injection_node) {
    return { color: '#d946ef', fillColor: '#d946ef', fillOpacity: 0.95, weight: 2.2, radius: 6.4 };
  }
  if (node?.name === selectedScenarioPayload?.primary_injection_node) {
    return { color: '#f97316', fillColor: '#f97316', fillOpacity: 0.95, weight: 2.2, radius: 6.4 };
  }
  if ((node?.vn_kv || 0) > 1.0) {
    return { color: '#93c5fd', fillColor: '#1d4ed8', fillOpacity: 0.88, weight: 1.5, radius: 4.9 };
  }
  if (type === 'simbench_bus' && tier === 'unknown') {
    return { color: '#36d399', fillColor: '#36d399', fillOpacity: 0.5, weight: 0.9, radius: 3.4 };
  }
  const color = getTierColor(tier);
  return { color, fillColor: color, fillOpacity: 0.76, weight: 1.1, radius: 4.1 };
}

function isPointInBounds(lat, lon, bounds, padding = 0.03) {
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

function MapStateReporter({ onStateChange }) {
  const map = useMap();
  useEffect(() => {
    if (!map) return undefined;
    const notify = () => onStateChange({ bounds: map.getBounds(), zoom: map.getZoom() });
    notify();
    map.on('moveend zoomend', notify);
    return () => map.off('moveend zoomend', notify);
  }, [map, onStateChange]);
  return null;
}

function MapSizeInvalidator({ sizeKey }) {
  const map = useMap();
  useEffect(() => {
    if (!map) return undefined;
    const invalidate = () => map.invalidateSize({ pan: false, animate: false });
    invalidate();
    const timer = window.setTimeout(invalidate, 180);
    const container = map.getContainer();
    const resizeObserver = typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
          window.requestAnimationFrame(invalidate);
        })
      : null;
    if (resizeObserver && container?.parentElement) {
      resizeObserver.observe(container.parentElement);
    }
    return () => {
      window.clearTimeout(timer);
      resizeObserver?.disconnect();
    };
  }, [map, sizeKey]);
  return null;
}

function BoundsFitter({ points, focusKey, maxZoom = 15 }) {
  const map = useMap();
  useEffect(() => {
    if (!map || !points?.length) return;
    if (points.length === 1) {
      map.setView(points[0], maxZoom, { animate: false });
      return;
    }
    const bounds = L.latLngBounds(points.map(([lat, lon]) => L.latLng(lat, lon)));
    if (!bounds.isValid()) return;
    map.fitBounds(bounds.pad(0.18), { animate: false, maxZoom });
  }, [map, points, focusKey, maxZoom]);
  return null;
}

export const VoltageStatusBar = () => {
  const [tooltip, setTooltip] = useState(null);
  const items = [
    { key: 'safe', color: '#22c55e', label: 'Safe', desc: 'v >= 0.97 p.u.' },
    { key: 'near', color: '#eab308', label: 'Near', desc: '0.95 <= v < 0.97 p.u.' },
    { key: 'violation', color: '#ef4444', label: 'Violation', desc: 'v < 0.95 p.u.' },
  ];

  return (
    <div style={{ position: 'relative', display: 'flex', alignItems: 'center', gap: '16px', padding: '10px 14px', background: 'rgba(15,23,42,0.7)', backdropFilter: 'blur(4px)', borderRadius: '10px', border: '1px solid #1e293b' }}>
      <span style={{ fontSize: '10px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.08em', whiteSpace: 'nowrap' }}>Voltage Status</span>
      {items.map((item) => (
        <div
          key={item.key}
          style={{ display: 'flex', alignItems: 'center', gap: '5px', cursor: 'pointer', position: 'relative' }}
          onMouseEnter={() => setTooltip(item.key)}
          onMouseLeave={() => setTooltip(null)}
        >
          <span style={{ width: 10, height: 10, borderRadius: '50%', background: item.color, display: 'inline-block', flexShrink: 0 }} />
          <span style={{ fontSize: '11px', color: '#cbd5e1', whiteSpace: 'nowrap' }}>{item.label}</span>
          {tooltip === item.key && (
            <div
              style={{
                position: 'absolute',
                bottom: '140%',
                left: '50%',
                transform: 'translateX(-50%)',
                background: '#1e293b',
                border: '1px solid #334155',
                borderRadius: '5px',
                padding: '5px 9px',
                fontSize: '11px',
                color: item.color,
                whiteSpace: 'nowrap',
                zIndex: 9999,
                pointerEvents: 'none',
                boxShadow: '0 4px 10px rgba(0,0,0,0.4)',
              }}
            >
              <strong>{item.label}</strong> ({item.desc})
            </div>
          )}
        </div>
      ))}
    </div>
  );
};

function buildDepotSummaries(nodes, scenarios) {
  const tierRank = { safe: 0, near: 1, violation: 2, infeasible: 3 };
  const scenarioGroups = scenarios.reduce((acc, scenario) => {
    if (!scenario?.depot_name) return acc;
    if (!acc[scenario.depot_name]) acc[scenario.depot_name] = [];
    acc[scenario.depot_name].push(scenario);
    return acc;
  }, {});

  return nodes
    .filter((node) => node?.node_type === 'depot' && hasCoordinates(node))
    .map((node) => {
      const relatedScenarios = scenarioGroups[node.depot_name] || [];
      const worstScenario = relatedScenarios.reduce((worst, current) => {
        if (!worst) return current;
        return (tierRank[current.overall_tier] || 0) > (tierRank[worst.overall_tier] || 0) ? current : worst;
      }, null);
      const busCount = nodes.filter((candidate) => candidate.depot_name === node.depot_name && candidate.node_type === 'simbench_bus').length;
      return {
        depot_name: node.depot_name,
        lat: node.lat,
        lon: node.lon,
        busCount,
        scenarioCount: relatedScenarios.length,
        overall_tier: worstScenario?.overall_tier || 'safe',
        simbench_network_id: worstScenario?.simbench_network_id || node.simbench_network_id,
        vehicle_count_assigned: worstScenario?.vehicle_count_assigned || 0,
        chargepoint_count: worstScenario?.chargepoint_count || 0,
      };
    })
    .sort((a, b) => a.depot_name.localeCompare(b.depot_name));
}

function createOrbitMarkers(kind, count, center, options = {}) {
  const total = Math.max(count, 0);
  if (!center || total === 0) return [];
  const maxDisplay = options.maxDisplay || 12;
  const displayCount = Math.max(1, Math.min(maxDisplay, total));
  const latRadius = options.latRadius || 0.00032;
  const lonRadius = options.lonRadius || 0.00046;
  const phase = options.phase || 0;
  const markers = [];
  for (let index = 0; index < displayCount; index += 1) {
    const angle = phase + (Math.PI * 2 * index) / displayCount;
    markers.push({
      kind,
      actualCount: total,
      lat: center[0] + Math.sin(angle) * latRadius,
      lon: center[1] + Math.cos(angle) * lonRadius,
    });
  }
  return markers;
}

function vehicleMarkerVisual(kind) {
  if (kind === 'charging') return { color: '#ef4444', radius: 5.8, label: 'Charging near depot' };
  return { color: '#ef4444', radius: 5.8, label: 'Charging near depot' };
}

function buildVehicleIcon(kind, actualCount) {
  const visual = vehicleMarkerVisual(kind);
  return L.divIcon({
    className: 'ev-presence-icon',
    html: `
      <div style="
        position: relative;
        width: 24px;
        height: 24px;
        border-radius: 999px;
        background: rgba(15,23,42,0.9);
        border: 2px solid ${visual.color};
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.35);
      ">
        <span class="material-symbols-outlined" style="font-size: 14px; line-height: 1; color: ${visual.color};">bolt</span>
        <span style="
          position: absolute;
          top: -6px;
          right: -6px;
          min-width: 14px;
          height: 14px;
          padding: 0 3px;
          border-radius: 999px;
          background: ${visual.color};
          color: #020617;
          font-size: 9px;
          font-weight: 800;
          display: flex;
          align-items: center;
          justify-content: center;
        ">${Math.max(1, Math.min(actualCount || 0, 99))}</span>
      </div>
    `,
    iconSize: [24, 24],
    iconAnchor: [12, 12],
  });
}

function buildVehicleMarkers(selectedNodes, selectedScenarioPayload, currentTimestep, zoom = 13) {
  const vehiclePresence = selectedScenarioPayload?.vehicle_presence;
  const step = vehiclePresence?.timeline?.[currentTimestep];
  if (!step) return [];

  const depotNode = selectedNodes.find((node) => node.node_type === 'depot');
  const depotPoint = depotNode ? [depotNode.lat, depotNode.lon] : null;
  const phase = currentTimestep * 0.35;
  const zoomScale = zoom >= 16 ? 1.9 : zoom >= 14 ? 1.45 : 1;

  return createOrbitMarkers('charging', step.charging_count, depotPoint, {
    latRadius: 0.00022 * zoomScale,
    lonRadius: 0.00035 * zoomScale,
    phase,
    maxDisplay: zoom >= 16 ? 14 : 10,
  });
}

const MapView = ({
  nodes = [],
  edges = [],
  scenarios = [],
  selectedScenarioId,
  selectedScenarioPayload,
  manifest,
  onScenarioChange,
  onClusterSelect,
  currentTimestep = 0,
  viewMode: controlledViewMode,
  baseMap: controlledBaseMap,
  showEdges: controlledShowEdges,
  onJumpToDepot,
  sizeKey,
  containerHeight = '540px',
}) => {
  const [localViewMode] = useState('selected');
  const [localBaseMap] = useState('roads');
  const [localShowEdges] = useState(true);
  const [viewportState, setViewportState] = useState({ bounds: null, zoom: DEFAULT_ZOOM });

  const viewMode = controlledViewMode || localViewMode;
  const baseMap = controlledBaseMap || localBaseMap;
  const showEdges = typeof controlledShowEdges === 'boolean' ? controlledShowEdges : localShowEdges;
  const thresholds = manifest?.thresholds || {
    v_min_limit: 0.95,
    v_max_limit: 1.05,
    v_near_low: 0.97,
    v_near_high: 1.03,
    line_loading_limit: 100.0,
    thermal_near_limit: 90.0,
  };

  const activeBusOrder = useMemo(() => selectedScenarioPayload?.bus_order || manifest?.bus_order || [], [selectedScenarioPayload?.bus_order, manifest?.bus_order]);
  const activeLineOrder = useMemo(() => selectedScenarioPayload?.line_order || manifest?.line_order || [], [selectedScenarioPayload?.line_order, manifest?.line_order]);
  const activeTrafoOrder = useMemo(() => selectedScenarioPayload?.trafo_order || manifest?.trafo_order || [], [selectedScenarioPayload?.trafo_order, manifest?.trafo_order]);
  const busOrderMap = useMemo(() => Object.fromEntries(activeBusOrder.map((id, idx) => [id, idx])), [activeBusOrder]);
  const lineOrderMap = useMemo(() => Object.fromEntries(activeLineOrder.map((id, idx) => [id, idx])), [activeLineOrder]);
  const trafoOrderMap = useMemo(() => Object.fromEntries(activeTrafoOrder.map((id, idx) => [id, idx])), [activeTrafoOrder]);

  const selectedDepotName = selectedScenarioPayload?.depot_name || null;
  const selectedNodes = useMemo(() => {
    if (!selectedDepotName) return [];
    return nodes.filter((node) => node?.depot_name === selectedDepotName);
  }, [nodes, selectedDepotName]);
  const selectedEdges = useMemo(() => {
    if (!selectedDepotName) return [];
    return edges.filter((edge) => edge?.depot_name === selectedDepotName);
  }, [edges, selectedDepotName]);

  const depotSummaries = useMemo(() => buildDepotSummaries(nodes, scenarios), [nodes, scenarios]);
  const cityPoints = useMemo(() => depotSummaries.map((item) => [item.lat, item.lon]), [depotSummaries]);
  const activeNodes = useMemo(() => (viewMode === 'selected' && selectedNodes.length > 0 ? selectedNodes : nodes), [nodes, selectedNodes, viewMode]);
  const activeEdges = useMemo(() => (viewMode === 'selected' && selectedEdges.length > 0 ? selectedEdges : edges), [edges, selectedEdges, viewMode]);

  const busMap = useMemo(() => {
    const map = {};
    activeNodes.forEach((node) => {
      const key = node.bus || node.node_id;
      if (key) map[key] = node;
    });
    return map;
  }, [activeNodes]);

  const shouldRenderGeometry = viewMode === 'selected' || viewportState.zoom >= GEOMETRY_ZOOM_THRESHOLD;
  const visibleNodes = useMemo(() => {
    if (!shouldRenderGeometry) return [];
    if (viewMode === 'selected') {
      return activeNodes.slice(0, MAX_SELECTED_NODES_TO_RENDER);
    }
    const bounds = viewportState.bounds;
    if (!bounds) return [];
    return activeNodes
      .filter((node) => {
        const lon = node.lon ?? node.lng;
        return hasCoordinates(node) && isPointInBounds(node.lat, lon, bounds);
      })
      .slice(0, MAX_CITY_NODES_TO_RENDER);
  }, [activeNodes, shouldRenderGeometry, viewMode, viewportState]);

  const visibleEdges = useMemo(() => {
    if (!showEdges || !shouldRenderGeometry) return [];
    if (viewMode === 'selected') {
      return activeEdges.slice(0, MAX_SELECTED_EDGES_TO_RENDER);
    }
    const bounds = viewportState.bounds;
    if (!bounds) return [];
    return activeEdges
      .filter((edge) => {
        const fromNode = busMap[edge.from_bus];
        const toNode = busMap[edge.to_bus];
        if (!fromNode || !toNode) return false;
        const fromLon = fromNode.lon ?? fromNode.lng;
        const toLon = toNode.lon ?? toNode.lng;
        return isPointInBounds(fromNode.lat, fromLon, bounds) || isPointInBounds(toNode.lat, toLon, bounds);
      })
      .slice(0, MAX_CITY_EDGES_TO_RENDER);
  }, [activeEdges, busMap, shouldRenderGeometry, showEdges, viewMode, viewportState]);

  const center = useMemo(() => {
    const pool = (viewMode === 'city' ? depotSummaries : activeNodes).filter(hasCoordinates);
    if (!pool.length) return DEFAULT_CENTER;
    return [
      pool.reduce((sum, node) => sum + node.lat, 0) / pool.length,
      pool.reduce((sum, node) => sum + (node.lon ?? node.lng), 0) / pool.length,
    ];
  }, [activeNodes, depotSummaries, viewMode]);

  const fitPoints = useMemo(() => {
    if (viewMode === 'city') return cityPoints;
    return selectedNodes.filter(hasCoordinates).map((node) => [node.lat, node.lon ?? node.lng]);
  }, [cityPoints, selectedNodes, viewMode]);

  const getBusVoltage = (busId) => {
    if (!selectedScenarioPayload?.bus_vmin_over_horizon) return null;
    const idx = busOrderMap[busId];
    if (idx === undefined) return null;
    const value = selectedScenarioPayload.bus_vmin_over_horizon[idx];
    return value === undefined ? null : value;
  };

  const getBusStress = (busId) => {
    const voltage = getBusVoltage(busId);
    if (voltage === null) return null;
    const vMin = thresholds.v_min_limit || 0.95;
    const vNear = thresholds.v_near_low || 0.97;
    if (voltage >= vNear) return 0;
    if (voltage >= vMin) return ((vNear - voltage) / (vNear - vMin)) * 50;
    return 50 + ((vMin - voltage) / 0.05) * 50;
  };

  const getEdgeLoading = (edgeId, kind) => {
    if (!selectedScenarioPayload) return null;
    if (kind === 'line') {
      const idx = lineOrderMap[edgeId];
      return idx === undefined ? null : selectedScenarioPayload.line_loading_max_over_horizon?.[idx] ?? null;
    }
    if (kind === 'trafo') {
      const idx = trafoOrderMap[edgeId];
      return idx === undefined ? null : selectedScenarioPayload.trafo_loading_max_over_horizon?.[idx] ?? null;
    }
    return null;
  };

  const vehicleMarkers = useMemo(
    () => buildVehicleMarkers(selectedNodes, selectedScenarioPayload, currentTimestep, viewportState.zoom),
    [selectedNodes, selectedScenarioPayload, currentTimestep, viewportState.zoom]
  );
  const currentVehicleStep = selectedScenarioPayload?.vehicle_presence?.timeline?.[currentTimestep] || null;
  const renderVehicleAsIcon = viewportState.zoom >= 15;
  const activeBasemap = BASEMAPS[baseMap] || BASEMAPS.roads;
  const mapInstanceKey = `${baseMap}:${viewMode}:${sizeKey || 'base'}`;
  const summaryMarkersVisible = viewMode === 'city';

  const handleMapState = useCallback((nextState) => setViewportState(nextState), []);
  const jumpToDepot = useCallback(
    (depotName) => {
      if (onJumpToDepot) {
        onJumpToDepot(depotName);
        return;
      }
      const candidate = scenarios.find((scenario) => scenario.depot_name === depotName);
      if (candidate) onScenarioChange?.(candidate.scenario_id);
    },
    [onJumpToDepot, onScenarioChange, scenarios]
  );

  return (
    <div style={{ height: containerHeight, width: '100%', position: 'absolute', inset: 0, overflow: 'hidden', pointerEvents: 'auto' }}>
      <MapContainer
        key={mapInstanceKey}
        center={center}
        zoom={DEFAULT_ZOOM}
        style={{ height: '100%', minHeight: containerHeight, width: '100%', background: '#0f172a' }}
        zoomControl
        scrollWheelZoom
        preferCanvas
      >
        <TileLayer attribution={activeBasemap.attribution} url={activeBasemap.url} />
        <MapStateReporter onStateChange={handleMapState} />
        <MapSizeInvalidator sizeKey={sizeKey || `${selectedScenarioId || selectedDepotName || 'overview'}:${viewMode}:${baseMap}:${showEdges}`} />
        {fitPoints.length > 0 && (
          <BoundsFitter
            points={fitPoints}
            focusKey={`${selectedScenarioId || selectedDepotName || 'overview'}:${viewMode}`}
            maxZoom={viewMode === 'city' ? 11 : 15}
          />
        )}

        {visibleEdges.map((edge) => {
          const fromNode = busMap[edge.from_bus];
          const toNode = busMap[edge.to_bus];
          const fromLon = fromNode?.lon ?? fromNode?.lng;
          const toLon = toNode?.lon ?? toNode?.lng;
          if (!hasCoordinates(fromNode) || !hasCoordinates(toNode)) return null;
          const loading = getEdgeLoading(edge.edge_id, edge.kind);
          const tier = loading !== null ? getLoadingTier(loading, thresholds) : edge.kind === 'bridge' ? 'safe' : 'unknown';
          const color = edge.kind === 'bridge' ? '#94a3b8' : getTierColor(tier);
          return (
            <Polyline
              key={edge.edge_id}
              positions={[[fromNode.lat, fromLon], [toNode.lat, toLon]]}
              pathOptions={{
                color,
                dashArray: edge.kind === 'bridge' ? '4 6' : null,
                weight: edge.kind === 'trafo' ? 3.2 : edge.kind === 'bridge' ? 2.4 : 1.8,
                opacity: tier === 'unknown' ? 0.35 : 0.82,
              }}
            >
              <Popup>
                <div style={{ color: '#000', minWidth: 150 }}>
                  <strong>{edge.edge_id}</strong><br />
                  Type: {edge.kind}<br />
                  {loading !== null && <>Loading: {loading.toFixed(1)}%<br /></>}
                  Status: <span style={{ color }}>{tier}</span>
                </div>
              </Popup>
            </Polyline>
          );
        })}

        {visibleNodes.map((node) => {
          const lon = node.lon ?? node.lng;
          const busKey = node.bus || node.node_id;
          if (!hasCoordinates(node)) return null;
          const voltage = getBusVoltage(busKey);
          const tier = voltage !== null ? getVoltageTier(voltage, thresholds) : 'unknown';
          const visual = nodeVisual(node, tier, selectedScenarioPayload);
          return (
            <CircleMarker
              key={busKey}
              center={[node.lat, lon]}
              pathOptions={{ color: visual.color, fillColor: visual.fillColor, fillOpacity: visual.fillOpacity, weight: visual.weight }}
              radius={visual.radius}
              eventHandlers={{
                click: () => {
                  if (node?.node_type && node.node_type !== 'simbench_bus') return;
                  const stress = getBusStress(busKey);
                  onClusterSelect?.({
                    cluster_id: node.name || node.cluster_id,
                    bus_id: busKey,
                    voltage,
                    stress_score: stress,
                    tier,
                    verdict: tier === 'safe' ? 'OK' : tier === 'near' ? 'CAUTIOUS' : 'REJECT',
                  });
                },
              }}
            >
              <Popup>
                <div style={{ color: '#000', minWidth: 180 }}>
                  <strong>{node?.node_type === 'depot' ? 'Depot' : node?.node_type === 'ukpn_anchor' ? 'UKPN Anchor' : `Bus ${busKey}`}</strong><br />
                  Name: {node.name || node.cluster_id}<br />
                  {node?.node_type && <>Type: {node.node_type}<br /></>}
                  {node.vn_kv ? <>Voltage Level: {node.vn_kv} kV<br /></> : null}
                  {node.depot_name && <>Depot: {node.depot_name}<br /></>}
                  {voltage !== null && <>Min Voltage: {voltage.toFixed(4)} p.u.<br /></>}
                  Status: <span style={{ color: getTierColor(tier) }}>{tier}</span>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}

        {summaryMarkersVisible && depotSummaries.map((summary) => (
          <CircleMarker
            key={`summary:${summary.depot_name}`}
            center={[summary.lat, summary.lon]}
            radius={9}
            pathOptions={{ color: '#111827', fillColor: getTierColor(summary.overall_tier), fillOpacity: 0.9, weight: 2.2 }}
            eventHandlers={{ click: () => jumpToDepot(summary.depot_name) }}
          >
            <Tooltip direction="top" offset={[0, -10]} opacity={0.96}>
              <div style={{ fontSize: '11px', fontWeight: 700 }}>{summary.depot_name}</div>
            </Tooltip>
            <Popup>
              <div style={{ color: '#000', minWidth: 170 }}>
                <strong>{summary.depot_name}</strong><br />
                Surrogate buses: {summary.busCount}<br />
                EV population: {summary.vehicle_count_assigned}<br />
                Chargepoints: {summary.chargepoint_count}<br />
                Scenario rows: {summary.scenarioCount}<br />
                Network: {summary.simbench_network_id}<br />
                Worst tier: {summary.overall_tier}
              </div>
            </Popup>
          </CircleMarker>
        ))}

        {vehicleMarkers.map((marker, index) => {
          const visual = vehicleMarkerVisual(marker.kind);
          if (renderVehicleAsIcon) {
            return (
              <Marker
                key={`vehicle:${marker.kind}:${index}`}
                position={[marker.lat, marker.lon]}
                icon={buildVehicleIcon(marker.kind, marker.actualCount)}
              >
                <Popup>
                  <div style={{ color: '#000', minWidth: 180 }}>
                    <strong>{visual.label}</strong><br />
                    Depot: {selectedDepotName}<br />
                    Vehicles represented: {marker.actualCount}
                  </div>
                </Popup>
              </Marker>
            );
          }
          return (
            <CircleMarker
              key={`vehicle:${marker.kind}:${index}`}
              center={[marker.lat, marker.lon]}
              radius={visual.radius}
              pathOptions={{ color: visual.color, fillColor: visual.color, fillOpacity: 0.9, weight: 1.2 }}
            >
              <Popup>
                <div style={{ color: '#000', minWidth: 180 }}>
                  <strong>{visual.label}</strong><br />
                  Depot: {selectedDepotName}<br />
                  Visual markers shown: {marker.actualCount}
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>

      <div style={{ position: 'absolute', top: 12, left: 12, zIndex: 900, display: 'flex', flexDirection: 'column', gap: '10px', maxWidth: '280px' }}>
        {selectedScenarioPayload && (
          <div style={{ background: 'rgba(15,23,42,0.9)', padding: '12px 14px', borderRadius: '10px', color: '#e2e8f0', fontSize: '12px', border: '1px solid rgba(148,163,184,0.18)', backdropFilter: 'blur(8px)' }}>
            <div style={{ fontWeight: 'bold', marginBottom: '6px' }}>{selectedScenarioPayload.depot_name || selectedScenarioPayload.scenario_id}</div>
            <div style={{ display: 'inline-block', padding: '2px 8px', borderRadius: '999px', background: getTierColor(selectedScenarioPayload.overall_tier), color: 'white', marginBottom: '8px', fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
              {selectedScenarioPayload.overall_tier}
            </div>
            <div>Network: {selectedScenarioPayload.simbench_network_id}</div>
            <div>UKPN: {selectedScenarioPayload.candidate_id || selectedScenarioPayload.chosen_ukpn_candidate}</div>
            <div>Rendered feeder mode: {viewMode === 'selected' ? 'Selected feeder' : 'City context'}</div>
            <div style={{ marginTop: '8px', fontSize: '11px', color: '#94a3b8' }}>Representative hybrid twin only</div>
          </div>
        )}

        {currentVehicleStep && (
          <div style={{ background: 'rgba(15,23,42,0.86)', padding: '12px 14px', borderRadius: '10px', color: '#e2e8f0', fontSize: '11px', border: '1px solid rgba(148,163,184,0.18)', backdropFilter: 'blur(8px)' }}>
            <div style={{ fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.1em', color: '#94a3b8', marginBottom: '8px' }}>Charging EVs On Map</div>
            <div>Charging: {currentVehicleStep.charging_count}</div>
            <div style={{ marginTop: '6px', color: '#94a3b8' }}>
              Away and transit states stay in scenario metrics only and are not drawn as fake moving markers.
            </div>
          </div>
        )}
      </div>

      <div style={{ position: 'absolute', bottom: 16, right: 16, zIndex: 900, background: 'rgba(15,23,42,0.86)', border: '1px solid rgba(148,163,184,0.18)', borderRadius: '10px', padding: '10px 12px', backdropFilter: 'blur(8px)', minWidth: '216px' }}>
        <div style={{ fontSize: '10px', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '8px', fontWeight: 700 }}>Map legend</div>
        {[
          ['#60d4fb', 'Depot / Optimise Prime site'],
          ['#f59e0b', 'UKPN anchor'],
          ['#f97316', 'Primary injection node'],
          ['#d946ef', 'Secondary injection node'],
          ['#22c55e', 'SimBench voltage-highlighted buses'],
          ['#1d4ed8', 'Higher-voltage backbone buses'],
          ['#ef4444', 'Charging EV markers'],
        ].map(([color, label]) => (
          <div key={label} style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px', color: '#e2e8f0', fontSize: '11px' }}>
            <span style={{ width: '10px', height: '10px', borderRadius: '999px', background: color, display: 'inline-block', border: '1px solid rgba(255,255,255,0.2)' }} />
            <span>{label}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

export default MapView;
