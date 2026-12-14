import React, { useEffect, useMemo, useState } from 'react';
import { CircleMarker, MapContainer, Polygon, Polyline, Popup, TileLayer, Tooltip, useMap } from 'react-leaflet';
import L from 'leaflet';
import { Eye, EyeOff, Layers, Map as MapIcon, Network } from 'lucide-react';
import 'leaflet/dist/leaflet.css';

import Layout from '../Layout/Layout';
import {
  loadPhase39Area,
  loadPhase39AssetDetail,
  loadPhase39CandidateTopology,
  loadPhase39PylovoComparison,
  loadPhase39ScenarioSummary,
  loadPhase39ScenarioTimestepIndex,
  loadPhase39Startup,
  loadPhase39TimestepChunk,
} from '../../data/loadPhase39Rehearsal';

const LANE_OPTIONS = [
  { value: 'production', label: 'Production' },
  { value: 'stress_reinforcement', label: 'Stress / reinforcement' },
];

const CAVEAT_TEXT = [
  'Representative RNM-lite topology',
  'Not exact hidden UKPN LV cable truth',
  'Balanced AC only',
  'Unbalanced 3ph not validated',
  'Harmonics not modelled',
  'Transformer ageing not modelled',
  'Protection / fault / N-1 not modelled',
  'Screening label, not operational approval.',
];

const STATUS_COLORS = {
  safe: '#2dd4bf',
  near: '#facc15',
  violation: '#fb7185',
  infeasible: '#fb7185',
  unknown: '#94a3b8',
};

const DEFAULT_LAYER_VISIBILITY = {
  secondaryBoundary: true,
  roadPrior: false,
  lvFeederTrunks: true,
  servicePcc: false,
  transformerAnchor: true,
  publicEvStations: true,
  loadClusters: true,
  selectedCriticalElement: true,
  alternativeCandidates: false,
  selectedCandidateOnly: true,
  pylovoComparison: true,
  summarizeDenseTopology: true,
};

const ROAD_BASEMAP = {
  url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
};

const DENSE_EDGE_LIMIT = 72;
const DENSE_FEEDER_LIMIT = 52;
const DENSE_TRANSFORMER_LIMIT = 5;

function finite(value) {
  if (value === null || value === undefined || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function formatValue(value, unit = '', digits = 1) {
  const parsed = finite(value);
  if (parsed === null) return 'unavailable';
  return `${parsed.toLocaleString(undefined, { maximumFractionDigits: digits })}${unit ? ` ${unit}` : ''}`;
}

function compactId(value) {
  const text = String(value || '');
  if (text.length <= 34) return text;
  return `${text.slice(0, 15)}...${text.slice(-14)}`;
}

function pickSeriesValue(series, step, key) {
  const row = (series || []).find((point) => Number(point.step) === Number(step));
  return row ? row[key] : null;
}

function seriesMax(series, key) {
  const values = (series || []).map((point) => finite(point[key])).filter((value) => value !== null);
  return values.length ? Math.max(...values) : null;
}

function seriesMin(series, key) {
  const values = (series || []).map((point) => finite(point[key])).filter((value) => value !== null);
  return values.length ? Math.min(...values) : null;
}

function useJsonLoad(loader, input) {
  const [state, setState] = useState({ data: null, loading: false, error: null });

  useEffect(() => {
    let cancelled = false;
    if (!input) {
      setState({ data: null, loading: false, error: null });
      return undefined;
    }
    setState((current) => ({ ...current, loading: true, error: null }));
    loader(input)
      .then((data) => {
        if (!cancelled) setState({ data, loading: false, error: null });
      })
      .catch((error) => {
        if (!cancelled) setState({ data: null, loading: false, error: error.message });
      });
    return () => {
      cancelled = true;
    };
  }, [loader, input]);

  return state;
}

function SelectControl({ label, value, options, onChange, disabled = false }) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs text-[#9aa8bd]">
      <span>{label}</span>
      <select
        value={value || ''}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
        className="min-h-10 rounded-md border border-[#334155] bg-[#111827] px-3 text-sm text-[#e5edf6] outline-none disabled:opacity-40"
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function MetricTile({ label, value, subtext, tone = 'neutral' }) {
  const color = tone === 'bad' ? '#fb7185' : tone === 'warn' ? '#facc15' : tone === 'good' ? '#2dd4bf' : '#dbeafe';
  return (
    <div className="rounded-md border border-[#334155]/70 bg-[#111827] p-3">
      <div className="text-xs text-[#94a3b8]">{label}</div>
      <div className="mt-1 text-lg font-semibold" style={{ color }}>{value}</div>
      {subtext ? <div className="mt-1 text-xs text-[#64748b]">{subtext}</div> : null}
    </div>
  );
}

function ScopePanel({ title, children }) {
  return (
    <section className="rounded-md border border-[#334155]/70 bg-[#0f172a] p-4">
      <h3 className="text-sm font-semibold text-[#e5edf6]">{title}</h3>
      <div className="mt-3">{children}</div>
    </section>
  );
}

function MiniSeries({ series, valueKey, color = '#60a5fa', label }) {
  const points = (series || []).map((point) => ({
    step: finite(point.step),
    value: finite(point[valueKey]),
  })).filter((point) => point.step !== null && point.value !== null);
  if (!points.length) {
    return <div className="text-xs text-[#64748b]">{label}: unavailable</div>;
  }
  const minX = Math.min(...points.map((point) => point.step));
  const maxX = Math.max(...points.map((point) => point.step));
  const minY = Math.min(...points.map((point) => point.value));
  const maxY = Math.max(...points.map((point) => point.value));
  const width = 260;
  const height = 64;
  const coords = points.map((point) => {
    const x = maxX === minX ? 0 : ((point.step - minX) / (maxX - minX)) * width;
    const y = maxY === minY ? height / 2 : height - ((point.value - minY) / (maxY - minY)) * height;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  return (
    <div>
      <div className="mb-1 text-xs text-[#94a3b8]">{label}</div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-16 w-full rounded-md bg-[#0b1120]">
        <polyline points={coords} fill="none" stroke={color} strokeWidth="2" />
      </svg>
    </div>
  );
}

function validLatLon(latValue, lonValue) {
  const lat = finite(latValue);
  const lon = finite(lonValue);
  if (lat === null || lon === null) return null;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
  return [lat, lon];
}

function nodePosition(node) {
  return validLatLon(node?.latitude, node?.longitude);
}

function edgeIsService(edge) {
  return edge?.display_layer === 'generated_service_edge'
    || String(edge?.element_type || '').toLowerCase().includes('service')
    || String(edge?.source_class || '').toLowerCase().includes('service')
    || String(edge?.source_class || '').toLowerCase().includes('pcc');
}

function edgeIsTransformer(edge) {
  return edge?.display_layer === 'transformer' || String(edge?.element_type || '').toLowerCase().includes('transformer');
}

function edgeIsFeeder(edge) {
  return !edgeIsService(edge) && !edgeIsTransformer(edge);
}

function edgeUsesRoadPrior(edge) {
  const status = String(edge?.route_truth_status || '').toLowerCase();
  const source = String(edge?.geometry_source || '').toLowerCase();
  return status.includes('road_distance_matrix') || source.includes('road') || source.includes('prior');
}

function edgeRole(edge) {
  if (edgeIsTransformer(edge)) return 'transformer';
  if (edgeIsService(edge)) return 'service approximation';
  return 'feeder trunk';
}

function edgeVoltageLevel(edge) {
  const from = finite(edge?.from_vn_kv);
  const to = finite(edge?.to_vn_kv);
  const vn = finite(edge?.vn_kv);
  if (from !== null && to !== null && from !== to) return `${from} kV to ${to} kV`;
  if (vn !== null) return `${vn} kV`;
  if (from !== null) return `${from} kV`;
  if (to !== null) return `${to} kV`;
  return 'unavailable';
}

function edgeId(edge) {
  return edge?.electrical_edge_id || edge?.line_ref || edge?.synthetic_cable_id || edge?.trafo_ref || edge?.synthetic_transformer_link_id;
}

function displayText(value) {
  if (value === null || value === undefined || value === '') return 'unavailable';
  if (typeof value === 'number') return Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 5 }) : 'unavailable';
  return String(value);
}

function edgeDenseRank(edge) {
  const lengthScore = finite(edge?.length_km) ?? 0;
  if (edgeIsFeeder(edge)) return 3000 + lengthScore;
  if (edgeIsTransformer(edge)) return 2000 + lengthScore;
  if (edgeIsService(edge)) return 1000 + lengthScore;
  return lengthScore;
}

function summarizeDenseEdges(edges, edgeStatus) {
  if (edges.length <= DENSE_EDGE_LIMIT) return { edges, summarized: false, hiddenCount: 0 };
  const byId = new Map();
  const add = (edge) => {
    const id = edgeId(edge);
    if (id && !byId.has(id)) byId.set(id, edge);
  };
  edges
    .filter((edge) => edgeStatus.get(edgeId(edge))?.is_critical_element)
    .forEach(add);
  edges
    .filter(edgeIsTransformer)
    .sort((left, right) => edgeDenseRank(right) - edgeDenseRank(left))
    .slice(0, DENSE_TRANSFORMER_LIMIT)
    .forEach(add);
  edges
    .filter(edgeIsFeeder)
    .sort((left, right) => edgeDenseRank(right) - edgeDenseRank(left))
    .slice(0, DENSE_FEEDER_LIMIT)
    .forEach(add);
  if (byId.size < Math.min(DENSE_EDGE_LIMIT, edges.length)) {
    edges
      .filter((edge) => !byId.has(edgeId(edge)))
      .sort((left, right) => edgeDenseRank(right) - edgeDenseRank(left))
      .slice(0, DENSE_EDGE_LIMIT - byId.size)
      .forEach(add);
  }
  const visible = Array.from(byId.values());
  return {
    edges: visible,
    summarized: true,
    hiddenCount: Math.max(edges.length - visible.length, 0),
  };
}

function candidateSelectableForLane(candidate, selectedLane) {
  if (!candidate || candidate.dashboard_visible === false || candidate.lane !== selectedLane) return false;
  if (selectedLane === 'production') return Boolean(candidate.production_selectable);
  if (selectedLane === 'stress_reinforcement') return !candidate.production_selectable;
  return true;
}

function laneLabel(value) {
  return LANE_OPTIONS.find((option) => option.value === value)?.label || value || 'selected lane';
}

function buildNodeMaps(topology) {
  const byId = new Map();
  const byDemand = new Map();
  (topology?.nodes || []).forEach((node) => {
    if (node.electrical_node_id) byId.set(String(node.electrical_node_id), node);
    if (node.linked_demand_point_id && !byDemand.has(String(node.linked_demand_point_id))) {
      byDemand.set(String(node.linked_demand_point_id), node);
    }
  });
  return { byId, byDemand };
}

function edgePositions(edge, nodeMap) {
  if (edge?.geometry?.type === 'LineString' && Array.isArray(edge.geometry.coordinates)) {
    const coords = edge.geometry.coordinates
      .map((coord) => validLatLon(coord?.[1], coord?.[0]))
      .filter(Boolean);
    if (coords.length >= 2) return coords;
  }
  const stored = (edge?.positions || [])
    .map((position) => validLatLon(position?.[0], position?.[1]))
    .filter(Boolean);
  if (stored.length >= 2) return stored;
  const from = nodePosition(nodeMap?.get(String(edge?.from_node_id)));
  const to = nodePosition(nodeMap?.get(String(edge?.to_node_id)));
  return from && to ? [from, to] : [];
}

function assetPosition(asset, demandNodeMap) {
  const direct = validLatLon(asset?.latitude, asset?.longitude);
  if (direct) return { position: direct, source: 'asset_coordinate' };
  const demandId = asset?.demand_point_id;
  const demandNode = demandId ? demandNodeMap.get(String(demandId)) : null;
  const fallback = nodePosition(demandNode);
  if (fallback) return { position: fallback, source: 'reconstructed_load_bus_or_pcc' };
  return { position: null, source: 'missing_geometry' };
}

function collectTopologyPoints(topology) {
  const maps = buildNodeMaps(topology);
  const points = [];
  (topology?.nodes || []).forEach((node) => {
    const point = nodePosition(node);
    if (point) points.push(point);
  });
  (topology?.edges || []).forEach((edge) => {
    edgePositions(edge, maps.byId).forEach((point) => points.push(point));
  });
  (topology?.assets || []).forEach((asset) => {
    const point = assetPosition(asset, maps.byDemand).position;
    if (point) points.push(point);
  });
  return points;
}

function deriveBoundary(topology) {
  const raw = topology?.secondary_area_boundary || topology?.area_boundary || topology?.boundary;
  if (Array.isArray(raw)) {
    const points = raw.map((point) => validLatLon(point?.[0], point?.[1])).filter(Boolean);
    if (points.length >= 3) return { positions: points, source: 'stored_secondary_area_boundary' };
  }
  if (raw?.type === 'Polygon' && Array.isArray(raw.coordinates?.[0])) {
    const points = raw.coordinates[0].map((coord) => validLatLon(coord?.[1], coord?.[0])).filter(Boolean);
    if (points.length >= 3) return { positions: points, source: 'stored_secondary_area_boundary' };
  }
  const points = collectTopologyPoints(topology);
  if (!points.length) return { positions: [], source: 'missing_secondary_area_boundary' };
  const lats = points.map((point) => point[0]);
  const lons = points.map((point) => point[1]);
  const latPad = Math.max((Math.max(...lats) - Math.min(...lats)) * 0.24, 0.00035);
  const lonPad = Math.max((Math.max(...lons) - Math.min(...lons)) * 0.24, 0.00045);
  const south = Math.min(...lats) - latPad;
  const north = Math.max(...lats) + latPad;
  const west = Math.min(...lons) - lonPad;
  const east = Math.max(...lons) + lonPad;
  return {
    positions: [[south, west], [south, east], [north, east], [north, west]],
    source: 'generated_review_envelope_from_candidate_nodes',
  };
}

function hasStoredCableGeometry(topology) {
  return (topology?.edges || []).some((edge) => edge?.geometry?.type === 'LineString' && Array.isArray(edge.geometry.coordinates));
}

function hasGisCoordinates(topology) {
  return collectTopologyPoints(topology).length > 0;
}

function buildProjection(topology) {
  const points = collectTopologyPoints(topology);
  if (!points.length) return () => [360, 210];
  const minLat = Math.min(...points.map((point) => point[0]));
  const maxLat = Math.max(...points.map((point) => point[0]));
  const minLon = Math.min(...points.map((point) => point[1]));
  const maxLon = Math.max(...points.map((point) => point[1]));
  return (latValue, lonValue) => {
    const point = validLatLon(latValue, lonValue);
    if (!point) return null;
    const [lat, lon] = point;
    const pad = 28;
    const width = 720 - pad * 2;
    const height = 420 - pad * 2;
    const x = pad + (maxLon === minLon ? 0.5 : (lon - minLon) / (maxLon - minLon)) * width;
    const y = pad + (maxLat === minLat ? 0.5 : (maxLat - lat) / (maxLat - minLat)) * height;
    return [x, y];
  };
}

function LeafletBoundsFitter({ points, focusKey }) {
  const map = useMap();
  useEffect(() => {
    if (!map || !points.length) return;
    if (points.length === 1) {
      map.setView(points[0], 16, { animate: false });
      return;
    }
    const bounds = L.latLngBounds(points.map((point) => L.latLng(point[0], point[1])));
    if (bounds.isValid()) map.fitBounds(bounds.pad(0.22), { animate: false, maxZoom: 17 });
  }, [focusKey, map, points]);
  return null;
}

function LeafletSizeInvalidator({ sizeKey }) {
  const map = useMap();
  useEffect(() => {
    if (!map) return undefined;
    const container = map.getContainer();
    const invalidate = () => map.invalidateSize({ animate: false, pan: false });
    invalidate();
    const first = window.setTimeout(invalidate, 80);
    const second = window.setTimeout(invalidate, 300);
    const observer = typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => window.requestAnimationFrame(invalidate))
      : null;
    if (observer && container?.parentElement) observer.observe(container.parentElement);
    return () => {
      window.clearTimeout(first);
      window.clearTimeout(second);
      observer?.disconnect();
    };
  }, [map, sizeKey]);
  return null;
}

function EdgeMetadata({ edge, statusRow }) {
  const rows = [
    ['edge_id', edge?.electrical_edge_id],
    ['element_type', edge?.element_type],
    ['topology_candidate_id', edge?.topology_candidate_id],
    ['candidate_type', edge?.candidate_type],
    ['source_class', edge?.source_class],
    ['route_truth_status', edge?.route_truth_status],
    ['electrical_truth_status', edge?.electrical_truth_status],
    ['geometry_source', edge?.geometry_source || (edge?.geometry ? 'stored_geometry' : 'straight_line_between_stored_endpoints')],
    ['length_km', edge?.length_km],
    ['voltage_level', edgeVoltageLevel(edge)],
    ['cable_type_id', edge?.cable_type_id],
    ['edge_role', edgeRole(edge)],
    ['critical_element', statusRow?.is_critical_element ? 'yes' : 'no'],
  ];
  return (
    <div className="min-w-[280px] max-w-[420px] text-xs text-[#0f172a]">
      <div className="mb-2 font-semibold">{edge?.truth_label || edgeRole(edge)}</div>
      <div className="grid grid-cols-[130px_minmax(0,1fr)] gap-x-2 gap-y-1">
        {rows.map(([label, value]) => (
          <React.Fragment key={label}>
            <div className="font-semibold">{label}</div>
            <div className="break-words">{displayText(value)}</div>
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

function assetTooltip(asset, positionSource, active) {
  return [
    asset?.truth_label || asset?.display_layer || 'asset',
    `asset_id: ${displayText(asset?.asset_id || asset?.source_asset_id)}`,
    `asset_type: ${displayText(asset?.asset_type || asset?.load_class)}`,
    `source_class: ${displayText(asset?.source_class)}`,
    `truth_status: ${displayText(asset?.truth_status)}`,
    `geometry_source: ${positionSource}`,
    `active_selected_step: ${active ? 'yes' : 'no'}`,
  ].join('\n');
}

function layerAllowed(edge, layers) {
  if (edgeIsTransformer(edge)) return layers.transformerAnchor;
  if (edgeIsService(edge)) return layers.servicePcc;
  return layers.lvFeederTrunks;
}

function edgeStyle(edge, statusRow, options = {}) {
  if (options.pylovoComparison) {
    const layer = String(edge?.display_layer || '');
    if (layer.includes('service') || layer.includes('connector')) {
      return { color: '#a7f3d0', weight: 1.4, opacity: 0.42, dashArray: '4 7' };
    }
    return { color: '#14b8a6', weight: 3.4, opacity: 0.92 };
  }
  if (options.roadPrior) {
    return { color: '#94a3b8', weight: 2, opacity: 0.45, dashArray: '2 7' };
  }
  if (options.alternative) {
    return { color: '#f59e0b', weight: 1.8, opacity: 0.38, dashArray: '7 7' };
  }
  if (statusRow?.is_critical_element) {
    return { color: '#fb7185', weight: 6, opacity: 0.98 };
  }
  if (edgeIsTransformer(edge)) {
    return { color: '#c084fc', weight: 4, opacity: 0.95, dashArray: '2 4' };
  }
  if (edgeIsService(edge)) {
    return { color: '#86efac', weight: 1.5, opacity: 0.35, dashArray: '5 6' };
  }
  if (String(edge?.generation_stage || '').includes('stress') || String(edge?.candidate_status || '').includes('reinforcement')) {
    return { color: '#fb923c', weight: 3, opacity: 0.88, dashArray: '8 5' };
  }
  return { color: STATUS_COLORS[statusRow?.loading_status] || '#38bdf8', weight: 3, opacity: 0.9 };
}

