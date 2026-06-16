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

function LayerToggle({ checked, disabled = false, label, onChange }) {
  return (
    <label className={`flex min-w-0 items-center gap-2 rounded-md border border-[#334155] bg-[#111827] px-2 py-2 text-xs ${disabled ? 'text-[#64748b]' : 'text-[#dbeafe]'}`}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
        className="h-4 w-4 accent-[#38bdf8]"
      />
      <span className="truncate">{label}</span>
    </label>
  );
}

function ModeButton({ active, icon, label, onClick }) {
  const ButtonIcon = icon;
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
        active
          ? 'border-[#38bdf8] bg-[#0c4a6e] text-[#e0f2fe]'
          : 'border-[#334155] bg-[#111827] text-[#cbd5e1]'
      }`}
    >
      <ButtonIcon size={15} />
      {label}
    </button>
  );
}

function TopologyLegend() {
  const rows = [
    ['#f59e0b', 'observed UKPN anchor'],
    ['#94a3b8', 'OS road/civil prior'],
    ['#38bdf8', 'generated RNM-lite LV feeder trunk'],
    ['#14b8a6', 'PyLoVo-style street tree'],
    ['#86efac', 'service/PCC approximation'],
    ['#22c55e', 'public EV station'],
    ['#fb7185', 'load cluster'],
    ['#c084fc', 'transformer'],
    ['#fb923c', 'reinforcement/stress-only edge'],
    ['#fb7185', 'selected critical element'],
  ];
  return (
    <div className="grid gap-2 text-xs text-[#94a3b8] md:grid-cols-3 xl:grid-cols-4">
      {rows.map(([color, label]) => (
        <div key={label} className="flex items-center gap-2">
          <span className="h-2.5 w-5 rounded-sm" style={{ backgroundColor: color }} />
          <span>{label}</span>
        </div>
      ))}
    </div>
  );
}

function TopologyMapView({ topology, alternativeTopologies, pylovoComparison, chunk, layers, selectedCandidateId }) {
  const [basemapEventState, setBasemapEventState] = useState({ key: '', loaded: 0, failed: 0 });
  const maps = useMemo(() => buildNodeMaps(topology), [topology]);
  const boundary = useMemo(() => deriveBoundary(topology), [topology]);
  const edgeStatus = useMemo(() => {
    const map = new Map();
    [...(chunk?.line_step_results || []), ...(chunk?.trafo_step_results || [])].forEach((row) => {
      const id = row.line_ref || row.synthetic_cable_id || row.trafo_ref || row.synthetic_transformer_link_id;
      if (id) map.set(id, row);
    });
    return map;
  }, [chunk]);
  const activeEvAssets = useMemo(() => {
    const ids = new Set();
    (chunk?.nodal_injections || []).forEach((row) => {
      if (row.active_ev_station && row.asset_id) ids.add(String(row.asset_id));
    });
    return ids;
  }, [chunk]);
  const points = useMemo(() => {
    const base = collectTopologyPoints(topology);
    boundary.positions.forEach((point) => base.push(point));
    if (layers.pylovoComparison) {
      (pylovoComparison?.edges || []).forEach((edge) => {
        edgePositions(edge).forEach((point) => base.push(point));
      });
    }
    return base;
  }, [boundary.positions, layers.pylovoComparison, pylovoComparison, topology]);
  const center = points[0] || [51.5074, -0.1278];
  const selectedEdges = useMemo(() => topology?.edges || [], [topology]);
  const displayableSelectedEdges = useMemo(() => selectedEdges.filter((edge) => {
    const statusRow = edgeStatus.get(edgeId(edge));
    const showCritical = layers.selectedCriticalElement && statusRow?.is_critical_element;
    return layerAllowed(edge, layers) || showCritical;
  }), [edgeStatus, layers, selectedEdges]);
  const selectedEdgeSummary = useMemo(
    () => (layers.summarizeDenseTopology ? summarizeDenseEdges(displayableSelectedEdges, edgeStatus) : {
      edges: displayableSelectedEdges,
      summarized: false,
      hiddenCount: 0,
    }),
    [displayableSelectedEdges, edgeStatus, layers.summarizeDenseTopology],
  );
  const comparisonEdges = (layers.alternativeCandidates && !layers.selectedCandidateOnly)
    ? alternativeTopologies.flatMap((item) => item?.edges || [])
    : [];
  const pylovoComparisonEdges = layers.pylovoComparison
    ? (pylovoComparison?.edges || []).filter((edge) => edge?.display_layer !== 'pylovo_style_service_connector')
    : [];
  const basemapKey = selectedCandidateId || 'phase39-map';
  const basemapState = basemapEventState.key === basemapKey ? basemapEventState : { key: basemapKey, loaded: 0, failed: 0 };
  const recordTileEvent = (field) => {
    setBasemapEventState((current) => {
      const base = current.key === basemapKey ? current : { key: basemapKey, loaded: 0, failed: 0 };
      return { ...base, [field]: base[field] + 1 };
    });
  };

  return (
    <div className="relative overflow-hidden rounded-md border border-[#334155] bg-[#020617]" style={{ minHeight: 520 }}>
      <MapContainer
        key={selectedCandidateId || 'phase39-map'}
        center={center}
        zoom={15}
        scrollWheelZoom
        className="w-full"
        style={{ height: 520, minHeight: 520, width: '100%', background: '#07111f' }}
      >
        <TileLayer
          url={ROAD_BASEMAP.url}
          attribution={ROAD_BASEMAP.attribution}
          eventHandlers={{
            tileload: () => recordTileEvent('loaded'),
            tileerror: () => recordTileEvent('failed'),
          }}
        />
        <LeafletSizeInvalidator sizeKey={selectedCandidateId} />
        <LeafletBoundsFitter points={points} focusKey={selectedCandidateId} />
        {layers.secondaryBoundary && boundary.positions.length >= 3 ? (
          <Polygon
            positions={boundary.positions}
            pathOptions={{
              color: boundary.source === 'stored_secondary_area_boundary' ? '#facc15' : '#fbbf24',
              weight: 2,
              opacity: 0.8,
              fillOpacity: 0.05,
              dashArray: boundary.source === 'stored_secondary_area_boundary' ? undefined : '6 6',
            }}
          >
            <Tooltip sticky>
              {boundary.source === 'stored_secondary_area_boundary'
                ? 'Selected secondary area boundary'
                : 'Generated review envelope; stored secondary area boundary unavailable'}
            </Tooltip>
          </Polygon>
        ) : null}
        {layers.roadPrior ? selectedEdges.filter(edgeUsesRoadPrior).map((edge) => {
          const positions = edgePositions(edge, maps.byId);
          if (positions.length < 2) return null;
          return (
            <Polyline key={`road-${edge.electrical_edge_id}`} positions={positions} pathOptions={edgeStyle(edge, null, { roadPrior: true })}>
              <Tooltip sticky>OS road/civil prior cue, not cable truth</Tooltip>
            </Polyline>
          );
        }) : null}
        {comparisonEdges.map((edge) => {
          const positions = edgePositions(edge, buildNodeMaps({ nodes: alternativeTopologies.find((item) => (item?.edges || []).includes(edge))?.nodes || [] }).byId);
          if (positions.length < 2) return null;
          return (
            <Polyline key={`alt-${edge.electrical_edge_id}`} positions={positions} pathOptions={edgeStyle(edge, null, { alternative: true })}>
              <Tooltip sticky>{`Alternative candidate: ${displayText(edge.topology_candidate_id)}`}</Tooltip>
            </Polyline>
          );
        })}
        {pylovoComparisonEdges.map((edge) => {
          const positions = edgePositions(edge);
          if (positions.length < 2) return null;
          return (
            <Polyline key={edge.comparison_edge_id} positions={positions} pathOptions={edgeStyle(edge, null, { pylovoComparison: true })}>
              <Tooltip sticky>{`${displayText(edge.edge_role)} | PyLoVo-style street graph route prior`}</Tooltip>
              <Popup>
                <div className="space-y-1 text-xs">
                  <div className="font-semibold">PyLoVo-style comparison edge</div>
                  <div>Role: {displayText(edge.edge_role)}</div>
                  <div>Length: {formatValue(edge.length_m, 'm', 1)}</div>
                  <div>Truth: {displayText(edge.route_truth_status)}</div>
                </div>
              </Popup>
            </Polyline>
          );
        })}
        {selectedEdgeSummary.edges.map((edge) => {
          const statusRow = edgeStatus.get(edgeId(edge));
          const positions = edgePositions(edge, maps.byId);
          if (positions.length < 2) return null;
          return (
            <Polyline key={edgeId(edge)} positions={positions} pathOptions={edgeStyle(edge, statusRow)}>
              <Tooltip sticky>{`${edgeRole(edge)} | ${displayText(edge.route_truth_status)}`}</Tooltip>
              <Popup>
                <EdgeMetadata edge={edge} statusRow={statusRow} />
              </Popup>
            </Polyline>
          );
        })}
        {layers.transformerAnchor ? (topology?.nodes || [])
          .filter((node) => ['mv_anchor', 'lv_transformer_bus'].includes(node.bus_role))
          .map((node) => {
            const position = nodePosition(node);
            if (!position) return null;
            return (
              <CircleMarker
                key={node.electrical_node_id}
                center={position}
                radius={node.bus_role === 'mv_anchor' ? 7 : 5}
                pathOptions={{ color: node.bus_role === 'mv_anchor' ? '#f59e0b' : '#c084fc', fillColor: node.bus_role === 'mv_anchor' ? '#f59e0b' : '#c084fc', fillOpacity: 0.92, weight: 2 }}
              >
                <Tooltip sticky>{`${node.bus_role} | ${displayText(node.truth_status)}`}</Tooltip>
              </CircleMarker>
            );
          }) : null}
        {(topology?.assets || []).map((asset) => {
          const isPublicEv = asset.display_layer === 'public_ev_station' || asset.asset_type === 'public_ev';
          if (isPublicEv && !layers.publicEvStations) return null;
          if (!isPublicEv && !layers.loadClusters) return null;
          const { position, source } = assetPosition(asset, maps.byDemand);
          if (!position) return null;
          const active = activeEvAssets.has(String(asset.asset_id)) || activeEvAssets.has(String(asset.source_asset_id));
          return (
            <CircleMarker
              key={asset.asset_id || asset.source_asset_id || asset.demand_point_id}
              center={position}
              radius={isPublicEv ? 6 : 5}
              pathOptions={{
                color: isPublicEv ? '#bbf7d0' : '#fecdd3',
                fillColor: isPublicEv ? (active ? '#22c55e' : '#14532d') : '#fb7185',
                fillOpacity: isPublicEv ? 0.95 : 0.82,
                weight: 1.6,
              }}
            >
              <Tooltip sticky>{assetTooltip(asset, source, active)}</Tooltip>
            </CircleMarker>
          );
        })}
      </MapContainer>
      {basemapState.failed > 3 && basemapState.loaded === 0 ? (
        <div className="pointer-events-none absolute right-3 top-3 z-[500] max-w-sm rounded-md border border-[#7c2d12] bg-[#1c1208]/95 px-3 py-2 text-xs text-[#fed7aa]">
          Road basemap tiles are unavailable in this browser session; topology vectors are still drawn in WGS84 map coordinates.
        </div>
      ) : null}
      {selectedEdgeSummary.summarized ? (
        <div className="pointer-events-none absolute bottom-3 left-3 z-[500] max-w-xl rounded-md border border-[#334155] bg-[#0f172a]/95 px-3 py-2 text-xs text-[#cbd5e1]">
          Dense topology summarized: showing {selectedEdgeSummary.edges.length} of {displayableSelectedEdges.length} visible edges. Turn off "Summarize dense topology" to inspect every edge.
        </div>
      ) : null}
    </div>
  );
}

function SchematicTopologyView({ topology, chunk, layers }) {
  const project = useMemo(() => buildProjection(topology), [topology]);
  const maps = useMemo(() => buildNodeMaps(topology), [topology]);
  const busStatus = useMemo(() => {
    const map = new Map();
    (chunk?.bus_step_results || []).forEach((row) => {
      if (row.bus_ref) map.set(row.bus_ref, row.voltage_status || 'unknown');
      if (row.synthetic_bus_id) map.set(row.synthetic_bus_id, row.voltage_status || 'unknown');
    });
    return map;
  }, [chunk]);
  const edgeStatus = useMemo(() => {
    const map = new Map();
    [...(chunk?.line_step_results || []), ...(chunk?.trafo_step_results || [])].forEach((row) => {
      const id = row.line_ref || row.synthetic_cable_id || row.trafo_ref || row.synthetic_transformer_link_id;
      if (id) map.set(id, row);
    });
    return map;
  }, [chunk]);
  const displayableEdges = useMemo(() => (topology?.edges || []).filter((edge) => {
    const statusRow = edgeStatus.get(edgeId(edge));
    const showCritical = layers.selectedCriticalElement && statusRow?.is_critical_element;
    return layerAllowed(edge, layers) || showCritical;
  }), [edgeStatus, layers, topology]);
  const edgeSummary = useMemo(
    () => (layers.summarizeDenseTopology ? summarizeDenseEdges(displayableEdges, edgeStatus) : {
      edges: displayableEdges,
      summarized: false,
      hiddenCount: 0,
    }),
    [displayableEdges, edgeStatus, layers.summarizeDenseTopology],
  );

  return (
    <div className="relative">
      <svg viewBox="0 0 720 420" className="h-[420px] w-full rounded-md border border-[#334155] bg-[#020617]">
        <rect x="0" y="0" width="720" height="420" fill="#020617" />
        {edgeSummary.edges.map((edge) => {
        const statusRow = edgeStatus.get(edgeId(edge));
        const positions = edgePositions(edge, maps.byId).map((position) => project(position[0], position[1])).filter(Boolean);
        if (positions.length < 2) return null;
        const style = edgeStyle(edge, statusRow);
        const path = positions.map((point) => point.join(',')).join(' ');
        return (
          <polyline
            key={edge.electrical_edge_id}
            points={path}
            fill="none"
            stroke={style.color}
            strokeWidth={style.weight}
            strokeDasharray={style.dashArray}
            opacity={style.opacity}
          >
            <title>{[
              `edge_id: ${displayText(edge.electrical_edge_id)}`,
              `element_type: ${displayText(edge.element_type)}`,
              `topology_candidate_id: ${displayText(edge.topology_candidate_id)}`,
              `candidate_type: ${displayText(edge.candidate_type)}`,
              `source_class: ${displayText(edge.source_class)}`,
              `route_truth_status: ${displayText(edge.route_truth_status)}`,
              `electrical_truth_status: ${displayText(edge.electrical_truth_status)}`,
              `geometry_source: ${displayText(edge.geometry_source || 'schematic_endpoint_projection')}`,
              `length_km: ${displayText(edge.length_km)}`,
              `voltage level: ${edgeVoltageLevel(edge)}`,
              `cable_type_id: ${displayText(edge.cable_type_id)}`,
              `edge_role: ${edgeRole(edge)}`,
            ].join('\n')}</title>
          </polyline>
        );
      })}
        {(topology?.nodes || []).map((node) => {
        const position = nodePosition(node);
        const projected = position ? project(position[0], position[1]) : null;
        if (!projected) return null;
        const status = busStatus.get(node.electrical_node_id) || 'unknown';
        const radius = node.bus_role === 'mv_anchor' ? 6 : node.bus_role === 'lv_transformer_bus' ? 5 : 3.5;
        return (
          <circle
            key={node.electrical_node_id}
            cx={projected[0]}
            cy={projected[1]}
            r={radius}
            fill={STATUS_COLORS[status] || '#e2e8f0'}
            stroke="#020617"
            strokeWidth="1.5"
          >
            <title>{`${node.bus_role || 'bus'} | ${node.truth_status || ''}`}</title>
          </circle>
        );
      })}
      </svg>
      {edgeSummary.summarized ? (
        <div className="pointer-events-none absolute bottom-3 left-3 rounded-md border border-[#334155] bg-[#0f172a]/95 px-3 py-2 text-xs text-[#cbd5e1]">
          Dense topology summarized: showing {edgeSummary.edges.length} of {displayableEdges.length} visible edges.
        </div>
      ) : null}
    </div>
  );
}

function TopologyView({
  topology,
  alternativeTopologies,
  alternativeTopologyState,
  pylovoComparison,
  pylovoComparisonState,
  chunk,
  viewMode,
  onViewModeChange,
  layers,
  onLayerChange,
  selectedCandidateId,
  emptyReason,
}) {
  const gisAvailable = hasGisCoordinates(topology);
  const storedCableGeometry = hasStoredCableGeometry(topology);
  const boundary = useMemo(() => deriveBoundary(topology), [topology]);
  const hasPylovoComparison = Boolean(pylovoComparison?.edges?.length);
  const pylovoMetrics = pylovoComparison?.metrics || {};

  if (!topology) {
    return (
      <div className="flex h-[420px] flex-col items-center justify-center gap-2 rounded-md border border-[#334155] bg-[#0b1120] px-6 text-center text-sm text-[#94a3b8]">
        <div className="font-semibold text-[#e5edf6]">
          {selectedCandidateId ? 'Loading selected topology candidate...' : 'No topology candidate is selected.'}
        </div>
        <div>{emptyReason || 'Choose an area/lane with a dashboard-visible topology candidate.'}</div>
      </div>
    );
  }

  const setLayer = (key) => (checked) => onLayerChange({ ...layers, [key]: checked });
  const comparisonBlocked = layers.alternativeCandidates && layers.selectedCandidateOnly;
  const effectiveMode = viewMode === 'gis' && !gisAvailable ? 'schematic' : viewMode;

  return (
    <section className="rounded-md border border-[#334155]/70 bg-[#0b1120] p-4">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[#e5edf6]">
            {effectiveMode === 'gis' ? 'GIS Map View' : 'Schematic Topology View'}
          </h2>
          <p className="mt-1 text-xs text-[#94a3b8]">
            {effectiveMode === 'gis'
              ? 'Geographic WGS84 context with explicit labels for generated feeder trunks and service/PCC approximations.'
              : 'schematic layout, not geographic geometry.'}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <ModeButton active={viewMode === 'gis'} icon={MapIcon} label="GIS Map View" onClick={() => onViewModeChange('gis')} />
          <ModeButton active={viewMode === 'schematic'} icon={Network} label="Schematic Topology View" onClick={() => onViewModeChange('schematic')} />
        </div>
      </div>

      <div className="mb-3 grid gap-2 md:grid-cols-2 xl:grid-cols-5">
        <LayerToggle label="Show secondary area boundary" checked={layers.secondaryBoundary} onChange={setLayer('secondaryBoundary')} />
        <LayerToggle label="Show road prior" checked={layers.roadPrior} onChange={setLayer('roadPrior')} />
        <LayerToggle label="Show generated LV feeder trunks" checked={layers.lvFeederTrunks} onChange={setLayer('lvFeederTrunks')} />
        <LayerToggle label="Show service/PCC approximations" checked={layers.servicePcc} onChange={setLayer('servicePcc')} />
        <LayerToggle label="Show transformer anchor" checked={layers.transformerAnchor} onChange={setLayer('transformerAnchor')} />
        <LayerToggle label="Show public EV stations" checked={layers.publicEvStations} onChange={setLayer('publicEvStations')} />
        <LayerToggle label="Show load clusters" checked={layers.loadClusters} onChange={setLayer('loadClusters')} />
        <LayerToggle label="Show selected critical element" checked={layers.selectedCriticalElement} onChange={setLayer('selectedCriticalElement')} />
        <LayerToggle label="Show alternative candidates" checked={layers.alternativeCandidates} onChange={setLayer('alternativeCandidates')} />
        <LayerToggle label="Show only selected candidate" checked={layers.selectedCandidateOnly} onChange={setLayer('selectedCandidateOnly')} />
        <LayerToggle label="Show PyLoVo-style street tree" checked={layers.pylovoComparison && hasPylovoComparison} disabled={!hasPylovoComparison} onChange={setLayer('pylovoComparison')} />
        <LayerToggle label="Summarize dense topology" checked={layers.summarizeDenseTopology} onChange={setLayer('summarizeDenseTopology')} />
      </div>

      <div className="mb-3 flex flex-wrap gap-2 text-xs">
        {!gisAvailable ? (
          <span className="rounded-md border border-[#7f1d1d] bg-[#450a0a] px-3 py-2 text-[#fecaca]">
            GIS geometry unavailable for this candidate; showing schematic only.
          </span>
        ) : null}
        {gisAvailable && !storedCableGeometry ? (
          <span className="rounded-md border border-[#7c2d12] bg-[#1c1208] px-3 py-2 text-[#fed7aa]">
            Stored cable polylines unavailable; GIS Map View uses node coordinates and straight endpoint lines. Service/PCC lines are approximations.
          </span>
        ) : null}
        {boundary.source !== 'stored_secondary_area_boundary' ? (
          <span className="rounded-md border border-[#7c2d12] bg-[#1c1208] px-3 py-2 text-[#fed7aa]">
            Stored secondary area boundary unavailable; showing a generated review envelope.
          </span>
        ) : null}
        {comparisonBlocked ? (
          <span className="rounded-md border border-[#334155] bg-[#111827] px-3 py-2 text-[#cbd5e1]">
            Alternative candidates are not overlaid while selected-candidate-only is on.
          </span>
        ) : null}
        {alternativeTopologyState?.loading ? (
          <span className="inline-flex items-center gap-2 rounded-md border border-[#334155] bg-[#111827] px-3 py-2 text-[#cbd5e1]">
            <Layers size={14} /> Loading alternative comparison candidates...
          </span>
        ) : null}
        {alternativeTopologyState?.error ? (
          <span className="rounded-md border border-[#7f1d1d] bg-[#450a0a] px-3 py-2 text-[#fecaca]">{alternativeTopologyState.error}</span>
        ) : null}
        {pylovoComparisonState?.loading ? (
          <span className="inline-flex items-center gap-2 rounded-md border border-[#334155] bg-[#111827] px-3 py-2 text-[#cbd5e1]">
            <Layers size={14} /> Loading PyLoVo-style street-tree comparison...
          </span>
        ) : null}
        {hasPylovoComparison ? (
          <span className="rounded-md border border-[#115e59] bg-[#042f2e] px-3 py-2 text-[#99f6e4]">
            PyLoVo-style overlay loaded: RNM chords {formatValue(pylovoMetrics.rnm_lite_endpoint_chord_crossing_count, '', 0)} crossings; street tree {formatValue(pylovoMetrics.pylovo_street_tree_edge_count, '', 0)} road edges.
          </span>
        ) : (
          <span className="rounded-md border border-[#334155] bg-[#111827] px-3 py-2 text-[#94a3b8]">
            No PyLoVo-style comparison payload for this candidate.
          </span>
        )}
        <span className="inline-flex items-center gap-2 rounded-md border border-[#334155] bg-[#111827] px-3 py-2 text-[#cbd5e1]">
          {layers.servicePcc ? <Eye size={14} /> : <EyeOff size={14} />}
          Service/PCC approximations are {layers.servicePcc ? 'visible at low opacity' : 'hidden by default'}
        </span>
      </div>

      {effectiveMode === 'gis' ? (
        <TopologyMapView
          topology={topology}
          alternativeTopologies={alternativeTopologies}
          pylovoComparison={pylovoComparison}
          chunk={chunk}
          layers={layers}
          selectedCandidateId={selectedCandidateId}
        />
      ) : (
        <SchematicTopologyView topology={topology} chunk={chunk} layers={layers} />
      )}

      <div className="mt-3">
        <TopologyLegend />
      </div>
    </section>
  );
}

function TimestepScrubber({ stepOptions, currentStep, onStepChange }) {
  if (!stepOptions.length) {
    return <div className="text-xs text-[#64748b]">No timestep series for this topology-only view.</div>;
  }
  if (stepOptions.length === 1) {
    return <div className="text-xs text-[#94a3b8]">Step {stepOptions[0].value}</div>;
  }
  const selectedIndex = Math.max(0, stepOptions.findIndex((option) => Number(option.value) === Number(currentStep)));
  return (
    <div className="flex min-w-[260px] flex-col gap-1">
      <div className="flex items-center justify-between text-xs text-[#94a3b8]">
        <span>Step {currentStep}</span>
        <span>{selectedIndex + 1} / {stepOptions.length}</span>
      </div>
      <input
        type="range"
        min="0"
        max={stepOptions.length - 1}
        value={selectedIndex}
        onChange={(event) => onStepChange(Number(stepOptions[Number(event.target.value)]?.value || 0))}
        className="h-2 w-full accent-[#38bdf8]"
      />
    </div>
  );
}

function ScenarioCharts({ scenarioSummary, currentStep, stepOptions, onStepChange }) {
  const timeSeries = scenarioSummary?.time_series || {};
  return (
    <section className="rounded-md border border-[#334155]/70 bg-[#0f172a] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-sm font-semibold text-[#e5edf6]">Scenario Timeline</h3>
        <TimestepScrubber stepOptions={stepOptions} currentStep={currentStep} onStepChange={onStepChange} />
      </div>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        <MiniSeries label="Total load" series={timeSeries.total_load} valueKey="total_incremental_kw" color="#38bdf8" />
        <MiniSeries label="Public EV load" series={timeSeries.public_ev_load} valueKey="public_ev_kw" color="#22c55e" />
        <MiniSeries label="Max line loading" series={timeSeries.max_line_loading} valueKey="loading_percent" color="#facc15" />
        <MiniSeries label="Max transformer loading" series={timeSeries.max_transformer_loading} valueKey="loading_percent" color="#c084fc" />
        <MiniSeries label="Minimum voltage" series={timeSeries.min_voltage} valueKey="v_min_pu" color="#60a5fa" />
        <div className="rounded-md border border-[#334155]/70 bg-[#111827] p-3 text-xs text-[#cbd5e1]">
          <div className="font-semibold text-[#e5edf6]">Violation markers</div>
          <div className="mt-2 max-h-16 overflow-auto">
            {(timeSeries.violation_markers || []).length
              ? timeSeries.violation_markers.map((marker) => `step ${marker.step}`).join(', ')
              : 'none'}
          </div>
        </div>
      </div>
    </section>
  );
}

function buildSelectedAssetScope(asset, chunk, currentStep) {
  if (!asset) {
    return {
      active: false,
      current: null,
      peak: null,
      mean: null,
      reason: 'unavailable',
      series: [],
    };
  }
  const ids = new Set([
    asset.asset_id,
    asset.source_asset_id,
    asset.demand_point_id,
  ].filter(Boolean).map(String));
  const rows = (chunk?.nodal_injections || []).filter((row) => ids.has(String(row.asset_id)));
  if (!rows.length) {
    return {
      active: false,
      current: null,
      peak: null,
      mean: null,
      reason: 'not active in selected scenario or outside loaded timestep chunk',
      series: [],
    };
  }
  const series = rows.map((row) => ({
    step: row.step,
    p_kw: finite(row.active_power_kw),
    component: row.component,
  }));
  const currentRows = rows.filter((row) => Number(row.step) === Number(currentStep));
  const current = currentRows.reduce((total, row) => total + (finite(row.active_power_kw) ?? 0), 0);
  const values = series.map((row) => row.p_kw).filter((value) => value !== null);
  const mean = values.length ? values.reduce((total, value) => total + value, 0) / values.length : null;
  return {
    active: true,
    current,
    peak: values.length ? Math.max(...values) : null,
    mean,
    reason: null,
    series,
  };
}

function Phase39RehearsalExplorer() {
  const [startup, setStartup] = useState({ manifest: null, areaIndex: [], loading: true, error: null });
  const [selectedAreaId, setSelectedAreaId] = useState('');
  const [lane, setLane] = useState('production');
  const [candidateType, setCandidateType] = useState('all');
  const [selectedCandidateId, setSelectedCandidateId] = useState('');
  const [scenarioFamily, setScenarioFamily] = useState('');
  const [selectedScenarioId, setSelectedScenarioId] = useState('');
  const [currentStep, setCurrentStep] = useState(0);
  const [selectedAssetId, setSelectedAssetId] = useState('');
  const [topologyViewMode, setTopologyViewMode] = useState('gis');
  const [layerVisibility, setLayerVisibility] = useState(DEFAULT_LAYER_VISIBILITY);
  const [alternativeTopologyState, setAlternativeTopologyState] = useState({ data: [], loading: false, error: null });

  useEffect(() => {
    let cancelled = false;
    loadPhase39Startup()
      .then((data) => {
        if (cancelled) return;
        setStartup({ ...data, loading: false, error: null });
        const firstArea = data.areaIndex.find((area) => area.production_lane_available && Number(area.public_ev_count || 0) > 0)
          || data.areaIndex.find((area) => area.production_lane_available)
          || data.areaIndex[0];
        setSelectedAreaId(firstArea?.secondary_area_id || '');
      })
      .catch((error) => {
        if (!cancelled) setStartup({ manifest: null, areaIndex: [], loading: false, error: error.message });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selectedAreaRow = useMemo(
    () => startup.areaIndex.find((area) => area.secondary_area_id === selectedAreaId) || null,
    [selectedAreaId, startup.areaIndex],
  );
  const areaState = useJsonLoad(loadPhase39Area, selectedAreaRow);
  const areaSummary = areaState.data;

  const laneCandidateCounts = useMemo(() => {
    const counts = { production: 0, stress_reinforcement: 0 };
    (areaSummary?.candidates || []).forEach((candidate) => {
      LANE_OPTIONS.forEach((option) => {
        if (candidateSelectableForLane(candidate, option.value)) counts[option.value] += 1;
      });
    });
    return counts;
  }, [areaSummary]);

  const fallbackLane = useMemo(
    () => LANE_OPTIONS.find((option) => laneCandidateCounts[option.value] > 0)?.value || lane,
    [lane, laneCandidateCounts],
  );
  const activeLane = laneCandidateCounts[lane] > 0 ? lane : fallbackLane;

  const candidateTypeOptions = useMemo(() => {
    const types = new Set((areaSummary?.candidates || [])
      .filter((candidate) => candidateSelectableForLane(candidate, activeLane))
      .map((candidate) => candidate.candidate_type)
      .filter(Boolean));
    return [{ value: 'all', label: 'All candidate types' }, ...Array.from(types).sort().map((type) => ({ value: type, label: type }))];
  }, [activeLane, areaSummary]);

  const filteredCandidates = useMemo(() => {
    return (areaSummary?.candidates || []).filter((candidate) => {
      if (!candidateSelectableForLane(candidate, activeLane)) return false;
      if (candidateType !== 'all' && candidate.candidate_type !== candidateType) return false;
      return true;
    });
  }, [activeLane, areaSummary, candidateType]);

  useEffect(() => {
    if (!candidateTypeOptions.some((option) => option.value === candidateType)) {
      setCandidateType('all');
    }
  }, [candidateType, candidateTypeOptions]);

  useEffect(() => {
    if (!filteredCandidates.length) {
      setSelectedCandidateId('');
      return;
    }
    if (!filteredCandidates.some((candidate) => candidate.topology_candidate_id === selectedCandidateId)) {
      setSelectedCandidateId(filteredCandidates[0].topology_candidate_id);
    }
  }, [filteredCandidates, selectedCandidateId]);

  const selectedCandidate = useMemo(
    () => filteredCandidates.find((candidate) => candidate.topology_candidate_id === selectedCandidateId) || null,
    [filteredCandidates, selectedCandidateId],
  );
  const topologyState = useJsonLoad(loadPhase39CandidateTopology, selectedCandidate);
  const pylovoComparisonState = useJsonLoad(loadPhase39PylovoComparison, selectedCandidate);

  useEffect(() => {
    let cancelled = false;
    const comparisonCandidates = filteredCandidates
      .filter((candidate) => candidate.topology_candidate_id !== selectedCandidateId)
      .slice(0, 8);
    const shouldLoadAlternatives = layerVisibility.alternativeCandidates
      && !layerVisibility.selectedCandidateOnly
      && comparisonCandidates.length > 0;
    if (!shouldLoadAlternatives) {
      setAlternativeTopologyState({ data: [], loading: false, error: null });
      return undefined;
    }
    setAlternativeTopologyState((current) => ({ ...current, loading: true, error: null }));
    Promise.all(comparisonCandidates.map((candidate) => loadPhase39CandidateTopology(candidate)))
      .then((data) => {
        if (!cancelled) setAlternativeTopologyState({ data, loading: false, error: null });
      })
      .catch((error) => {
        if (!cancelled) setAlternativeTopologyState({ data: [], loading: false, error: error.message });
      });
    return () => {
      cancelled = true;
    };
  }, [filteredCandidates, layerVisibility.alternativeCandidates, layerVisibility.selectedCandidateOnly, selectedCandidateId]);

  const scenarioFamilyOptions = useMemo(() => {
    const families = new Set((areaSummary?.scenarios || [])
      .filter((scenario) => scenario.topology_candidate_id === selectedCandidateId)
      .map((scenario) => scenario.scenario_family)
      .filter(Boolean));
    return Array.from(families).sort().map((family) => ({ value: family, label: family }));
  }, [areaSummary, selectedCandidateId]);

  useEffect(() => {
    if (!scenarioFamilyOptions.length) {
      setScenarioFamily('');
      return;
    }
    if (!scenarioFamilyOptions.some((option) => option.value === scenarioFamily)) {
      setScenarioFamily(scenarioFamilyOptions[0].value);
    }
  }, [scenarioFamily, scenarioFamilyOptions]);

  const filteredScenarios = useMemo(() => {
    return (areaSummary?.scenarios || []).filter((scenario) => (
      scenario.topology_candidate_id === selectedCandidateId
      && (!scenarioFamily || scenario.scenario_family === scenarioFamily)
    ));
  }, [areaSummary, scenarioFamily, selectedCandidateId]);

  useEffect(() => {
    if (!filteredScenarios.length) {
      setSelectedScenarioId('');
      return;
    }
    if (!filteredScenarios.some((scenario) => scenario.scenario_id === selectedScenarioId)) {
      setSelectedScenarioId(filteredScenarios[0].scenario_id);
    }
  }, [filteredScenarios, selectedScenarioId]);

  const selectedScenario = useMemo(
    () => filteredScenarios.find((scenario) => scenario.scenario_id === selectedScenarioId) || null,
    [filteredScenarios, selectedScenarioId],
  );
  const scenarioState = useJsonLoad(loadPhase39ScenarioSummary, selectedScenario);
  const timestepIndexState = useJsonLoad(loadPhase39ScenarioTimestepIndex, selectedScenario);

  useEffect(() => {
    const firstChunk = timestepIndexState.data?.[0];
    if (firstChunk) setCurrentStep(firstChunk.step_start || 0);
  }, [selectedScenarioId, timestepIndexState.data]);

  const activeChunkRef = useMemo(() => {
    const chunks = timestepIndexState.data || [];
    return chunks.find((chunk) => Number(currentStep) >= Number(chunk.step_start) && Number(currentStep) <= Number(chunk.step_end))
      || chunks[0]
      || null;
  }, [currentStep, timestepIndexState.data]);
  const chunkState = useJsonLoad(loadPhase39TimestepChunk, activeChunkRef);

  const assetOptions = useMemo(() => {
    return (areaSummary?.assets || []).map((asset) => ({
      value: asset.asset_id || asset.source_asset_id,
      label: `${asset.asset_type || asset.load_class || 'asset'} | ${compactId(asset.asset_id || asset.source_asset_id)}`,
    }));
  }, [areaSummary]);

  useEffect(() => {
    if (!assetOptions.length) {
      setSelectedAssetId('');
      return;
    }
    if (!assetOptions.some((option) => option.value === selectedAssetId)) {
      setSelectedAssetId(assetOptions[0].value);
    }
  }, [assetOptions, selectedAssetId]);

  const selectedAssetSummary = useMemo(
    () => (areaSummary?.assets || []).find((asset) => (asset.asset_id || asset.source_asset_id) === selectedAssetId) || null,
    [areaSummary, selectedAssetId],
  );
  const assetState = useJsonLoad(loadPhase39AssetDetail, selectedAssetSummary);
  const selectedAssetScope = useMemo(
    () => buildSelectedAssetScope(assetState.data || selectedAssetSummary, chunkState.data, currentStep),
    [assetState.data, chunkState.data, currentStep, selectedAssetSummary],
  );

  const scenarioSummary = scenarioState.data;
  const timeSeries = scenarioSummary?.time_series || {};
  const currentOverallTier = pickSeriesValue(timeSeries.violation_markers, currentStep, 'overall_tier') || scenarioSummary?.scenario?.overall_tier || 'safe';
  const healthState = useMemo(() => ({
    label: currentOverallTier === 'violation' ? 'Screening violation' : 'Pilot review',
    accent: STATUS_COLORS[currentOverallTier] || '#60a5fa',
    depotName: 'Phase 3.9 rehearsal',
    scenarioId: selectedScenarioId || 'No scenario selected',
    networkId: selectedCandidateId || 'No candidate selected',
    bundleLabel: 'Phase 3.9 / Phase 4',
  }), [currentOverallTier, selectedCandidateId, selectedScenarioId]);

  const stepOptions = useMemo(() => {
    const chunks = timestepIndexState.data || [];
    const options = [];
    chunks.forEach((chunk) => {
      for (let step = Number(chunk.step_start); step <= Number(chunk.step_end); step += 1) {
        options.push({ value: String(step), label: `Step ${step}` });
      }
    });
    return options;
  }, [timestepIndexState.data]);

  const topologyEmptyReason = useMemo(() => {
    if (areaState.loading) return 'Loading selected secondary area candidates.';
    if (!areaSummary) return 'The selected secondary area has not loaded yet.';
    if (!laneCandidateCounts.production && !laneCandidateCounts.stress_reinforcement) {
      return 'This area has no dashboard-visible Phase 3.9 topology candidate.';
    }
    if (!laneCandidateCounts[activeLane]) {
      return `${laneLabel(activeLane)} has no dashboard-visible topology for this area. Available lane: ${
        LANE_OPTIONS.filter((option) => laneCandidateCounts[option.value] > 0).map((option) => option.label).join(', ') || 'none'
      }.`;
    }
    if (!filteredCandidates.length) {
      return `${laneLabel(activeLane)} has candidates, but none match candidate type "${candidateType}".`;
    }
    return 'The selected topology payload is still loading.';
  }, [activeLane, areaState.loading, areaSummary, candidateType, filteredCandidates.length, laneCandidateCounts]);

  const noScenarioLabel = selectedCandidate
    ? 'No Phase 4 scenario for selected topology'
    : 'Select topology first';

  if (startup.loading) {
    return (
      <Layout activeTab="phase39-rehearsal" healthState={healthState}>
        <div className="flex h-72 items-center justify-center text-[#94a3b8]">Loading Phase 3.9 rehearsal manifest and area index...</div>
      </Layout>
    );
  }

  if (startup.error) {
    return (
      <Layout activeTab="phase39-rehearsal" healthState={healthState}>
        <div className="rounded-md border border-[#7f1d1d] bg-[#450a0a] p-6 text-[#fecaca]">{startup.error}</div>
      </Layout>
    );
  }

  const manifest = startup.manifest || {};
  const metadata = scenarioSummary?.metadata || {};

  return (
    <Layout activeTab="phase39-rehearsal" healthState={healthState}>
      <div className="flex flex-col gap-5">
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold text-[#f8fafc]">Phase 3.9 Rehearsal Twin</h1>
            <p className="mt-1 max-w-4xl text-sm text-[#94a3b8]">
              {manifest.area_count?.toLocaleString()} secondary areas, {manifest.scenario_count?.toLocaleString()} Phase 4 scenarios, lazy-loaded by selected scope.
            </p>
          </div>
          <div className="rounded-md border border-[#334155] bg-[#111827] px-4 py-3 text-xs text-[#cbd5e1]">
            <div>Startup files: {(manifest.startup_files || []).join(', ')}</div>
            <div>Full details: loaded only after selection</div>
          </div>
        </header>

        <section className="rounded-md border border-[#7c2d12]/70 bg-[#1c1208] p-4">
          <div className="flex flex-wrap gap-2">
            {(manifest.caveats || CAVEAT_TEXT).map((caveat) => (
              <span key={caveat} className="rounded-md border border-[#f59e0b]/30 bg-[#451a03] px-2 py-1 text-xs text-[#fed7aa]">
                {caveat}
              </span>
            ))}
          </div>
        </section>

        <section className="grid gap-3 rounded-md border border-[#334155]/70 bg-[#0f172a] p-4 lg:grid-cols-4 xl:grid-cols-7">
          <SelectControl
            label="Secondary area"
            value={selectedAreaId}
            onChange={setSelectedAreaId}
            options={startup.areaIndex.map((area) => ({
              value: area.secondary_area_id,
              label: `${area.secondary_site_id || compactId(area.secondary_area_id)} | EV ${area.public_ev_count || 0}`,
            }))}
          />
          <SelectControl label="Lane" value={activeLane} onChange={setLane} options={LANE_OPTIONS} />
          <SelectControl label="Candidate type" value={candidateType} onChange={setCandidateType} options={candidateTypeOptions} />
          <SelectControl
            label="Topology candidate"
            value={selectedCandidateId}
            onChange={setSelectedCandidateId}
            disabled={!filteredCandidates.length}
            options={filteredCandidates.length
              ? filteredCandidates.map((candidate) => ({
                value: candidate.topology_candidate_id,
                label: `${candidate.candidate_type} | ${candidate.candidate_status}`,
              }))
              : [{ value: '', label: `No ${laneLabel(activeLane)} topology candidate` }]}
          />
          <SelectControl
            label="Scenario family"
            value={scenarioFamily}
            onChange={setScenarioFamily}
            disabled={!scenarioFamilyOptions.length}
            options={scenarioFamilyOptions.length ? scenarioFamilyOptions : [{ value: '', label: noScenarioLabel }]}
          />
          <SelectControl
            label="Scenario id"
            value={selectedScenarioId}
            onChange={setSelectedScenarioId}
            disabled={!filteredScenarios.length}
            options={filteredScenarios.length
              ? filteredScenarios.map((scenario) => ({ value: scenario.scenario_id, label: compactId(scenario.scenario_id) }))
              : [{ value: '', label: noScenarioLabel }]}
          />
          <SelectControl
            label="Timestep"
            value={String(currentStep)}
            onChange={(value) => setCurrentStep(Number(value))}
            disabled={!stepOptions.length}
            options={stepOptions.length ? stepOptions : [{ value: '0', label: selectedCandidate ? 'No timestep series' : 'Select topology first' }]}
          />
          <SelectControl
            label="Asset / EV station"
            value={selectedAssetId}
            onChange={setSelectedAssetId}
            disabled={!assetOptions.length}
            options={assetOptions.length ? assetOptions : [{ value: '', label: 'No asset' }]}
          />
          <div className="rounded-md border border-[#334155] bg-[#111827] px-3 py-2 xl:col-span-3">
            <div className="mb-1 text-xs text-[#9aa8bd]">Timestep scrubber</div>
            <TimestepScrubber stepOptions={stepOptions} currentStep={currentStep} onStepChange={setCurrentStep} />
          </div>
        </section>

        {areaState.error || topologyState.error || scenarioState.error || timestepIndexState.error || chunkState.error || assetState.error ? (
          <section className="rounded-md border border-[#7f1d1d] bg-[#450a0a] p-4 text-sm text-[#fecaca]">
            {[areaState.error, topologyState.error, scenarioState.error, timestepIndexState.error, chunkState.error, assetState.error].filter(Boolean).join(' | ')}
          </section>
        ) : null}

        {selectedCandidate && !filteredScenarios.length ? (
          <section className="rounded-md border border-[#7c2d12] bg-[#1c1208] p-4 text-sm text-[#fed7aa]">
            Topology-only view: this selected candidate has no Phase 4 scenario/timestep payload, so the map still shows topology but scenario charts and stress metrics remain unavailable.
          </section>
        ) : null}

        <div className="grid gap-4 lg:grid-cols-4">
          <MetricTile label="Selected area EV count" value={formatValue(selectedAreaRow?.public_ev_count, '', 0)} subtext={selectedAreaRow?.selected_scope_bucket} />
          <MetricTile label="Candidate QA" value={selectedCandidate?.qa_pass ? 'qa_pass' : 'unavailable'} subtext={selectedCandidate?.candidate_status} tone={selectedCandidate?.qa_pass ? 'good' : 'warn'} />
          <MetricTile label="Current public EV load" value={formatValue(pickSeriesValue(timeSeries.public_ev_load, currentStep, 'public_ev_kw'), 'kW', 1)} subtext={scenarioFamily || 'topology-only: no Phase 4 scenario'} />
          <MetricTile
            label="Current max loading"
            value={formatValue(pickSeriesValue(timeSeries.max_line_loading, currentStep, 'loading_percent'), '%', 1)}
            subtext={`Peak ${formatValue(seriesMax(timeSeries.max_line_loading, 'loading_percent'), '%', 1)}`}
            tone={currentOverallTier === 'violation' ? 'bad' : 'neutral'}
          />
        </div>

        <TopologyView
          topology={topologyState.data}
          alternativeTopologies={alternativeTopologyState.data}
          alternativeTopologyState={alternativeTopologyState}
          pylovoComparison={pylovoComparisonState.data}
          pylovoComparisonState={pylovoComparisonState}
          chunk={chunkState.data}
          viewMode={topologyViewMode}
          onViewModeChange={setTopologyViewMode}
          layers={layerVisibility}
          onLayerChange={setLayerVisibility}
          selectedCandidateId={selectedCandidateId}
          emptyReason={topologyEmptyReason}
        />

        <ScenarioCharts scenarioSummary={scenarioSummary} currentStep={currentStep} stepOptions={stepOptions} onStepChange={setCurrentStep} />

        <div className="grid gap-4 xl:grid-cols-4">
          <ScopePanel title="Selected Asset">
            <div className="space-y-2 text-sm text-[#cbd5e1]">
              <div>{compactId(selectedAssetId) || 'No asset selected'}</div>
              <div className="text-xs text-[#94a3b8]">{assetState.data?.truth_status || selectedAssetSummary?.truth_status || 'unavailable'}</div>
              <MetricTile label="Current P" value={formatValue(selectedAssetScope.current, 'kW', 2)} subtext={selectedAssetScope.reason || 'computed from loaded timestep chunk'} />
              <MetricTile label="Peak P" value={formatValue(selectedAssetScope.peak, 'kW', 2)} subtext="Unavailable is never rendered as zero" />
            </div>
          </ScopePanel>

          <ScopePanel title="Selected Local Network">
            <div className="space-y-2 text-sm text-[#cbd5e1]">
              <MetricTile label="Incident line headroom" value="unavailable" subtext={scenarioSummary?.selected_local_network?.no_data_reason || 'selected asset incident mapping unavailable'} />
              <MetricTile label="Parent transformer" value="unavailable" subtext="Not substituted with scenario-global values" />
            </div>
          </ScopePanel>

          <ScopePanel title="Selected Secondary Area">
            <div className="space-y-2 text-sm text-[#cbd5e1]">
              <MetricTile label="Area total load" value={formatValue(pickSeriesValue(timeSeries.total_load, currentStep, 'total_incremental_kw'), 'kW', 1)} />
              <MetricTile label="Area min voltage" value={formatValue(pickSeriesValue(timeSeries.min_voltage, currentStep, 'v_min_pu'), 'pu', 3)} subtext={`Minimum ${formatValue(seriesMin(timeSeries.min_voltage, 'v_min_pu'), 'pu', 3)}`} />
            </div>
          </ScopePanel>

          <ScopePanel title="Scenario Global">
            <div className="space-y-2 text-sm text-[#cbd5e1]">
              <MetricTile label="Global critical element" value={compactId(scenarioSummary?.scenario_global?.global_critical_element_id)} subtext={scenarioSummary?.scenario_global?.global_critical_element_type || 'unavailable'} />
              <MetricTile label="Global headroom" value={formatValue(pickSeriesValue(scenarioSummary?.scenario_global?.global_headroom_series, currentStep, 'headroom_percent'), '%', 1)} subtext="Scenario-global scope" />
            </div>
          </ScopePanel>
        </div>

        <section className="rounded-md border border-[#334155]/70 bg-[#0f172a] p-4">
          <h3 className="text-sm font-semibold text-[#e5edf6]">Critical Element Attribution</h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-xs text-[#cbd5e1]">
              <thead className="text-[#94a3b8]">
                <tr>
                  <th className="py-2 pr-3">Step</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Element</th>
                  <th className="py-2 pr-3">Source class</th>
                  <th className="py-2 pr-3">Layer</th>
                  <th className="py-2 pr-3">Installation</th>
                  <th className="py-2 pr-3">Label</th>
                </tr>
              </thead>
              <tbody>
                {(scenarioSummary?.critical_elements || []).slice(0, 8).map((element, index) => (
                  <tr key={`${element.critical_element_id}-${index}`} className="border-t border-[#334155]/50">
                    <td className="py-2 pr-3">{element.critical_step ?? 'unavailable'}</td>
                    <td className="py-2 pr-3">{element.critical_element_type || 'unavailable'}</td>
                    <td className="py-2 pr-3">{compactId(element.critical_element_id)}</td>
                    <td className="py-2 pr-3">{element.critical_element_source_class || 'unavailable'}</td>
                    <td className="py-2 pr-3">{element.critical_element_voltage_layer || 'unavailable'}</td>
                    <td className="py-2 pr-3">{element.critical_element_installation_type || 'unavailable'}</td>
                    <td className="py-2 pr-3">{metadata.screening_label_not_operational_approval ? 'Screening label, not operational approval.' : 'unavailable'}</td>
                  </tr>
                ))}
                {!(scenarioSummary?.critical_elements || []).length ? (
                  <tr>
                    <td colSpan="7" className="py-3 text-[#64748b]">No critical element in the selected scenario summary.</td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </Layout>
  );
}

export default Phase39RehearsalExplorer;
