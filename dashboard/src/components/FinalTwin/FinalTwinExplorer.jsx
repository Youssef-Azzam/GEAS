import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { CircleMarker, MapContainer, Polygon, Polyline, Popup, TileLayer, Tooltip, useMap, useMapEvents } from 'react-leaflet';
import { Activity, Copy, Database, Search, Server, ShieldCheck, Terminal, X, Zap } from 'lucide-react';
import 'leaflet/dist/leaflet.css';

import Layout from '../Layout/Layout';
import TimeSlider from '../Controls/TimeSlider';
import { useAuth } from '../../context/AuthContext';
import {
  createWhatIfSimulationJob,
  getFinalTwinApiBaseUrl,
  getFinalTwinBundleInfo,
  getFinalTwinBundleKey,
  getVisibleFinalTwinBundles,
  loadFinalTwinAreaDetailForBundle,
  loadFinalTwinAdvisoryContextForBundle,
  loadFinalTwinObjectDetailForBundle,
  loadFinalTwinOpfStatus,
  loadFinalTwinRegion,
  loadFinalTwinRegionScenarioCoverage,
  loadFinalTwinScenarioOpfEvidence,
  loadFinalTwinScenarioCoverage,
  loadFinalTwinScenarioLoadForBundle,
  loadFinalTwinStartup,
  loadFinalTwinStationSessionsForBundle,
  loadWhatIfSimulationJob,
  resolveFinalTwinScenarioId,
  resolveFinalTwinScenarioWithSupport,
  setFinalTwinBundleKey,
} from '../../data/loadFinalTwin';
import {
  buildSelectedStationAdvisoryProposal,
  buildEvCompanyScheduleRequest,
  evaluateEvCompanySchedule,
  evaluateFixtureResponse,
  evaluateSelectedStationProposal,
  fixtureByKind,
  getAdvisoryApiBaseUrl,
  makeProposalFromFixture,
  restorePersistedAdvisory,
} from '../../data/advisoryApi';
import {
  cancelFallbackJob,
  fallbackJobTerminal,
  loadFallbackJob,
  loadScenarioOpfOverlay,
} from '../../data/opfOverlayApi';
import {
  buildEvsideRecommendationRequest,
  loadEvsideRecommendation,
  portableEvsideFallback,
} from '../../data/evsideApi';
import {
  compactLabel as registryCompactLabel,
  fieldLabelFor as registryFieldLabelFor,
  formatDisplayId,
  formatFieldValue,
  isFieldVisibleForRole,
  roleCanSeeRaw,
} from './fieldRegistry';
import DataSourceChip from './DataSourceChip';
import AdvisoryLifecycleTimeline from './AdvisoryLifecycleTimeline';
import FullCycleDemoPanel from './FullCycleDemoPanel';
import OpfOverlayPanel from './OpfOverlayPanel';
import EVRecommendationPanel from './EVRecommendationPanel';
import {
  demoPresetConfig,
  demoPresetDisplayLabel,
  normalizedDemoValue,
} from './DemoPresetResolver';
import DetailTabs, { EV_STATION_TABS, GENERAL_OBJECT_TABS } from './ObjectWorkspace/DetailTabs';
import RoleCommandBar from './RoleCommandBar';
import RoleInsightStrip, { RoleInsightCard } from './RoleInsightStrip';
import ScenarioTruthChip from './ScenarioTruthChip';
import SpotlightCard from './SpotlightCard';
import StakeholderProofCards from './StakeholderProofCards';
import { statusChipMeta, statusPalette } from './dataTruth';
import { compareScenariosByTruth, scenarioTruthFor, scenarioTruthOptionLabel } from './scenarioTruth';
import {
  ROLE_MODE_STORAGE_KEY,
  ROLE_MODES,
  ROLE_WORKSPACES,
  WORKSPACE_CATALOG,
} from './roleConfig';

const TILE_LAYERS = {
  dark: {
    url: 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
  },
  roads: {
    url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  },
};

const COLORS = {
  buses: '#bdf4ff',
  rootBus: '#f8fafc',
  branchBus: '#facc15',
  endpointBus: '#7dd3fc',
  pccBus: '#86efac',
  cables: '#38bdf8',
  serviceCable: '#86efac',
  fallbackCable: '#ef4444',
  transformer: '#a78bfa',
  depot: '#ef4444',
  public: '#22c55e',
  load: '#fb7185',
  loadHalo: '#f97316',
  violation: '#ef4444',
  near: '#eab308',
  safe: '#22c55e',
  unknown: '#94a3b8',
};

const DEFAULT_LAYERS = {
  regionFootprints: true,
  buses: false,
  syntheticCables: true,
  transformers: true,
  depots: true,
  publicStations: true,
  loads: true,
  scenarioStress: true,
  validation: true,
  gnn: false,
};

const LAYER_PRESETS = {
  planning: {
    regionFootprints: true,
    buses: false,
    syntheticCables: true,
    transformers: true,
    depots: true,
    publicStations: true,
    loads: true,
    scenarioStress: true,
    validation: true,
    gnn: false,
  },
  electrical: {
    regionFootprints: false,
    buses: true,
    syntheticCables: true,
    transformers: true,
    depots: true,
    publicStations: true,
    loads: false,
    scenarioStress: true,
    validation: false,
    gnn: false,
  },
  demand: {
    regionFootprints: true,
    buses: false,
    syntheticCables: false,
    transformers: false,
    depots: true,
    publicStations: true,
    loads: true,
    scenarioStress: true,
    validation: false,
    gnn: false,
  },
};

function layersForViewScope(scope) {
  if (scope === 'evArea') return LAYER_PRESETS.demand;
  if (scope === 'engineering') return LAYER_PRESETS.electrical;
  return LAYER_PRESETS.planning;
}

function BoundsWatcher({ regionIndex, selectedRegionKey, onVisibleRegions, onZoomChange }) {
  const emitVisible = useCallback((map) => {
    const bounds = map.getBounds();
    const zoom = map.getZoom();
    onZoomChange?.(zoom);
    const visible = regionIndex
      .filter((region) => {
        if (region.region_key === selectedRegionKey) return true;
        if (zoom < 11) return false;
        const lat = Number(region.latitude);
        const lon = Number(region.longitude);
        return Number.isFinite(lat) && Number.isFinite(lon) && bounds.contains([lat, lon]);
      })
      .sort((a, b) => Number(b.cable_count || 0) - Number(a.cable_count || 0))
      .slice(0, zoom >= 14 ? 12 : zoom >= 12 ? 6 : 0)
      .map((region) => region.region_key);
    onVisibleRegions(visible);
  }, [onVisibleRegions, onZoomChange, regionIndex, selectedRegionKey]);

  const map = useMapEvents({
    moveend: () => emitVisible(map),
    zoomend: () => emitVisible(map),
  });

  useEffect(() => {
    emitVisible(map);
  }, [emitVisible, map]);

  return null;
}

function FlyToSelectedRegion({ region }) {
  const map = useMap();

  useEffect(() => {
    if (!region) return;
    const lat = Number(region.latitude);
    const lon = Number(region.longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    const targetZoom = Number(region.asset_count || 0) > 300 ? 14 : 13;
    map.flyTo([lat, lon], Math.max(map.getZoom(), targetZoom), {
      animate: true,
      duration: 0.8,
    });
  }, [map, region]);

  return null;
}

function Toggle({ active, children, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-xl border px-3 py-2 text-[10px] font-bold uppercase tracking-[0.14em] ${
        active
          ? 'border-[#bdf4ff]/50 bg-[#bdf4ff]/15 text-[#eaffff]'
          : 'border-[#424655]/30 bg-[#151a22] text-[#7f8aa3]'
      }`}
    >
      {children}
    </button>
  );
}

function SegmentedButton({ active, children, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-lg px-3 py-2 text-[10px] font-black uppercase tracking-[0.16em] transition-all ${
        active
          ? 'bg-[#bdf4ff] text-[#071018] shadow-[0_0_24px_rgba(189,244,255,0.18)]'
          : 'border border-[#424655]/35 bg-[#151a22] text-[#93a3bd] hover:text-[#eaffff]'
      }`}
    >
      {children}
    </button>
  );
}

function number(value, digits = 0) {
  if (value === null || value === undefined || value === '') return 'n/a';
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return 'n/a';
  return parsed.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function lpnNumericSuffix(value) {
  const match = String(value || '').match(/LPN[-_]S0*(\d+)/i);
  if (!match) return Number.POSITIVE_INFINITY;
  const parsed = Number(match[1]);
  return Number.isFinite(parsed) ? parsed : Number.POSITIVE_INFINITY;
}

function compactRegionCode(value) {
  const match = String(value || '').match(/LPN[-_]S0*(\d+)/i);
  if (!match) return formatDisplayId(value, 'area');
  const parsed = Number(match[1]);
  const suffix = Number.isFinite(parsed)
    ? String(parsed).padStart(6, '0')
    : match[1].slice(-6).padStart(6, '0');
  return `LPN-S${suffix}`;
}

function regionDisplayCode(region) {
  return compactRegionCode(region?.ukpn_region_id || region?.region_key || region?.secondary_area_id);
}

function compareRegionsByDisplayCode(a, b) {
  const labelCompare = regionDisplayCode(a).localeCompare(regionDisplayCode(b), undefined, {
    numeric: true,
    sensitivity: 'base',
  });
  if (labelCompare) return labelCompare;
  return lpnNumericSuffix(a?.ukpn_region_id || a?.region_key) - lpnNumericSuffix(b?.ukpn_region_id || b?.region_key);
}

function finiteNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function coalesceFinite(...values) {
  for (const value of values) {
    const parsed = finiteNumber(value);
    if (parsed !== null) return parsed;
  }
  return null;
}

function valueWithUnit(value, digits, unit) {
  const rendered = number(value, digits);
  return rendered === 'n/a' ? 'n/a' : `${rendered} ${unit}`;
}

function hasDisplayValue(value) {
  if (value === null || value === undefined) return false;
  const text = String(value).trim();
  return Boolean(text) && !['n/a', 'na', 'none', 'nan', 'null', 'unknown', '<na>'].includes(text.toLowerCase());
}

function firstDisplayValue(...values) {
  return values.find((value) => hasDisplayValue(value));
}

function numberFromText(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (!hasDisplayValue(value)) return null;
  const match = String(value).replaceAll(',', '').match(/-?\d+(\.\d+)?/);
  if (!match) return null;
  const parsed = Number(match[0]);
  return Number.isFinite(parsed) ? parsed : null;
}

function isPublicEvStation(asset) {
  return String(asset?.asset_type || '').toLowerCase().includes('public_ev');
}

function operatorStressIndex(scenario) {
  if (!scenario) return null;
  const tier = String(scenario.overall_tier || scenario.primary_class || '').toLowerCase();
  if (tier.includes('planned')) return null;
  if (tier.includes('infeasible')) return 100;
  const loading = finiteNumber(scenario.max_loading_percent ?? Math.max(
    finiteNumber(scenario.max_line_loading_percent) || 0,
    finiteNumber(scenario.max_trafo_loading_percent) || 0,
  ));
  const vMin = finiteNumber(scenario.v_min_pu);
  let score = 0;
  if (loading !== null) {
    if (loading <= 80) score = Math.max(score, (loading / 80) * 35);
    else if (loading <= 100) score = Math.max(score, 35 + ((loading - 80) / 20) * 30);
    else if (loading <= 150) score = Math.max(score, 65 + ((loading - 100) / 50) * 20);
    else score = Math.max(score, 85 + Math.min(15, Math.log10(Math.max(loading / 150, 1)) * 15));
  }
  if (vMin !== null) {
    if (vMin >= 0.95) score = Math.max(score, 0);
    else if (vMin >= 0.90) score = Math.max(score, 65 + ((0.95 - vMin) / 0.05) * 20);
    else score = Math.max(score, 85 + Math.min(15, ((0.90 - vMin) / 0.15) * 15));
  }
  if (tier.includes('violation')) score = Math.max(score, 80);
  if (tier.includes('near')) score = Math.max(score, 55);
  return Math.max(0, Math.min(100, score));
}

function stressDisplay(scenario) {
  const index = operatorStressIndex(scenario);
  return index === null ? 'n/a' : `${number(index, 0)} / 100`;
}

function rawStressLabel(scenario) {
  const raw = finiteNumber(scenario?.stress_max ?? scenario?.stress_score);
  return raw === null ? 'raw penalty n/a' : `raw generator penalty ${number(raw, 1)}`;
}

function thermalMultiple(scenario) {
  const loading = finiteNumber(scenario?.max_loading_percent ?? Math.max(
    finiteNumber(scenario?.max_line_loading_percent) || 0,
    finiteNumber(scenario?.max_trafo_loading_percent) || 0,
  ));
  return loading === null ? 'thermal multiple n/a' : `${number(loading / 100, 1)}x rating`;
}

function scenarioQaFlags(scenario) {
  const loading = finiteNumber(scenario?.max_loading_percent ?? Math.max(
    finiteNumber(scenario?.max_line_loading_percent) || 0,
    finiteNumber(scenario?.max_trafo_loading_percent) || 0,
  ));
  const rawStress = finiteNumber(scenario?.stress_max ?? scenario?.stress_score);
  const vMin = finiteNumber(scenario?.v_min_pu);
  const reasons = [];
  if (loading !== null && loading > 1000) reasons.push(`extreme solved thermal loading ${number(loading, 1)}%`);
  if (rawStress !== null && rawStress > 1000) reasons.push(`unbounded raw generator penalty ${number(rawStress, 1)}`);
  if (vMin !== null && vMin < 0.8) reasons.push(`very low voltage ${number(vMin, 3)} p.u.`);
  return {
    level: reasons.length ? 'hard_outlier' : 'ok',
    reasons,
  };
}

function tierLabel(tier) {
  const value = String(tier || 'unknown');
  if (value === 'violation') return 'Violation';
  if (value === 'near') return 'Near limit';
  if (value === 'safe') return 'Safe';
  if (value === 'planned') return 'Planned';
  if (value === 'infeasible') return 'Infeasible';
  return value.replaceAll('_', ' ');
}

function tierAccent(tier) {
  if (tier === 'violation' || tier === 'infeasible') return '#ef4444';
  if (tier === 'near') return '#eab308';
  if (tier === 'safe') return '#22c55e';
  if (tier === 'planned') return '#60a5fa';
  return '#94a3b8';
}

function routeGeometry(edge) {
  try {
    const parsed = JSON.parse(edge.route_geometry_json || '[]');
    return parsed
      .map((point) => [Number(point[0]), Number(point[1])])
      .filter((point) => Number.isFinite(point[0]) && Number.isFinite(point[1]));
  } catch {
    return [];
  }
}

function tierColor(tier) {
  return COLORS[tier] || COLORS.unknown;
}

function shapePositions([lat, lon], shape, sizeMeters = 16) {
  const latDelta = sizeMeters / 110_540;
  const lonDelta = sizeMeters / (111_320 * Math.max(Math.cos((lat * Math.PI) / 180), 0.2));
  if (shape === 'square') {
    return [
      [lat - latDelta, lon - lonDelta],
      [lat - latDelta, lon + lonDelta],
      [lat + latDelta, lon + lonDelta],
      [lat + latDelta, lon - lonDelta],
    ];
  }
  if (shape === 'diamond') {
    return [
      [lat + latDelta, lon],
      [lat, lon + lonDelta],
      [lat - latDelta, lon],
      [lat, lon - lonDelta],
    ];
  }
  if (shape === 'triangle') {
    return [
      [lat + latDelta * 1.15, lon],
      [lat - latDelta, lon - lonDelta * 1.15],
      [lat - latDelta, lon + lonDelta * 1.15],
    ];
  }
  if (shape === 'hex') {
    return [
      [lat + latDelta, lon - lonDelta * 0.55],
      [lat + latDelta, lon + lonDelta * 0.55],
      [lat, lon + lonDelta],
      [lat - latDelta, lon + lonDelta * 0.55],
      [lat - latDelta, lon - lonDelta * 0.55],
      [lat, lon - lonDelta],
    ];
  }
  return [];
}

function nodePresentation(node) {
  const kind = String(node.bus_kind || '').toLowerCase();
  if (kind.includes('root')) return { color: COLORS.rootBus, shape: 'square', size: 14, label: 'Root/substation bus' };
  if (kind.includes('transformer')) return { color: COLORS.transformer, shape: 'diamond', size: 12, label: 'Transformer terminal' };
  if (kind.includes('branch') || kind.includes('link_box')) return { color: COLORS.branchBus, shape: 'hex', size: 8, label: 'Branch/link box' };
  if (kind.includes('asset_pcc')) return { color: COLORS.pccBus, shape: 'triangle', size: 4.5, label: 'Asset PCC node' };
  if (kind.includes('endpoint')) return { color: COLORS.endpointBus, shape: 'circle', size: 2.4, label: 'Feeder endpoint' };
  return { color: COLORS.buses, shape: 'circle', size: 2, label: 'Electrical node' };
}

function scaledMetricSize(size, zoom, minMeters = 1.2, maxMeters = 36) {
  const scale = 2 ** ((10 - Number(zoom || 10)) / 2.8);
  return Math.max(minMeters, Math.min(maxMeters, Number(size || 1) * scale));
}

function scaledPixelSize(size, zoom, minPixels = 3.4, maxPixels = 11) {
  const scale = 2 ** ((9 - Number(zoom || 9)) / 4.6);
  return Math.max(minPixels, Math.min(maxPixels, Number(size || 1) * scale));
}

function loadBubbleRadius(load, zoom, assetType) {
  const peak = Number(load?.peak_kw ?? load?.active_power_kw ?? 0);
  const base = assetType === 'depot' ? 4.4 : 2.4;
  const loadScale = Math.min(1.75, 1 + Math.sqrt(Math.max(peak, 0)) / 150);
  return scaledPixelSize(base * loadScale, zoom, assetType === 'depot' ? 4.5 : 3.2, assetType === 'depot' ? 10 : 7.5);
}

function MapGlyph({
  center,
  shape = 'circle',
  color,
  fillOpacity = 0.55,
  size = 14,
  weight = 1.4,
  zoom = 10,
  eventHandlers,
  children,
  pulse = false,
}) {
  if (!Number.isFinite(center[0]) || !Number.isFinite(center[1])) return null;
  const scaledSize = shape === 'circle' ? scaledPixelSize(size, zoom) : scaledMetricSize(size, zoom);
  if (shape === 'circle') {
    return (
      <CircleMarker
        center={center}
        radius={scaledSize}
        pathOptions={{ color, fillColor: color, fillOpacity, weight, className: pulse ? 'final-twin-ev-pulse' : undefined }}
        eventHandlers={eventHandlers}
      >
        {children}
      </CircleMarker>
    );
  }
  return (
    <Polygon
      positions={shapePositions(center, shape, scaledSize)}
      pathOptions={{ color, fillColor: color, fillOpacity, weight, className: pulse ? 'final-twin-ev-pulse' : undefined }}
      eventHandlers={eventHandlers}
    >
      {children}
    </Polygon>
  );
}

function loadStatusText(regionIndex, loadedRegions) {
  const loadedCount = Object.keys(loadedRegions).length;
  return `${loadedCount.toLocaleString()} of ${regionIndex.length.toLocaleString()} region chunks loaded`;
}

function assetLoadMaps(loads) {
  const totals = new Map();
  const components = new Map();
  (loads?.asset_load_totals || []).forEach((row) => {
    totals.set(String(row.asset_id), row);
  });
  (loads?.asset_loads || []).forEach((row) => {
    const key = String(row.asset_id);
    if (!components.has(key)) components.set(key, []);
    components.get(key).push(row);
  });
  return { totals, components };
}

function scenarioStepMaps(scenarioLoad, step) {
  const assetTotals = new Map();
  const assetComponents = new Map();
  const nodeTotals = new Map();
  const busTotals = new Map();
  const busResults = new Map();
  const lineResults = new Map();
  let maxTrafo = null;
  (scenarioLoad?.asset_step_loads || [])
    .filter((row) => Number(row.step) === Number(step))
    .forEach((row) => {
      const key = String(row.asset_id);
      const current = assetTotals.get(key) || {
        active_power_kw: null,
        reactive_power_kvar: null,
        confidence: null,
        component_count: 0,
      };
      const p = finiteNumber(row.active_power_kw);
      const q = finiteNumber(row.reactive_power_kvar);
      const confidence = finiteNumber(row.confidence);
      if (p !== null) current.active_power_kw = (current.active_power_kw ?? 0) + p;
      if (q !== null) current.reactive_power_kvar = (current.reactive_power_kvar ?? 0) + q;
      if (confidence !== null) current.confidence = (current.confidence ?? 0) + confidence;
      current.component_count += 1;
      assetTotals.set(key, current);
      if (!assetComponents.has(key)) assetComponents.set(key, []);
      assetComponents.get(key).push(row);
      const busKey = String(row.synthetic_bus_id || '');
      if (busKey) {
        const busCurrent = busTotals.get(busKey) || { active_power_kw: null, reactive_power_kvar: null };
        if (p !== null) busCurrent.active_power_kw = (busCurrent.active_power_kw ?? 0) + p;
        if (q !== null) busCurrent.reactive_power_kvar = (busCurrent.reactive_power_kvar ?? 0) + q;
        busTotals.set(busKey, busCurrent);
      }
    });
  assetTotals.forEach((value) => {
    if (value.component_count > 0 && value.confidence !== null) value.confidence /= value.component_count;
  });
  (scenarioLoad?.node_step_loads || [])
    .filter((row) => Number(row.step) === Number(step))
    .forEach((row) => {
      const key = String(row.simbench_node_id);
      const current = nodeTotals.get(key) || { active_power_kw: null, reactive_power_kvar: null };
      const p = finiteNumber(row.active_power_kw);
      const q = finiteNumber(row.reactive_power_kvar);
      if (p !== null) current.active_power_kw = (current.active_power_kw ?? 0) + p;
      if (q !== null) current.reactive_power_kvar = (current.reactive_power_kvar ?? 0) + q;
      nodeTotals.set(key, current);
    });
  (scenarioLoad?.bus_step_results || [])
    .filter((row) => Number(row.step) === Number(step))
    .forEach((row) => {
      if (row.synthetic_bus_id) busResults.set(String(row.synthetic_bus_id), row);
      if (row.bus_ref) busResults.set(String(row.bus_ref), row);
    });
  (scenarioLoad?.line_step_results || [])
    .filter((row) => Number(row.step) === Number(step))
    .forEach((row) => {
      if (row.synthetic_cable_id) lineResults.set(String(row.synthetic_cable_id), row);
      if (row.line_ref) lineResults.set(String(row.line_ref), row);
    });
  (scenarioLoad?.trafo_step_results || [])
    .filter((row) => Number(row.step) === Number(step))
    .forEach((row) => {
      if (!maxTrafo || Number(row.loading_percent || 0) > Number(maxTrafo.loading_percent || 0)) {
        maxTrafo = row;
      }
    });
  return { assetTotals, assetComponents, nodeTotals, busTotals, busResults, lineResults, maxTrafo };
}

function scenarioTimeSeries(scenarioLoad) {
  return (scenarioLoad?.step_totals || []).map((row) => ({
    step: Number(row.step),
    active_power_kw: finiteNumber(row.active_power_kw),
    reactive_power_kvar: finiteNumber(row.reactive_power_kvar),
  }));
}

function assetScenarioSeries(scenarioLoad, assetId) {
  const ids = Array.isArray(assetId) ? assetId.map((value) => String(value || '')) : [String(assetId || '')];
  const byStep = new Map();
  (scenarioLoad?.asset_step_loads || [])
    .filter((row) => ids.includes(String(row.asset_id || '')) || ids.includes(String(row.simbench_node_id || '')))
    .forEach((row) => {
      const step = Number(row.step);
      const current = byStep.get(step) || { step, active_power_kw: null, reactive_power_kvar: null };
      const p = finiteNumber(row.active_power_kw);
      const q = finiteNumber(row.reactive_power_kvar);
      if (p !== null) current.active_power_kw = (current.active_power_kw ?? 0) + p;
      if (q !== null) current.reactive_power_kvar = (current.reactive_power_kvar ?? 0) + q;
      byStep.set(step, current);
    });
  return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
}

function parseJsonish(value, fallback = null) {
  if (value === null || value === undefined || value === '') return fallback;
  if (typeof value === 'object') return value;
  try {
    return JSON.parse(String(value));
  } catch {
    return fallback;
  }
}

function scenarioInjectionRows(scenarioLoad) {
  const raw = scenarioLoad?.raw_tables?.injection_timeseries;
  if (Array.isArray(raw) && raw.length) return raw;
  return scenarioLoad?.asset_step_loads || [];
}

function rowNodeId(row) {
  return String(row.electrical_node_id || row.asset_id || row.synthetic_bus_id || row.simbench_node_id || '');
}

function isEvInjection(row) {
  const injectionType = String(row.injection_type || '').toLowerCase();
  const syntheticEv = String(row.synthetic_ev_session || '').toLowerCase();
  return injectionType.includes('ev') || syntheticEv === 'true' || syntheticEv === '1';
}

function isBaseInjection(row) {
  return String(row.injection_type || '').toLowerCase().includes('base');
}

function normalizeInjectionRow(row) {
  return {
    ...row,
    step: Number(row.step ?? row.time_index),
    asset_id: row.asset_id || row.electrical_node_id,
    synthetic_bus_id: row.synthetic_bus_id || row.electrical_node_id,
    active_power_kw: finiteNumber(row.active_power_kw ?? row.p_kw),
    reactive_power_kvar: finiteNumber(row.reactive_power_kvar ?? row.q_kvar),
  };
}

function aggregateInjectionRowsToSeries(rows = []) {
  const byStep = new Map();
  rows.map(normalizeInjectionRow).forEach((row) => {
    const step = Number(row.step);
    if (!Number.isFinite(step)) return;
    const current = byStep.get(step) || { step, active_power_kw: 0, reactive_power_kvar: 0, row_count: 0 };
    const p = finiteNumber(row.active_power_kw);
    const q = finiteNumber(row.reactive_power_kvar);
    if (p !== null) current.active_power_kw += p;
    if (q !== null) current.reactive_power_kvar += q;
    current.row_count += 1;
    byStep.set(step, current);
  });
  return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
}

function mergeJsonCounts(rows = [], field) {
  const result = {};
  rows.forEach((row) => {
    const parsed = parseJsonish(row[field], null);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return;
    Object.entries(parsed).forEach(([key, value]) => {
      const count = Number(value);
      if (!Number.isFinite(count)) return;
      result[key] = Math.max(result[key] || 0, count);
    });
  });
  return result;
}

function collectSessionIds(rows = []) {
  const ids = new Set();
  rows.forEach((row) => {
    const parsed = parseJsonish(row.session_ids_json, []);
    if (!Array.isArray(parsed)) return;
    parsed.forEach((id) => {
      const text = String(id || '');
      if (text) ids.add(text);
    });
  });
  return Array.from(ids).sort();
}

function selectedAssetTraceFor(asset, scenarioLoad, exactTimeSeries = []) {
  const assetKeys = [asset?.asset_id, asset?.synthetic_bus_id, asset?.simbench_node_id, asset?.asset_pcc_synthetic_bus_id]
    .map((value) => String(value || ''))
    .filter(Boolean);
  const rows = scenarioInjectionRows(scenarioLoad).map(normalizeInjectionRow);
  const directRows = rows.filter((row) => assetKeys.includes(rowNodeId(row)));
  if (directRows.length || exactTimeSeries.length) {
    const usedRows = directRows.length ? directRows : [];
    return {
      trace_scope: 'direct_asset_or_pcc_injection',
      trace_label: 'Direct asset/PCC rows',
      rows: usedRows,
      timeSeries: directRows.length ? aggregateInjectionRowsToSeries(directRows) : exactTimeSeries,
      sessionRows: usedRows.filter(isEvInjection),
      fallback: false,
    };
  }
  const assetType = String(asset?.asset_type || '').toLowerCase();
  const evRows = rows.filter(isEvInjection);
  if ((assetType.includes('ev') || assetType.includes('depot') || assetType.includes('service_terminal')) && evRows.length) {
    return {
      trace_scope: 'area_pcc_ev_replay_fallback',
      trace_label: 'Area/PCC EV replay rows',
      rows: evRows,
      timeSeries: aggregateInjectionRowsToSeries(evRows),
      sessionRows: evRows,
      fallback: true,
    };
  }
  const baseRows = rows.filter((row) => assetKeys.includes(rowNodeId(row)) || isBaseInjection(row));
  return {
    trace_scope: baseRows.length ? 'area_base_load_context' : 'no_selected_scenario_injection_rows',
    trace_label: baseRows.length ? 'Area base-load context' : 'No selected scenario rows',
    rows: baseRows,
    timeSeries: baseRows.length ? aggregateInjectionRowsToSeries(baseRows) : exactTimeSeries,
    sessionRows: [],
    fallback: baseRows.length > 0,
  };
}

function assetDisplayName(asset) {
  const type = String(asset?.asset_type || '').toLowerCase();
  if (type === 'service_terminal') return 'Home / service terminal';
  if (type.includes('depot')) return 'Fleet / depot PCC';
  if (type.includes('public_ev')) return 'Public EV station';
  return String(asset?.asset_type || 'Load point').replaceAll('_', ' ');
}

function sessionTraceSummary(trace, scenarioLoad = null) {
  const sessionRows = trace?.sessionRows || [];
  const replay = scenarioLoad?.ev_session_replay || {};
  const ids = collectSessionIds(sessionRows);
  const replayIds = Array.isArray(replay.session_ids) ? replay.session_ids.map((id) => String(id || '')).filter(Boolean) : [];
  const sessionIds = ids.length ? ids : replayIds;
  const sourceMix = mergeJsonCounts(sessionRows, 'ev_session_source_mix_json');
  const useCaseMix = mergeJsonCounts(sessionRows, 'ev_session_use_case_mix_json');
  const chargerMix = mergeJsonCounts(sessionRows, 'ev_charger_current_mix_json');
  return {
    session_ids: sessionIds,
    session_id_count: sessionIds.length,
    source_mix: Object.keys(sourceMix).length ? sourceMix : (replay.source_mix || {}),
    use_case_mix: Object.keys(useCaseMix).length ? useCaseMix : (replay.use_case_mix || {}),
    charger_current_mix: Object.keys(chargerMix).length ? chargerMix : (replay.charger_current_mix || {}),
    source_dataset_mix: mergeJsonCounts(sessionRows, 'source_dataset'),
    profile_sources: Array.from(new Set(sessionRows.map((row) => row.profile_source || row.ev_profile_source).filter(Boolean))).sort(),
  };
}

function stationTraceResponseFromFallback(asset, trace, summary, scenarioLoadStatus, scenarioLoadError) {
  if (!asset) return null;
  const hasTrace = Boolean(trace?.timeSeries?.length || trace?.rows?.length);
  return {
    schema_version: 'final_twin.station_trace.v1.frontend_fallback',
    station_id: asset.station_id || asset.asset_id,
    mode: hasTrace ? (trace?.fallback ? 'area_ev_trace_only' : 'station_pcc_trace') : 'unavailable',
    source_status: hasTrace ? (trace?.fallback ? 'partial' : 'scenario-derived') : scenarioLoadStatus === 'loading' ? 'not loaded' : 'missing',
    ledger_available: false,
    ledger_status: 'missing',
    truth_label: 'Frontend-derived scenario trace fallback',
    message: hasTrace
      ? 'Support endpoint response is unavailable; the dashboard derived this trace from already-loaded scenario rows.'
      : (scenarioLoadError || 'No station/PCC replay rows are loaded for this selected scenario.'),
    time_series: trace?.timeSeries || [],
    row_counts: {
      direct_rows: trace?.fallback ? 0 : Number(trace?.rows?.length || 0),
      area_ev_rows: trace?.fallback ? Number(trace?.rows?.length || 0) : 0,
      used_rows: Number(trace?.rows?.length || 0),
      steps: Number(trace?.timeSeries?.length || 0),
    },
    session_ids: summary?.session_ids || [],
    session_id_count: Number(summary?.session_id_count || 0),
    source_mix: summary?.source_mix || summary?.source_dataset_mix || {},
    use_case_mix: summary?.use_case_mix || {},
    charger_current_mix: summary?.charger_current_mix || {},
    profile_sources: summary?.profile_sources || [],
  };
}

function traceFromStationTraceResponse(response, fallbackTrace = null) {
  if (!response) return fallbackTrace;
  const timeSeries = (response.time_series || []).map((row) => ({
    step: Number(row.step),
    active_power_kw: finiteNumber(row.active_power_kw ?? row.p_kw),
    reactive_power_kvar: finiteNumber(row.reactive_power_kvar ?? row.q_kvar),
    row_count: row.row_count,
  }));
  const sampleRows = Array.isArray(response.sample_rows) ? response.sample_rows.map(normalizeInjectionRow) : [];
  return {
    trace_scope: response.mode,
    trace_label: response.mode === 'station_pcc_trace'
      ? 'Station/PCC scenario trace'
      : response.mode === 'scenario_session_ids'
        ? 'Scenario rows with session IDs'
        : response.mode === 'area_ev_trace_only'
          ? 'Area EV replay context'
          : response.truth_label || 'Station trace unavailable',
    rows: sampleRows.length ? sampleRows : (fallbackTrace?.rows || []),
    timeSeries: timeSeries.length ? timeSeries : (fallbackTrace?.timeSeries || []),
    sessionRows: sampleRows.filter(isEvInjection),
    fallback: response.mode === 'area_ev_trace_only' || response.mode === 'unavailable' || Boolean(fallbackTrace?.fallback),
    stationTraceResponse: response,
  };
}

function sessionSummaryFromStationTraceResponse(response, fallbackSummary = null) {
  if (!response) return fallbackSummary;
  return {
    session_ids: response.session_ids || fallbackSummary?.session_ids || [],
    session_id_count: Number(response.session_id_count ?? fallbackSummary?.session_id_count ?? 0),
    source_mix: response.source_mix || fallbackSummary?.source_mix || {},
    use_case_mix: response.use_case_mix || fallbackSummary?.use_case_mix || {},
    charger_current_mix: response.charger_current_mix || fallbackSummary?.charger_current_mix || {},
    source_dataset_mix: response.source_mix || fallbackSummary?.source_dataset_mix || {},
    profile_sources: response.profile_sources || fallbackSummary?.profile_sources || [],
  };
}

function busScenarioSeries(scenarioLoad, busId) {
  const ids = Array.isArray(busId) ? busId.map((value) => String(value || '')) : [String(busId || '')];
  return (scenarioLoad?.bus_step_results || [])
    .filter((row) => ids.includes(String(row.synthetic_bus_id || '')) || ids.includes(String(row.bus_ref || '')))
    .map((row) => ({
      step: Number(row.step),
      active_power_kw: finiteNumber(row.p_load_mw) === null ? null : finiteNumber(row.p_load_mw) * 1000,
      reactive_power_kvar: finiteNumber(row.q_load_mvar) === null ? null : finiteNumber(row.q_load_mvar) * 1000,
      vm_pu: finiteNumber(row.vm_pu),
    }))
    .sort((a, b) => a.step - b.step);
}

function scenarioMetricSeries(scenarioLoad) {
  const scoped = scenarioLoad?.metric_scopes?.scenario_global || scenarioLoad?.metric_scopes?.scenarioGlobal;
  const totalSeries = scoped?.global_total_injection_series || scoped?.scenario_total_injection_series;
  const loadingSeries = scoped?.global_worst_loading_series || scoped?.scenario_worst_loading_series;
  const headroomSeries = scoped?.global_headroom_series || scoped?.scenario_headroom_series;
  const stressSeries = scoped?.global_stress_score_series || scoped?.scenario_stress_score_series;
  const voltageSeries = scoped?.global_voltage_series || scoped?.scenario_voltage_series;
  if (totalSeries?.length) {
    const byStep = new Map();
    totalSeries.forEach((row) => {
      const injectedKw = coalesceFinite(row.active_power_kw, row.total_active_power_kw, row.total_incremental_kw);
      const injectedKvar = coalesceFinite(row.reactive_power_kvar, row.total_reactive_power_kvar);
      byStep.set(Number(row.step), {
        step: Number(row.step),
        injected_mw: coalesceFinite(row.injected_mw, injectedKw === null ? null : injectedKw / 1000),
        injected_mvar: coalesceFinite(row.injected_mvar, injectedKvar === null ? null : injectedKvar / 1000),
        min_v_pu: null,
        max_loading_percent: null,
        available_headroom_mw: null,
        available_headroom_percent: null,
        stress_score: null,
        raw_stress_score: null,
        operator_severity: null,
      });
    });
    (loadingSeries || []).forEach((row) => {
      const step = Number(row.step);
      const current = byStep.get(step) || { step };
      current.max_loading_percent = coalesceFinite(row.loading_percent, row.max_loading_percent, row.max_line_loading_percent, row.max_trafo_loading_percent);
      current.min_v_pu = coalesceFinite(row.min_v_pu, row.v_min_pu, current.min_v_pu);
      byStep.set(step, current);
    });
    (voltageSeries || []).forEach((row) => {
      const step = Number(row.step);
      const current = byStep.get(step) || { step };
      current.min_v_pu = coalesceFinite(row.min_v_pu, row.v_min_pu, current.min_v_pu);
      byStep.set(step, current);
    });
    (headroomSeries || []).forEach((row) => {
      const step = Number(row.step);
      const current = byStep.get(step) || { step };
      current.available_headroom_mw = coalesceFinite(row.headroom_mw, row.available_headroom_mw);
      current.available_headroom_percent = coalesceFinite(row.headroom_percent, row.available_headroom_percent, row.margin_line);
      byStep.set(step, current);
    });
    (stressSeries || []).forEach((row) => {
      const step = Number(row.step);
      const current = byStep.get(step) || { step };
      current.stress_score = finiteNumber(row.stress_score);
      current.raw_stress_score = finiteNumber(row.stress_score);
      byStep.set(step, current);
    });
    return Array.from(byStep.values())
      .map((row) => {
        const hasSolvedMetric = row.max_loading_percent !== null || row.min_v_pu !== null || row.raw_stress_score !== null;
        return {
          ...row,
          operator_severity: hasSolvedMetric ? operatorStressIndex({
            max_loading_percent: row.max_loading_percent,
            v_min_pu: row.min_v_pu,
            stress_score: row.raw_stress_score,
            overall_tier: scenarioLoad?.scenario_summary?.overall_tier || scenarioLoad?.scenario_summary?.primary_class,
          }) : null,
        };
      })
      .sort((a, b) => a.step - b.step);
  }
  const byStep = new Map();
  const explicitInjectionTotals = scenarioLoad?.step_totals || [];
  explicitInjectionTotals.forEach((row) => {
    const step = Number(row.step);
    byStep.set(step, {
      step,
      injected_mw: finiteNumber(row.active_power_kw) === null ? null : finiteNumber(row.active_power_kw) / 1000,
      injected_mvar: finiteNumber(row.reactive_power_kvar) === null ? null : finiteNumber(row.reactive_power_kvar) / 1000,
      min_v_pu: null,
      max_line_loading_percent: 0,
      max_trafo_loading_percent: 0,
      max_loading_percent: 0,
        available_headroom_mw: null,
        stress_score: 0,
        raw_stress_score: 0,
        operator_severity: null,
      });
  });
  (scenarioLoad?.bus_step_results || []).forEach((row) => {
    const step = Number(row.step);
    const current = byStep.get(step) || { step, injected_mw: 0, injected_mvar: 0, min_v_pu: null, max_line_loading_percent: 0, max_trafo_loading_percent: 0 };
    const vm = Number(row.vm_pu);
    if (Number.isFinite(vm) && vm > 0) current.min_v_pu = current.min_v_pu === null ? vm : Math.min(current.min_v_pu, vm);
    if (!explicitInjectionTotals.length) {
      const pLoadMw = finiteNumber(row.p_load_mw);
      const qLoadMvar = finiteNumber(row.q_load_mvar);
      if (pLoadMw !== null) current.injected_mw = Number(current.injected_mw || 0) + pLoadMw;
      if (qLoadMvar !== null) current.injected_mvar = Number(current.injected_mvar || 0) + qLoadMvar;
    }
    byStep.set(step, current);
  });
  (scenarioLoad?.line_step_results || []).forEach((row) => {
    const step = Number(row.step);
    const current = byStep.get(step) || { step, injected_mw: 0, injected_mvar: 0, min_v_pu: null, max_line_loading_percent: 0, max_trafo_loading_percent: 0 };
    current.max_line_loading_percent = Math.max(current.max_line_loading_percent || 0, Number(row.loading_percent || 0));
    byStep.set(step, current);
  });
  (scenarioLoad?.trafo_step_results || []).forEach((row) => {
    const step = Number(row.step);
    const current = byStep.get(step) || { step, injected_mw: 0, injected_mvar: 0, min_v_pu: null, max_line_loading_percent: 0, max_trafo_loading_percent: 0 };
    current.max_trafo_loading_percent = Math.max(current.max_trafo_loading_percent || 0, Number(row.loading_percent || 0));
    byStep.set(step, current);
  });
  return Array.from(byStep.values())
    .map((row) => {
      const maxLoading = Math.max(Number(row.max_line_loading_percent || 0), Number(row.max_trafo_loading_percent || 0));
      const injected = Number(row.injected_mw || 0);
      const available = maxLoading > 0 ? Math.max(0, injected * ((100 - maxLoading) / maxLoading)) : null;
      const voltageStress = row.min_v_pu === null ? 0 : Math.max(0, (0.95 - Number(row.min_v_pu)) * 100);
      const thermalStress = Math.max(0, maxLoading - 85);
      return {
        ...row,
        max_loading_percent: maxLoading,
        available_headroom_mw: available,
        available_headroom_percent: maxLoading > 0 ? Math.max(0, 100 - maxLoading) : null,
        stress_score: Math.max(voltageStress, thermalStress),
        raw_stress_score: Math.max(voltageStress, thermalStress),
        operator_severity: operatorStressIndex({
          max_loading_percent: maxLoading,
          v_min_pu: row.min_v_pu,
          stress_score: Math.max(voltageStress, thermalStress),
          overall_tier: scenarioLoad?.scenario_summary?.overall_tier || scenarioLoad?.scenario_summary?.primary_class,
        }),
      };
    })
    .sort((a, b) => a.step - b.step);
}

function firstById(map, ids) {
  for (const id of ids) {
    const key = String(id || '');
    if (key && map.has(key)) return map.get(key);
  }
  return null;
}

function emptyStepMaps() {
  return {
    assetTotals: new Map(),
    assetComponents: new Map(),
    nodeTotals: new Map(),
    busTotals: new Map(),
    busResults: new Map(),
    lineResults: new Map(),
    maxTrafo: null,
  };
}

function uniqueNonEmpty(values = []) {
  return Array.from(new Set(values.map((value) => String(value || '')).filter(Boolean)));
}

function traceBusIds(trace) {
  const rows = trace?.rows || [];
  const ids = [];
  rows.forEach((row) => {
    ids.push(row.synthetic_bus_id, row.electrical_node_id, row.asset_id, row.simbench_node_id, row.pcc_bus_id);
  });
  return uniqueNonEmpty(ids);
}

function assetBusIds(asset, trace = null) {
  return uniqueNonEmpty([
    asset?.synthetic_bus_id,
    asset?.asset_pcc_synthetic_bus_id,
    asset?.feeder_synthetic_bus_id,
    asset?.simbench_node_id,
    ...(traceBusIds(trace)),
  ]);
}

function stationMetadataForAsset(asset, areaDetail) {
  const metadata = areaDetail?.station_metadata_by_id || {};
  const ids = uniqueNonEmpty([
    asset?.station_id,
    asset?.asset_id,
    asset?.synthetic_bus_id,
    asset?.electrical_node_id,
  ]);
  for (const id of ids) {
    if (metadata[id]) return metadata[id];
  }
  return null;
}

function connectorRowsForAsset(asset, areaDetail) {
  const metadata = stationMetadataForAsset(asset, areaDetail);
  const raw = metadata?.connectors || parseJsonish(metadata?.connectors_json, []);
  return Array.isArray(raw) ? raw : [];
}

function connectorPowerKw(connector = {}) {
  const raw = connector.raw || {};
  const direct = firstDisplayValue(connector.power_kw, connector.max_kw, connector.rated_kw, connector.rating_kw);
  const directNumber = numberFromText(direct);
  if (directNumber !== null) return directNumber;
  const electricPower = numberFromText(firstDisplayValue(connector.max_electric_power, raw.max_electric_power));
  if (electricPower === null) return null;
  return electricPower > 1000 ? electricPower / 1000 : electricPower;
}

function connectorTypeLabel(connector = {}) {
  const raw = connector.raw || {};
  return firstDisplayValue(
    connector.connector_type,
    connector.type,
    connector.socket,
    connector.standard,
    raw.standard,
    connector.power_type,
    raw.power_type,
  );
}

function stationCoverageSummary(asset, areaDetail) {
  const metadata = stationMetadataForAsset(asset, areaDetail) || {};
  const connectors = connectorRowsForAsset(asset, areaDetail);
  const connectorTypes = Array.from(new Set(connectors.map(connectorTypeLabel).filter(Boolean))).sort();
  const connectorCount = connectors.reduce((sum, connector) => {
    const count = numberFromText(connector.count);
    return sum + (count === null ? 1 : Math.max(0, count));
  }, 0);
  const powerValues = connectors.map(connectorPowerKw).filter((value) => value !== null);
  return {
    metadata,
    connectors,
    connectorTypes,
    connectorCount: connectorCount || connectors.length,
    maxConnectorKw: powerValues.length ? Math.max(...powerValues) : null,
    totalDevices: numberFromText(metadata.total_devices),
  };
}

function seriesStats(series = [], key) {
  const values = series.map((row) => finiteNumber(row[key])).filter((value) => value !== null);
  if (!values.length) return { current: null, peak: null, mean: null, min: null };
  return {
    current: values[values.length - 1],
    peak: Math.max(...values),
    mean: values.reduce((sum, value) => sum + value, 0) / values.length,
    min: Math.min(...values),
  };
}

function selectedAssetScopeFor(asset, timeSeries, currentStep, scenarioPayloadState = {}) {
  const active = timeSeries.length > 0;
  const payloadUnavailable = scenarioPayloadState.status === 'unavailable' || scenarioPayloadState.matches === false;
  const trace = scenarioPayloadState.trace || null;
  const pStats = seriesStats(timeSeries, 'active_power_kw');
  const qStats = seriesStats(timeSeries, 'reactive_power_kvar');
  const currentRow = timeSeries.find((row) => Number(row.step) === Number(currentStep));
  return {
    asset_id: asset?.asset_id || null,
    asset_type: asset?.asset_type || null,
    active_in_selected_scenario: active,
    no_data_reason: active
      ? null
      : payloadUnavailable
        ? 'Scenario payload is not loaded from the local PF API, so selected-asset time-series cannot be resolved. Start scripts/serve_pf_surrogate_dashboard.py on port 5178, then reload.'
        : 'This asset exists in the topology, but the selected scenario has no injection rows for this exact asset/PCC and no PCC/area fallback rows were found.',
    trace_scope: trace?.trace_scope || (active ? 'direct_asset_or_pcc_injection' : 'unresolved'),
    trace_label: trace?.trace_label || (active ? 'Direct asset/PCC rows' : 'No selected scenario rows'),
    trace_is_fallback: Boolean(trace?.fallback),
    trace_row_count: trace?.rows?.length || 0,
    session_row_count: trace?.sessionRows?.length || 0,
    p_kw_series: timeSeries.map((row) => ({ step: row.step, p_kw: finiteNumber(row.active_power_kw) })),
    q_kvar_series: timeSeries.map((row) => ({ step: row.step, q_kvar: finiteNumber(row.reactive_power_kvar) })),
    current_p_kw: finiteNumber(currentRow?.active_power_kw),
    current_q_kvar: finiteNumber(currentRow?.reactive_power_kvar),
    peak_p_kw: pStats.peak,
    peak_q_kvar: qStats.peak,
    mean_p_kw: pStats.mean,
    mean_q_kvar: qStats.mean,
    local_profile_source: active ? (trace?.trace_label || 'selectedAsset.asset_step_loads') : null,
  };
}

function selectedBusScopeFor(bus, timeSeries, currentStep) {
  const vStats = seriesStats(timeSeries, 'vm_pu');
  const currentRow = timeSeries.find((row) => Number(row.step) === Number(currentStep));
  return {
    bus_id: bus?.synthetic_bus_id || null,
    vm_pu_series: timeSeries.map((row) => ({ step: row.step, vm_pu: finiteNumber(row.vm_pu) })),
    current_vm_pu: finiteNumber(currentRow?.vm_pu),
    min_vm_pu: vStats.min,
    voltage_tier: severityForVoltage(vStats.min),
  };
}

function lineMatchesBusIds(row, busIds) {
  const ids = new Set(busIds.map((value) => String(value || '')).filter(Boolean));
  return ids.has(String(row.from_synthetic_bus_id || '')) || ids.has(String(row.to_synthetic_bus_id || ''));
}

function localNetworkScopeFor(scenarioLoad, { asset = null, bus = null, trace = null } = {}) {
  const busIds = asset ? assetBusIds(asset, trace) : uniqueNonEmpty([bus?.synthetic_bus_id, ...traceBusIds(trace)]);
  const serviceEdgeId = asset?.service_edge_id ? String(asset.service_edge_id) : '';
  const lineIndex = new Map(
    (scenarioLoad?.line_topology_index || [])
      .map((row) => [String(row.synthetic_cable_id || row.line_ref || ''), row])
      .filter(([key]) => Boolean(key)),
  );
  const withLineTopology = (row) => ({
    ...(lineIndex.get(String(row.synthetic_cable_id || row.line_ref || '')) || {}),
    ...row,
  });
  const incidentLines = (scenarioLoad?.line_step_results || [])
    .map(withLineTopology)
    .filter((row) => (
      (serviceEdgeId && [row.synthetic_cable_id, row.line_ref].map((value) => String(value || '')).includes(serviceEdgeId))
      || lineMatchesBusIds(row, busIds)
    ))
    .map((row) => {
      const loading = finiteNumber(row.loading_percent);
      return {
        step: Number(row.step),
        line_id: row.synthetic_cable_id || row.line_ref || null,
        loading_percent: loading,
        headroom_percent: loading === null ? null : Math.max(0, 100 - loading),
      };
    });
  const parentTrafos = (scenarioLoad?.trafo_step_results || [])
    .filter((row) => (
      busIds.includes(String(row.hv_synthetic_bus_id || ''))
      || busIds.includes(String(row.lv_synthetic_bus_id || ''))
      || lineMatchesBusIds(row, busIds)
    ))
    .map((row) => {
      const loading = finiteNumber(row.loading_percent);
      return {
        step: Number(row.step),
        transformer_id: row.synthetic_transformer_link_id || row.synthetic_cable_id || row.trafo_ref || row.line_ref || null,
        loading_percent: loading,
        headroom_percent: loading === null ? null : Math.max(0, 100 - loading),
      };
    });
  const loadingCandidates = [
    ...incidentLines.map((row) => ({ ...row, element_type: 'line', element_id: row.line_id })),
    ...parentTrafos.map((row) => ({ ...row, element_type: 'transformer', element_id: row.transformer_id })),
  ].filter((row) => finiteNumber(row.loading_percent) !== null);
  const scenarioCandidates = [
    ...(scenarioLoad?.line_step_results || []).map((row) => ({ ...row, element_type: 'scenario_line', element_id: row.synthetic_cable_id || row.line_ref })),
    ...(scenarioLoad?.trafo_step_results || []).map((row) => ({ ...row, element_type: 'scenario_transformer', element_id: row.synthetic_transformer_link_id || row.trafo_ref || row.line_ref })),
  ]
    .map((row) => ({ ...row, loading_percent: finiteNumber(row.loading_percent) }))
    .filter((row) => row.loading_percent !== null);
  const localCritical = loadingCandidates.length
    ? loadingCandidates.reduce((worst, row) => (Number(row.loading_percent) > Number(worst.loading_percent) ? row : worst))
    : scenarioCandidates.length
      ? scenarioCandidates.reduce((worst, row) => (Number(row.loading_percent) > Number(worst.loading_percent) ? row : worst))
    : null;
  return {
    incident_line_loading_series: incidentLines,
    parent_transformer_loading_series: parentTrafos,
    parent_trafo_loading_series: parentTrafos,
    selected_asset_service_headroom_series: incidentLines.map((row) => ({ step: row.step, headroom_percent: row.headroom_percent })),
    selected_bus_headroom_series: [
      ...incidentLines.map((row) => ({ step: row.step, headroom_percent: row.headroom_percent })),
      ...parentTrafos.map((row) => ({ step: row.step, headroom_percent: row.headroom_percent })),
    ],
    local_critical_element_id: localCritical?.element_id || null,
    local_critical_element_type: localCritical?.element_type || null,
    local_critical_element: localCritical,
    local_metric_scope: loadingCandidates.length ? 'selected local incident element' : (scenarioCandidates.length ? 'scenario-global critical fallback' : 'Unavailable in current V3 payload: no incident edge/transformer PF rows'),
  };
}

function scenarioGlobalScopeFor(scenarioLoad, scenario, metricSeries = []) {
  const scoped = scenarioLoad?.metric_scopes?.scenario_global || scenarioLoad?.metric_scopes?.scenarioGlobal || {};
  const totalSeries = scoped.global_total_injection_series || scoped.scenario_total_injection_series;
  const loadingSeries = scoped.global_worst_loading_series || scoped.scenario_worst_loading_series;
  const stressSeries = scoped.global_stress_score_series || scoped.scenario_stress_score_series;
  const headroomSeries = scoped.global_headroom_series || scoped.scenario_headroom_series;
  return {
    scenario_total_injection_series: totalSeries || metricSeries.map((row) => ({
      step: row.step,
      injected_mw: row.injected_mw,
      injected_mvar: row.injected_mvar,
    })),
    scenario_worst_loading_series: loadingSeries || metricSeries.map((row) => ({
      step: row.step,
      loading_percent: row.max_loading_percent,
    })),
    scenario_stress_score_series: stressSeries || metricSeries.map((row) => ({
      step: row.step,
      stress_score: row.stress_score,
    })),
    scenario_headroom_series: headroomSeries || metricSeries.map((row) => ({
      step: row.step,
      headroom_mw: row.available_headroom_mw,
      headroom_percent: row.available_headroom_percent,
    })),
    critical_element_id: scoped.global_critical_element_id || scoped.critical_element_id || scenario?.critical_element_id || null,
    critical_element_type: scoped.global_critical_element_type || scoped.critical_element_type || scenario?.critical_element_type || null,
    critical_element_source_class: scoped.global_critical_element_source_class || scoped.critical_element_source_class || scenario?.critical_element_source_class || null,
    critical_element_voltage_layer: scoped.global_critical_element_voltage_layer || scoped.critical_element_voltage_layer || scenario?.critical_element_voltage_layer || null,
    critical_element_installation_type: scoped.global_critical_element_installation_type || scoped.critical_element_installation_type || scenario?.critical_element_installation_type || null,
    critical_step: scoped.critical_step ?? scenario?.critical_step ?? null,
    screening_label_not_operational_approval: true,
  };
}

function topologyMetadataFor(scenarioLoad, scenario, summary) {
  const scoped = scenarioLoad?.metric_scopes?.metadata || scenarioLoad?.topology_metadata || scenarioLoad?.metric_scopes?.topology_metadata || {};
  return {
    topology_source: scoped.topology_source || scenario?.topology_source || summary?.scenario_topology_source || summary?.topology_source || 'unknown_topology',
    topology_candidate_id: scoped.topology_candidate_id || scenario?.topology_candidate_id || summary?.topology_candidate_id || null,
    candidate_type: scoped.candidate_type || scenario?.candidate_type || summary?.candidate_type || null,
    secondary_area_id: scoped.secondary_area_id || scenario?.secondary_area_id || summary?.secondary_area_id || scenario?.ukpn_region_id || null,
    scenario_family: scoped.scenario_family || scenario?.scenario_family || summary?.scenario_family || null,
    phase3_9_snapshot_id: scoped.phase3_9_snapshot_id || scenario?.topology_snapshot_id || summary?.phase3_9_snapshot_id || null,
    phase4_snapshot_id: scoped.phase4_snapshot_id || summary?.phase4_snapshot_id || scenario?.scenario_batch_id || null,
    qa_pass: scoped.qa_pass ?? scenario?.qa_pass ?? summary?.qa_pass ?? null,
    label_valid: scoped.label_valid ?? scenario?.label_valid ?? summary?.label_valid ?? null,
    screening_label_not_operational_approval: scoped.screening_label_not_operational_approval ?? true,
    caveats: scoped.caveats || summary?.caveats || [
      'representative RNM-lite topology',
      'not exact hidden UKPN LV cable truth',
      'balanced AC only',
      'unbalanced 3ph not validated',
      'harmonics not modelled',
      'transformer ageing not modelled',
      'protection / fault / N-1 not modelled',
      'Screening label, not operational approval.',
    ],
    source_truth_caveat: scoped.source_truth_caveat || summary?.source_truth_caveat || 'Representative topology; not observed hidden UKPN cable truth.',
    building_caveat: scoped.building_caveat || summary?.building_caveat || null,
    route_truth_status: scoped.route_truth_status || summary?.route_truth_status || null,
    electrical_truth_status: scoped.electrical_truth_status || summary?.electrical_truth_status || null,
  };
}

function Sparkline({ series = [], activeStep = 0, valueKey = 'active_power_kw', color = '#fb7185' }) {
  const width = 360;
  const height = 90;
  const maxValue = Math.max(1, ...series.map((row) => Number(row[valueKey] || 0)));
  const points = series.map((row, index) => {
    const x = series.length <= 1 ? 0 : (index / (series.length - 1)) * width;
    const y = height - (Number(row[valueKey] || 0) / maxValue) * (height - 12) - 6;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const activeIndex = Math.max(0, Math.min(series.length - 1, Number(activeStep || 0)));
  const activeX = series.length <= 1 ? 0 : (activeIndex / (series.length - 1)) * width;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="mt-3 h-24 w-full rounded-2xl border border-[#424655]/25 bg-[#0d1117]">
      <polyline points={points} fill="none" stroke={color} strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
      <line x1={activeX} x2={activeX} y1="0" y2={height} stroke="#bdf4ff" strokeWidth="1.5" strokeDasharray="4 4" />
    </svg>
  );
}

function DataProfileChart({
  title,
  series = [],
  activeStep = 0,
  valueKey = 'active_power_kw',
  unit = 'kW',
  color = '#fb7185',
  yMaxHint,
  noDataReason,
  sourceKind = 'scenario-derived',
  sourceLabel,
  sourceDetail,
}) {
  const width = 420;
  const height = 150;
  const values = series.map((row) => Number(row[valueKey])).filter((value) => Number.isFinite(value));
  const hasData = values.length > 0;
  const minValue = hasData ? Math.min(...values) : null;
  const maxValue = Math.max(hasData ? Math.max(...values) : 0, Number(yMaxHint || 0), 1);
  const paddedMax = maxValue * 1.08;
  const activeIndex = Math.max(0, Math.min(series.length - 1, Number(activeStep || 0)));
  const activeValue = hasData ? finiteNumber(series[activeIndex]?.[valueKey]) : null;
  const peakValue = hasData ? Math.max(...values) : null;
  const yFor = (value) => height - 26 - ((finiteNumber(value) ?? 0) / paddedMax) * (height - 42);
  const xFor = (index) => (series.length <= 1 ? 28 : 28 + (index / (series.length - 1)) * (width - 48));
  const points = series.map((row, index) => `${xFor(index).toFixed(1)},${yFor(row[valueKey]).toFixed(1)}`).join(' ');
  const activeX = xFor(activeIndex);
  const activeY = yFor(activeValue);

  return (
    <div className="mt-4 min-w-0 overflow-hidden rounded-2xl border border-[#424655]/35 bg-[#101722] p-3 sm:p-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#93a3bd]">{title}</div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-[#c8d0e6]">
            <span>Data-scaled profile, not normalized to a fake common shape.</span>
            <DataSourceChip kind={hasData ? sourceKind : 'unavailable'} label={hasData ? sourceLabel : 'Unavailable'} detail={hasData ? sourceDetail : noDataReason} />
          </div>
        </div>
        <div className="self-start rounded-xl border border-[#60a5fa]/30 bg-[#60a5fa]/10 px-3 py-2 text-right">
          <div className="text-[9px] uppercase tracking-[0.14em] text-[#93a3bd]">Now</div>
          <div className="text-sm font-black text-[#dbeafe]">{number(activeValue, 2)} {unit}</div>
        </div>
      </div>
      {!hasData ? (
        <div className="mt-4 rounded-xl border border-[#424655]/30 bg-[#0b111a] p-6 text-sm text-[#93a3bd]">
          <div className="font-bold text-[#dfe2eb]">No finite time-series values loaded.</div>
          <div className="mt-2">{noDataReason || 'No selected-point time-series exists for this asset in the active scenario.'}</div>
        </div>
      ) : (
        <svg viewBox={`0 0 ${width} ${height}`} className="mt-4 h-32 w-full rounded-2xl border border-[#253044] bg-[#0b111a] sm:h-40">
          {[0, 1, 2, 3].map((idx) => {
            const y = 18 + idx * 34;
            return <line key={idx} x1="28" x2={width - 20} y1={y} y2={y} stroke="#253044" strokeWidth="1" strokeDasharray="4 4" />;
          })}
          <text x="10" y={yFor(peakValue)} fill="#93a3bd" fontSize="9">{number(peakValue, 1)}</text>
          <text x="10" y={height - 22} fill="#93a3bd" fontSize="9">0</text>
          <polyline points={points} fill="none" stroke={color} strokeWidth="3.5" strokeLinejoin="round" strokeLinecap="round" />
          <line x1={activeX} x2={activeX} y1="10" y2={height - 18} stroke="#bdf4ff" strokeWidth="1.5" strokeDasharray="4 4" />
          <circle cx={activeX} cy={activeY} r="5" fill="#bdf4ff" stroke="#0b111a" strokeWidth="2" />
        </svg>
      )}
      <div className="mt-3 grid gap-2 text-xs sm:grid-cols-3">
        <InspectorStat label="Min" value={`${number(minValue, 2)} ${unit}`} status="info" />
        <InspectorStat label="Current" value={`${number(activeValue, 2)} ${unit}`} status="info" />
        <InspectorStat label="Peak" value={`${number(peakValue, 2)} ${unit}`} status="info" />
      </div>
    </div>
  );
}

function nearestSeriesIndex(series, activeStep) {
  if (!series.length) return 0;
  const requested = Number(activeStep);
  const exact = series.findIndex((row) => Number(row.step) === requested);
  if (exact >= 0) return exact;
  let bestIndex = 0;
  let bestDistance = Number.POSITIVE_INFINITY;
  series.forEach((row, index) => {
    const step = Number(row.step);
    if (!Number.isFinite(step) || !Number.isFinite(requested)) return;
    const distance = Math.abs(step - requested);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  });
  return bestIndex;
}

function MetricChart({
  title,
  series = [],
  activeStep = 0,
  valueKey,
  unit = '',
  color = '#fb7185',
  threshold,
  floor = 0,
  sourceKind = 'solved PF',
  emptyReason,
}) {
  const width = 360;
  const height = 116;
  const finiteRows = series
    .map((row) => ({ ...row, [valueKey]: finiteNumber(row[valueKey]) }))
    .filter((row) => row[valueKey] !== null)
    .sort((a, b) => Number(a.step || 0) - Number(b.step || 0));
  const values = finiteRows.map((row) => row[valueKey]);
  if (!values.length) {
    return (
      <div className="rounded-2xl border border-[#424655]/25 bg-[#0d1117] p-3">
        <div className="flex items-center justify-between gap-3">
          <div className="text-[10px] font-black uppercase tracking-[0.16em] text-[#c8d0e6]">{title}</div>
          <DataSourceChip kind="unavailable" label="Unavailable" detail={emptyReason} />
        </div>
        <div className="mt-2 flex h-28 items-center justify-center rounded-xl border border-dashed border-[#253044] px-4 text-center text-[11px] leading-relaxed text-[#7f8aa3]">
          {emptyReason || 'No finite values are loaded for this chart. If every scenario-global chart is blank, the local PF API scenario payload is unavailable.'}
        </div>
      </div>
    );
  }
  const minValue = Math.min(floor, ...values);
  const maxValue = Math.max(1, ...values, threshold ?? 0);
  const yFor = (value) => height - 18 - ((Number(value || 0) - minValue) / Math.max(1e-9, maxValue - minValue)) * (height - 32);
  const points = finiteRows.map((row, index) => {
    const x = finiteRows.length <= 1 ? width / 2 : 10 + (index / (finiteRows.length - 1)) * (width - 20);
    const y = yFor(row[valueKey]);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const activeIndex = nearestSeriesIndex(finiteRows, activeStep);
  const activeX = finiteRows.length <= 1 ? width / 2 : 10 + (activeIndex / (finiteRows.length - 1)) * (width - 20);
  const activeValue = finiteRows[activeIndex]?.[valueKey];
  const thresholdY = Number.isFinite(Number(threshold)) ? yFor(threshold) : null;
  return (
    <div className="rounded-2xl border border-[#424655]/25 bg-[#0d1117] p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="text-[10px] font-black uppercase tracking-[0.16em] text-[#c8d0e6]">{title}</div>
        <div className="flex flex-wrap items-center justify-end gap-2">
          <DataSourceChip kind={sourceKind} />
          <div className="font-mono text-[10px] text-[#93a3bd]">{number(activeValue, 3)} {unit}</div>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-28 w-full">
        {[0, 1, 2, 3].map((idx) => (
          <line key={idx} x1="10" x2={width - 10} y1={18 + idx * 28} y2={18 + idx * 28} stroke="#253044" strokeWidth="1" strokeDasharray="4 4" />
        ))}
        {thresholdY !== null && (
          <line x1="10" x2={width - 10} y1={thresholdY} y2={thresholdY} stroke="#eab308" strokeWidth="1.5" strokeDasharray="5 5" />
        )}
        <polyline points={points} fill="none" stroke={color} strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
        {finiteRows.map((row, index) => {
          const x = finiteRows.length <= 1 ? width / 2 : 10 + (index / (finiteRows.length - 1)) * (width - 20);
          return <circle key={`${row.step}-${index}`} cx={x} cy={yFor(row[valueKey])} r={finiteRows.length <= 1 ? 4.5 : 2.5} fill={color} stroke="#0b111a" strokeWidth="1.5" />;
        })}
        <line x1={activeX} x2={activeX} y1="8" y2={height - 10} stroke="#bdf4ff" strokeWidth="1.4" strokeDasharray="4 4" />
      </svg>
    </div>
  );
}

function ScenarioCharts({ metrics = [], activeStep = 0, scopeLabel = 'Scenario-global', sourceKind = 'solved PF', emptyReason }) {
  const defaultEmpty = emptyReason || 'PF payload not loaded for this region/scenario. Start support API or choose a chart-ready demo preset.';
  return (
    <div className="mt-4 grid gap-3">
      <MetricChart title={`${scopeLabel} injected load`} series={metrics} activeStep={activeStep} valueKey="injected_mw" unit="MW" color="#fb923c" sourceKind={sourceKind} emptyReason={defaultEmpty} />
      <MetricChart title={`${scopeLabel} thermal headroom / overrun`} series={metrics} activeStep={activeStep} valueKey="available_headroom_percent" unit="%" color="#22c55e" sourceKind="partial" emptyReason="Thermal headroom is not consistently exported; maximum loading remains the source-backed operator metric." />
      <MetricChart title={`${scopeLabel} maximum loading`} series={metrics} activeStep={activeStep} valueKey="max_loading_percent" unit="%" color="#f59e0b" threshold={100} sourceKind={sourceKind} emptyReason={defaultEmpty} />
      <MetricChart title={`${scopeLabel} operator severity`} series={metrics} activeStep={activeStep} valueKey="operator_severity" unit="/100" color="#fb7185" threshold={80} sourceKind="scenario summary" emptyReason="Scenario severity summary is unavailable for this selected scenario." />
    </div>
  );
}

function LocalNetworkCharts({ localNetwork, activeStep = 0 }) {
  const lineSeries = localNetwork?.incident_line_loading_series || [];
  const trafoSeries = localNetwork?.parent_transformer_loading_series || localNetwork?.parent_trafo_loading_series || [];
  const headroomSeries = (localNetwork?.selected_bus_headroom_series || []).map((row) => ({
    step: row.step,
    local_headroom_percent: row.headroom_percent,
  }));
  if (!lineSeries.length && !trafoSeries.length && !headroomSeries.length) {
    return (
      <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-sm text-[#93a3bd]">
        No selected-local line or transformer series is available for this clicked item. Scenario-global critical
        elements are shown separately below.
      </div>
    );
  }
  return (
    <div className="mt-4 grid gap-3">
      <MetricChart title="Selected-local incident line loading" series={lineSeries} activeStep={activeStep} valueKey="loading_percent" unit="%" color="#60a5fa" threshold={100} />
      <MetricChart title="Selected-local parent transformer loading" series={trafoSeries} activeStep={activeStep} valueKey="loading_percent" unit="%" color="#a78bfa" threshold={100} />
      <MetricChart title="Selected-local headroom" series={headroomSeries} activeStep={activeStep} valueKey="local_headroom_percent" unit="%" color="#22c55e" />
    </div>
  );
}

function CriticalElementDetails({ scenarioGlobal }) {
  if (!scenarioGlobal?.critical_element_id) {
    return (
      <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs text-[#93a3bd]">
        Scenario-global critical element is not available for this scenario.
      </div>
    );
  }
  return (
    <div className="mt-4 rounded-2xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
      <div className="font-black uppercase tracking-[0.16em]">Scenario-global critical element</div>
      <div className="mt-2 font-bold">Screening label, not operational approval.</div>
      <div className="mt-2"><strong>ID:</strong> {scenarioGlobal.critical_element_id}</div>
      <div><strong>Type:</strong> {scenarioGlobal.critical_element_type || 'n/a'}</div>
      <div><strong>Source:</strong> {scenarioGlobal.critical_element_source_class || 'n/a'}</div>
      <div><strong>Voltage layer:</strong> {scenarioGlobal.critical_element_voltage_layer || 'n/a'}</div>
      <div><strong>Installation:</strong> {scenarioGlobal.critical_element_installation_type || 'n/a'}</div>
      <div><strong>Step:</strong> {scenarioGlobal.critical_step ?? 'n/a'}</div>
    </div>
  );
}

function TopologyMetadataBlock({ metadata }) {
  const caveats = metadata?.caveats || [];
  return (
    <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs leading-relaxed text-[#c8d0e6]">
      <div><strong>Topology source:</strong> {metadata?.topology_source || 'n/a'}</div>
      <div><strong>Candidate ID:</strong> {metadata?.topology_candidate_id || 'n/a'}</div>
      <div><strong>Candidate type:</strong> {metadata?.candidate_type || 'n/a'}</div>
      <div><strong>Secondary area:</strong> {metadata?.secondary_area_id || 'n/a'}</div>
      <div><strong>Scenario family:</strong> {metadata?.scenario_family || 'n/a'}</div>
      <div><strong>Phase 3.9 snapshot:</strong> {metadata?.phase3_9_snapshot_id || 'n/a'}</div>
      <div><strong>Phase 4 snapshot:</strong> {metadata?.phase4_snapshot_id || 'n/a'}</div>
      <div><strong>QA pass:</strong> {metadata?.qa_pass === true ? 'true' : metadata?.qa_pass === false ? 'false' : 'n/a'}</div>
      <div><strong>Label valid:</strong> {metadata?.label_valid === true ? 'true' : metadata?.label_valid === false ? 'false' : 'n/a'}</div>
      <div><strong>Route truth:</strong> {metadata?.route_truth_status || 'n/a'}</div>
      <div><strong>Electrical truth:</strong> {metadata?.electrical_truth_status || 'n/a'}</div>
      <div className="mt-2 text-[#93a3bd]">{metadata?.source_truth_caveat || 'Representative topology only.'}</div>
      {metadata?.screening_label_not_operational_approval && (
        <div className="mt-2 font-bold text-[#ffe8bd]">Screening label, not operational approval.</div>
      )}
      {caveats.length > 0 && (
        <div className="mt-3 grid gap-1 text-[#93a3bd]">
          {caveats.map((caveat) => <div key={caveat}>- {caveat}</div>)}
        </div>
      )}
    </div>
  );
}

function severityForVoltage(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return 'unknown';
  if (parsed < 0.9) return 'violation';
  if (parsed < 0.95) return 'near';
  return 'safe';
}

function severityForLoading(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return 'unknown';
  if (parsed > 100) return 'violation';
  if (parsed > 85) return 'near';
  return 'safe';
}

function TruthStatusChip({ kind, label, detail }) {
  const meta = statusChipMeta(kind);
  return <AvailabilityChip label={label || meta.label} status={meta.status} detail={detail || meta.detail} />;
}

function StatusChipRow({ items = [] }) {
  const visible = items.filter(Boolean);
  if (!visible.length) return null;
  return (
    <div className="grid gap-3 md:grid-cols-3">
      {visible.map((item) => (
        <TruthStatusChip
          key={`${item.kind}-${item.label || ''}-${item.detail || ''}`}
          kind={item.kind}
          label={item.label}
          detail={item.detail}
        />
      ))}
    </div>
  );
}

function InspectorStat({ label, value, status = 'info' }) {
  const text = String(value ?? '').trim().toLowerCase();
  if (!text || text === 'n/a' || text === 'n/a kw' || text === 'n/a kvar' || text === 'n/a p.u.' || text === 'n/a %' || text === 'nan') {
    return null;
  }
  const palette = statusPalette(status);
  return (
    <div
      className="min-h-[82px] min-w-0 rounded-2xl border p-3 shadow-[0_10px_26px_rgba(0,0,0,0.18)] sm:min-h-[92px] sm:p-4"
      style={{ borderColor: `${palette.border}80`, backgroundColor: palette.bg }}
    >
      <div className="text-[9px] font-black uppercase leading-tight tracking-[0.16em] text-[#93a3bd] sm:text-[10px]">{label}</div>
      <div className="mt-2 min-w-0 break-words text-xl font-black leading-tight sm:mt-3 sm:text-2xl" style={{ color: palette.text }}>{value}</div>
    </div>
  );
}

function roleForAuth(auth) {
  return String(auth?.role || 'operator');
}

function isPublicGuestAuth(auth) {
  return auth?.authSource === 'public-guest'
    || String(auth?.token || '').startsWith('public-dashboard-guest-token');
}

function roleModeForAuth(auth) {
  const role = String(auth?.role || 'operator').toLowerCase();
  if (role.includes('ev')) return 'ev_operator';
  if (role.includes('research')) return 'researcher';
  if (role.includes('admin') && auth?.authSource !== 'local-dev') return 'admin';
  return 'grid_operator';
}

function resolveRoleMode(value, auth) {
  if (value && ROLE_MODES[value] && !ROLE_MODES[value].disabled) return value;
  const fromAuth = roleModeForAuth(auth);
  return ROLE_MODES[fromAuth]?.disabled ? 'grid_operator' : fromAuth;
}

function canUseRoleMode(roleMode, hasPermission) {
  if (roleMode === 'grid_operator') return hasPermission('read:dashboard') && hasPermission('read:grid');
  if (roleMode === 'ev_operator') return hasPermission('read:ev');
  if (roleMode === 'admin') return hasPermission('read:qa') && hasPermission('read:raw');
  if (roleMode === 'researcher') return hasPermission('*');
  return false;
}

function resolvePermittedRoleMode(value, auth, hasPermission) {
  const requested = resolveRoleMode(value, auth);
  if (canUseRoleMode(requested, hasPermission)) return requested;
  const fromAuth = roleModeForAuth(auth);
  if (canUseRoleMode(fromAuth, hasPermission)) return fromAuth;
  return hasPermission('read:ev') ? 'ev_operator' : 'grid_operator';
}

function roleModeFromUrl() {
  try {
    return new URLSearchParams(window.location.search).get('role');
  } catch {
    return null;
  }
}

function finalTwinUrlParam(name) {
  try {
    return new URLSearchParams(window.location.search).get(name);
  } catch {
    return null;
  }
}

function finalTwinVideoMode() {
  try {
    const params = new URLSearchParams(window.location.search);
    return ['video', 'presentation', 'clean'].some((key) => {
      const value = String(params.get(key) || '').toLowerCase();
      return ['1', 'true', 'yes', 'demo'].includes(value);
    });
  } catch {
    return false;
  }
}

function finalTwinUrlNumberParam(name, fallback = 0) {
  const parsed = Number(finalTwinUrlParam(name));
  return Number.isFinite(parsed) ? parsed : fallback;
}

function advisoryKindForDemoPreset(value) {
  const preset = normalizedDemoValue(value);
  if (preset === 'safe') return 'OK';
  if (preset === 'near') return 'CAUTIOUS';
  if (preset === 'violation_repaired') return 'REJECT';
  if (preset === 'violation_unrepaired' || preset === 'ood' || preset === 'high_uncertainty') return 'OOD';
  return null;
}

function writeFinalTwinUrlState(updates) {
  try {
    const url = new URL(window.location.href);
    Object.entries(updates || {}).forEach(([key, value]) => {
      if (value === null || value === undefined || value === '') {
        url.searchParams.delete(key);
      } else {
        url.searchParams.set(key, String(value));
      }
    });
    window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
  } catch {
    // URL sync is a demo convenience; ignore browser environments that disallow it.
  }
}

function writeRoleModeToUrl(roleMode) {
  writeFinalTwinUrlState({ role: roleMode });
}

function workspaceOptionsForRole(roleMode, hasPermission) {
  const keys = ROLE_WORKSPACES[roleMode] || ROLE_WORKSPACES.grid_operator;
  return keys
    .map((key) => WORKSPACE_CATALOG[key])
    .filter(Boolean)
    .filter((item) => !item.permission || hasPermission(item.permission));
}

function fieldLabelFor(label) {
  return registryFieldLabelFor(label);
}

function operatorObjectRequestForSelection(selection) {
  if (!selection) return null;
  if (selection.bus) {
    const bus = selection.bus;
    return {
      objectType: 'grid_node',
      objectId: bus.synthetic_bus_id || bus.electrical_node_id || bus.simbench_node_id,
    };
  }
  if (selection.edge) {
    const edge = selection.edge;
    const kind = String(edge.element_type || edge.edge_type || edge.cable_role || '').toLowerCase();
    return {
      objectType: kind.includes('transformer') ? 'transformer' : 'edge',
      objectId: edge.synthetic_cable_id || edge.electrical_edge_id || edge.edge_id || edge.line_ref,
    };
  }
  if (selection.transformer) {
    const transformer = selection.transformer;
    return {
      objectType: 'transformer',
      objectId: transformer.synthetic_transformer_link_id || transformer.transformer_id || transformer.trafo_ref,
    };
  }
  if (selection.asset) {
    const asset = selection.asset;
    const type = asset.asset_type === 'public_ev_station' ? 'ev_station' : 'service_terminal';
    return {
      objectType: type,
      objectId: asset.station_id || asset.asset_id || asset.synthetic_asset_placement_id || asset.synthetic_bus_id,
    };
  }
  if (selection.area) {
    return { objectType: 'area', objectId: selection.area.region_key || selection.area.secondary_area_id };
  }
  return null;
}

function scenarioHasSolvedPfReplay(scenarioLoad) {
  return Boolean(
    (scenarioLoad?.bus_step_results || []).length
    || (scenarioLoad?.line_step_results || []).length
    || (scenarioLoad?.trafo_step_results || []).length
    || (scenarioLoad?.raw_tables?.pf_node_labels || []).length
    || (scenarioLoad?.raw_tables?.pf_edge_labels || []).length,
  );
}

function scenarioCoveragePriority(status) {
  return {
    support_backed: 5,
    support_partial: 10,
    summary_only: 20,
    opf_proxy_control: 30,
    static_topology_only: 40,
    soft_or_proxy_pf: 50,
    unsolved_or_invalid_pf: 90,
    ambiguous: 95,
    unresolved: 96,
    index_missing: 97,
  }[String(status || '')] ?? 80;
}

function scenarioCoverageSourceKind(status) {
  return {
    support_backed: 'support backed',
    support_partial: 'support partial',
    summary_only: 'summary only',
    opf_proxy_control: 'opf proxy',
    static_topology_only: 'static topology',
    soft_or_proxy_pf: 'soft/proxy pf',
    unsolved_or_invalid_pf: 'unsolved pf',
    ambiguous: 'requires full scenario id',
    unresolved: 'unavailable',
    index_missing: 'missing support coverage',
  }[String(status || '')] || null;
}

function scenarioCoverageLabel(status) {
  return {
    support_backed: 'Support-backed',
    support_partial: 'Support partial',
    summary_only: 'Summary only',
    opf_proxy_control: 'OPF proxy',
    static_topology_only: 'Static only',
    soft_or_proxy_pf: 'Proxy/partial',
    unsolved_or_invalid_pf: 'Unsolved/invalid',
    ambiguous: 'Ambiguous',
    unresolved: 'Unresolved',
    index_missing: 'Coverage missing',
  }[String(status || '')] || 'Coverage unknown';
}

const SCENARIO_FILTER_DEFAULTS = {
  search: '',
  readiness: 'dashboard_primary',
  evBucket: 'all',
  areaStress: 'all',
  scenarioStress: 'all',
  scenarioClass: 'all',
  familyType: 'all',
};

const SCENARIO_STRESS_BUCKETS = ['0', '0-1', '1-5', '5-10', '10-25', '25-50', '50-100', '100+'];
const EV_COUNT_BUCKETS = ['0', '1', '2-3', '4-5', '6-10', '11+'];

function scenarioFilterValue(value, fallback = '') {
  return String(value ?? fallback ?? '').trim();
}

function scenarioMatchesCleanFilters(scenario, coverage, filters = SCENARIO_FILTER_DEFAULTS, options = {}) {
  const trainingBundle = Boolean(options.trainingBundle);
  const search = String(filters.search || '').trim().toLowerCase();
  if (search) {
    const searchable = [
      scenario?.scenario_id,
      scenario?.safe_scenario_id,
      scenario?.scenario_family,
      scenario?.overall_tier,
      scenario?.primary_class,
      scenario?.region_key,
      coverage?.resolved_scenario_id,
      coverage?.safe_scenario_id,
      coverage?.scenario_family,
      coverage?.status,
      coverage?.scenario_truth_status,
      coverage?.data_readiness,
      coverage?.family_type,
      coverage?.opf_scenario_id,
    ]
      .filter((value) => value !== null && value !== undefined)
      .map((value) => String(value).toLowerCase());
    if (!searchable.some((value) => value.includes(search))) return false;
  }
  if (trainingBundle) return true;
  const readiness = filters.readiness || SCENARIO_FILTER_DEFAULTS.readiness;
  if (readiness === 'dashboard_primary' && coverage && !coverage.dashboard_primary) return false;
  if (readiness === 'dashboard_primary' && !coverage) return false;
  if (readiness === 'live_advisory_ready' && !coverage?.live_advisory_ready) return false;
  if (readiness === 'summary_research_only' && !coverage?.summary_research_only) return false;
  if (readiness === 'opf_bridge_candidate' && !coverage?.opf_bridge_candidate) return false;
  if (readiness === 'all_admin' && coverage?.status === 'ambiguous') return false;
  if (filters.evBucket !== 'all' && scenarioFilterValue(coverage?.ev_count_bucket) !== filters.evBucket) return false;
  if (filters.areaStress !== 'all' && scenarioFilterValue(coverage?.area_avg_stress_bucket) !== filters.areaStress) return false;
  if (filters.scenarioStress !== 'all' && scenarioFilterValue(coverage?.scenario_stress_bucket) !== filters.scenarioStress) return false;
  if (filters.scenarioClass !== 'all') {
    const klass = scenarioFilterValue(coverage?.primary_class || scenario?.primary_class).toUpperCase();
    if (klass !== filters.scenarioClass) return false;
  }
  if (filters.familyType !== 'all' && scenarioFilterValue(coverage?.family_type) !== filters.familyType) return false;
  return true;
}

function coverageForScenario(coverageMap, scenario) {
  if (!coverageMap || !scenario) return null;
  return coverageMap.get(scenario.scenario_id)
    || coverageMap.get(scenario.safe_scenario_id)
    || (Object.prototype.hasOwnProperty.call(scenario, 'dashboard_primary') ? scenario : null);
}

function compareScenariosByCoverage(a, b, coverageMap, options = {}) {
  const coverageA = coverageForScenario(coverageMap, a);
  const coverageB = coverageForScenario(coverageMap, b);
  const primaryDiff = Number(Boolean(coverageB?.dashboard_primary)) - Number(Boolean(coverageA?.dashboard_primary));
  if (primaryDiff) return primaryDiff;
  const advisoryDiff = Number(Boolean(coverageB?.live_advisory_ready)) - Number(Boolean(coverageA?.live_advisory_ready));
  if (advisoryDiff) return advisoryDiff;
  const opfDiff = Number(Boolean(coverageB?.opf_bridge_candidate)) - Number(Boolean(coverageA?.opf_bridge_candidate));
  if (opfDiff) return opfDiff;
  const evDiff = Number(coverageB?.ev_station_count || 0) - Number(coverageA?.ev_station_count || 0);
  if (evDiff) return evDiff;
  const areaStressDiff = Number(coverageB?.area_avg_stress_score || 0) - Number(coverageA?.area_avg_stress_score || 0);
  if (areaStressDiff) return areaStressDiff;
  const priorityDiff = scenarioCoveragePriority(coverageA?.status) - scenarioCoveragePriority(coverageB?.status);
  if (priorityDiff) return priorityDiff;
  return compareScenariosByTruth(a, b, options);
}

function scenarioChartSourceKindFor({ bundleKey, scenarioLoadStatus, scenarioLoadMatches, scenarioLoad, scenarioCoverage }) {
  const coverageKind = scenarioCoverageSourceKind(scenarioCoverage?.status);
  if (coverageKind && scenarioCoverage?.status !== 'support_backed') return coverageKind;
  if (bundleKey === 'empirical-balanced' && !(scenarioLoadStatus === 'loaded' && scenarioHasSolvedPfReplay(scenarioLoad))) return 'training diversity';
  if (scenarioCoverage?.status === 'support_backed') return 'support backed';
  if (scenarioLoadStatus === 'loaded' && scenarioLoadMatches && scenarioHasSolvedPfReplay(scenarioLoad)) return 'solved PF';
  if (scenarioLoadStatus === 'loaded' && scenarioLoadMatches) return 'scenario summary';
  if (scenarioLoadStatus === 'loading') return 'not loaded';
  if (scenarioLoadStatus === 'unavailable') return 'missing support api';
  return 'static topology';
}

function scenarioChartEmptyReasonFor({ bundleKey, scenarioLoadStatus, scenarioLoadError, scenarioResolutionNotice, scenarioCoverage, scenarioCoverageError }) {
  if (scenarioCoverage?.status === 'ambiguous') return scenarioCoverage.message || 'Short scenario family is ambiguous; select a full scenario_id.';
  if (scenarioCoverage?.status === 'unresolved') return scenarioCoverage.message || 'Scenario was not found in the support coverage index.';
  if (scenarioCoverage?.status === 'index_missing') return scenarioCoverage.message || 'PF support coverage index is missing. Run scripts/build_pf_support_coverage_index.py.';
  if (scenarioCoverage?.status === 'summary_only') return 'Scenario summary labels are available, but detailed PF support chunks are not present locally for this region/scenario.';
  if (scenarioCoverage?.status === 'static_topology_only') return 'Static topology mode: map/placement is available, solved PF timeline is not.';
  if (scenarioCoverage?.status === 'support_partial') return scenarioCoverage.message || 'Support PF source is present, but one or more chart chunk groups are partial.';
  if (scenarioCoverage?.status === 'opf_proxy_control') return 'OPF/proxy/control case: treat repair/control fields separately from solved PF replay.';
  if (scenarioCoverage?.status === 'unsolved_or_invalid_pf') return scenarioCoverage.message || 'PF did not converge, labels failed QA, or required physics outputs are missing.';
  if (scenarioCoverageError) return scenarioCoverageError;
  if (scenarioResolutionNotice?.status === 'unresolved') return scenarioResolutionNotice.warning;
  if (scenarioResolutionNotice?.ambiguity) return scenarioResolutionNotice.warning;
  if (bundleKey === 'empirical-balanced') {
    return 'Empirical-balanced is a training/scenario diversity bundle. Solved PF charts require a live support PF payload for the selected full scenario_id.';
  }
  if (scenarioLoadStatus === 'unavailable') {
    return `PF payload not loaded for this region/scenario. Start support API or choose demo=chart-ready. ${scenarioLoadError || ''}`.trim();
  }
  if (scenarioLoadStatus === 'loading') return 'PF payload is still loading.';
  return 'Static topology mode: map/placement is available, solved PF timeline is not.';
}

function bundleTruthStateFor({ bundleKey, bundleInfo, summary, scenarioLoadStatus, scenarioLoad, scenarioLoadMatches, scenarioLoadError, advisoryResult }) {
  const supportLoaded = scenarioLoadStatus === 'loaded' && scenarioLoadMatches;
  const solvedPf = supportLoaded && scenarioHasSolvedPfReplay(scenarioLoad);
  const training = bundleKey === 'empirical-balanced' || bundleInfo?.training_diversity_bundle;
  const staticOnly = training && !solvedPf;
  let title = bundleInfo?.truthLabel || 'Dashboard bundle truth';
  let detail = bundleInfo?.truthDetail || summary?.source_truth_caveat || 'Source mode is determined from the active bundle and API payload.';
  let kind = training ? 'training diversity' : 'scenario summary';

  if (bundleKey === 'v3' && solvedPf) {
    title = 'V3 Physical + support API - solved PF replay available';
    detail = 'Static V3 physical bundle is active and the selected scenario PF payload is loaded from the support API/local chunk.';
    kind = 'solved PF';
  } else if (bundleKey === 'v3' && scenarioLoadStatus === 'unavailable') {
    title = 'V3 Physical static bundle - PF replay not loaded';
    detail = `Map, topology, placement, and scenario summaries are available. Detailed PF charts require support API payloads. ${scenarioLoadError || ''}`.trim();
    kind = 'missing support api';
  } else if (training) {
    title = solvedPf
      ? 'Empirical Balanced + support payload - solved PF replay available'
      : 'Empirical Balanced - training/scenario diversity bundle';
    detail = solvedPf
      ? 'This empirical-balanced selection has a support-backed PF payload loaded; charts are labeled with that support source.'
      : 'Use this bundle for training/scenario diversity evidence. It must not be presented as solved PF dashboard truth without a support payload.';
    kind = solvedPf ? 'support api' : 'training diversity';
  }

  return {
    title,
    detail,
    kind,
    bundle_truth_mode: bundleInfo?.bundle_truth_mode || bundleKey,
    source_kind: bundleInfo?.source_kind || 'static_dashboard_bundle',
    pf_support_mode: solvedPf ? 'support_api_loaded' : scenarioLoadStatus === 'loading' ? 'loading' : scenarioLoadStatus === 'unavailable' ? 'missing_support_api' : bundleInfo?.pf_support_mode || 'unknown',
    solved_pf_available: solvedPf,
    static_topology_only: staticOnly || (!solvedPf && scenarioLoadStatus !== 'loaded'),
    training_diversity_bundle: training,
    fixture_advisory: Boolean(advisoryResult?.fixture_kind || advisoryResult?.metadata?.source_fixture),
  };
}

function BundleTruthNotice({ bundleKey, bundleInfo, summary, scenarioLoadStatus, scenarioLoad, scenarioLoadMatches, scenarioLoadError, scenarioResolutionNotice, advisoryResult, demoPreset, activeDemoPreset, videoMode = false }) {
  const truth = bundleTruthStateFor({
    bundleKey,
    bundleInfo,
    summary,
    scenarioLoadStatus,
    scenarioLoad,
    scenarioLoadMatches,
    scenarioLoadError,
    advisoryResult,
  });
  const palette = statusPalette(statusChipMeta(truth.kind).status);
  const demoLabel = demoPresetDisplayLabel(demoPreset, activeDemoPreset);
  return (
    <div
      className="mt-4 rounded-2xl border p-4 text-xs leading-relaxed"
      style={{ borderColor: `${palette.border}55`, backgroundColor: `${palette.border}14`, color: palette.text }}
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="font-black uppercase tracking-[0.16em]">{videoMode ? 'Demo source state' : 'Bundle truth contract'}</div>
          <div className="mt-1 text-sm font-black text-[#eaffff]">
            {videoMode && demoLabel ? demoLabel : truth.title}
          </div>
          {!videoMode && <div className="mt-2 max-w-5xl text-[#c8d0e6]">{truth.detail}</div>}
          {!videoMode && scenarioResolutionNotice?.warning && (
            <div className="mt-2 rounded-xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 px-3 py-2 text-[#ffe8bd]">
              {scenarioResolutionNotice.warning}
            </div>
          )}
        </div>
        <div className="flex flex-wrap gap-2 lg:justify-end">
          {demoLabel && <DataSourceChip kind="support api" label={demoLabel} detail={activeDemoPreset?.sourceMode || 'Pinned demo route state.'} />}
          <DataSourceChip kind={truth.kind} />
          <DataSourceChip kind={truth.solved_pf_available ? 'support api' : truth.static_topology_only ? 'static topology' : 'partial'} label={truth.pf_support_mode.replaceAll('_', ' ')} />
          {truth.training_diversity_bundle && <DataSourceChip kind="training diversity" />}
          {truth.fixture_advisory && <DataSourceChip kind="fixture" label="Fixture advisory" />}
        </div>
      </div>
      {!videoMode && (
        <div className="mt-3 grid gap-2 text-[10px] md:grid-cols-4">
          <div><strong>bundle_truth_mode:</strong> {truth.bundle_truth_mode}</div>
          <div><strong>source_kind:</strong> {truth.source_kind}</div>
          <div><strong>solved_pf_available:</strong> {String(truth.solved_pf_available)}</div>
          <div><strong>static_topology_only:</strong> {String(truth.static_topology_only)}</div>
        </div>
      )}
    </div>
  );
}

function ObjectAvailabilityBadge({ detail }) {
  if (!detail) return null;
  const availability = detail.availability || {};
  const truth = detail.bundle_truth_status || {};
  const apiUnavailable = Boolean(availability.api_unavailable);
  const color = apiUnavailable || availability.object_found === false ? '#f59e0b' : truth.has_local_pf_labels === false ? '#f59e0b' : '#22c55e';
  return (
    <div
      className="rounded-2xl border p-3 text-xs leading-relaxed"
      style={{ borderColor: `${color}66`, backgroundColor: `${color}12`, color: color === '#f59e0b' ? '#ffe8bd' : '#dfe2eb' }}
    >
      <div className="font-black uppercase tracking-[0.16em]">{truth.label || 'Object inspector'}</div>
      <div className="mt-1 text-[#c8d0e6]">
        {apiUnavailable
          ? 'Live PF/object details need the local support server. The dashboard can still show static map fields.'
          : availability.object_found === false
          ? 'Object not found in the server-side topology tables.'
          : 'Missing individual fields are hidden; section counts show what is actually available.'}
      </div>
      {apiUnavailable && (
        <div className="mt-3 rounded-xl border border-[#f59e0b]/25 bg-[#0b111a] p-3 font-mono text-[10px] text-[#ffe8bd]">
          python scripts/serve_pf_surrogate_dashboard.py --port 5178
        </div>
      )}
      {!apiUnavailable && availability.source_caveat && (
        <div className="mt-2 text-[#ffe8bd]">{availability.source_caveat}</div>
      )}
      {!apiUnavailable && availability.scenario_error && (
        <div className="mt-2 text-[#ffe8bd]">Scenario detail unavailable: {availability.scenario_error}</div>
      )}
    </div>
  );
}

function ServerFieldCard({ group }) {
  if (!group?.fields?.length) return null;
  return (
    <section className="rounded-2xl border border-[#424655]/35 bg-[#101722] p-4">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#93a3bd]">{group.title}</div>
        <div className="rounded-full border border-[#60a5fa]/25 bg-[#60a5fa]/10 px-2 py-1 text-[9px] font-black uppercase tracking-[0.14em] text-[#dbeafe]">
          {number(group.fields?.length)} fields
        </div>
      </div>
      <div className="grid gap-2">
        {(group.fields || []).map((field) => (
          <div key={field.key} className="grid min-w-0 grid-cols-[minmax(104px,0.8fr)_minmax(0,1.4fr)] gap-3 border-t border-[#253044]/70 pt-2 text-xs first:border-t-0 first:pt-0">
            <span className="text-[#93a3bd]">{field.label}</span>
            <span className="min-w-0 break-words font-semibold text-[#eaffff] [overflow-wrap:anywhere]">
              {String(field.value)}
              {field.unit ? ` ${field.unit}` : ''}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

const SERVER_PAGE_ORDER = [
  ['summary', 'Summary'],
  ['station', 'Station'],
  ['readings', 'Readings'],
  ['network', 'Network'],
  ['simulation', 'Simulation'],
  ['provenance', 'Provenance'],
  ['raw', 'Raw'],
];

function serverGroupMap(detail) {
  return Object.fromEntries((detail?.field_groups || []).map((group) => [group.id, group]));
}

function availableServerPages(detail, canReadRaw = false) {
  const groups = serverGroupMap(detail);
  const series = detail?.series || {};
  const pages = ['summary'];
  if (groups.ev_station || groups.identity) pages.push('station');
  if (groups.readings || series.voltage?.length || series.load?.length) pages.push('readings');
  if (groups.network || series.loading?.length) pages.push('network');
  if (groups.simulation) pages.push('simulation');
  if (groups.provenance) pages.push('provenance');
  if (canReadRaw && detail?.raw_records) pages.push('raw');
  return SERVER_PAGE_ORDER.filter(([key]) => pages.includes(key));
}

function InspectorPageNav({ pages, active, onChange }) {
  return (
    <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-3">
      <label className="block text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]" htmlFor="server-inspector-page">
        Detail page
      </label>
      <select
        id="server-inspector-page"
        value={active}
        onChange={(event) => onChange(event.target.value)}
        className="mt-2 min-h-11 w-full rounded-xl border border-[#424655]/45 bg-[#0b111a] px-3 py-2 text-sm font-bold text-[#eaffff] outline-none focus:border-[#60a5fa]"
      >
        {pages.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
      <div className="mt-3 flex flex-wrap gap-2">
        {pages.map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => onChange(key)}
            className={`min-h-11 rounded-xl border px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] transition-colors ${
              active === key
                ? 'border-[#60a5fa]/60 bg-[#60a5fa]/20 text-[#dbeafe]'
                : 'border-[#424655]/40 bg-[#0d1117] text-[#93a3bd] hover:border-[#60a5fa]/40 hover:text-[#dfe2eb]'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}

function ServerSeriesCharts({ detail, activeStep = 0, mode = 'readings' }) {
  const series = detail?.series || {};
  if (mode === 'network') {
    return (
      <DataProfileChart
        title="Server-matched loading profile"
        series={(series.loading || []).map((row) => ({ step: row.step, active_power_kw: row.loading_percent }))}
        activeStep={activeStep}
        valueKey="active_power_kw"
        unit="%"
        color="#f59e0b"
        noDataReason="No edge or transformer loading series matched this clicked object."
      />
    );
  }
  return (
    <div className="grid gap-3">
      <DataProfileChart
        title="Server-matched voltage profile"
        series={(series.voltage || []).map((row) => ({ step: row.step, active_power_kw: row.vm_pu }))}
        activeStep={activeStep}
        valueKey="active_power_kw"
        unit="p.u."
        color="#60a5fa"
        noDataReason="No solved voltage series matched this clicked object."
      />
      <DataProfileChart
        title="Server-matched active load profile"
        series={series.load || []}
        activeStep={activeStep}
        valueKey="active_power_kw"
        unit="kW"
        color="#fb7185"
        noDataReason="No station-specific load series exists for this object in the selected scenario."
      />
    </div>
  );
}

function ServerSummaryPage({ detail }) {
  const availability = detail?.availability || {};
  const series = detail?.series || {};
  const groups = detail?.field_groups || [];
  return (
    <div className="mt-4 grid gap-3">
      <div className="grid grid-cols-2 gap-3 text-xs">
        <InspectorStat label="Object" value={detail?.object_type?.replaceAll('_', ' ')} status="info" />
        <InspectorStat label="Source table" value={availability.source_table} status="info" />
        <InspectorStat label="Scenario loaded" value={availability.scenario_loaded ? 'yes' : 'no'} status={availability.scenario_loaded ? 'safe' : 'near'} />
        <InspectorStat label="Sections" value={number(groups.length)} status="safe" />
        <InspectorStat label="Voltage points" value={number(series.voltage?.length)} status={series.voltage?.length ? 'safe' : 'unknown'} />
        <InspectorStat label="Load points" value={number(series.load?.length)} status={series.load?.length ? 'safe' : 'near'} />
      </div>
      {series.load?.length === 0 && (
        <div className="rounded-2xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
          This clicked object has no direct station-specific load time series in the selected scenario. The dashboard may still show bus voltage and assigned EV capacity, but it should not invent a charging-session load trace.
        </div>
      )}
      <div className="rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs leading-relaxed text-[#c8d0e6]">
        <div className="font-black uppercase tracking-[0.16em] text-[#93a3bd]">How to read this inspector</div>
        <p className="mt-2">
          Summary is intentionally short. Use the page selector above for Station identity, PF readings, network context,
          simulation readiness, provenance, and restricted source inspection when your role can access it.
        </p>
      </div>
    </div>
  );
}

function ServerRawRecordsPanel({ detail }) {
  const [rawViewer, setRawViewer] = useState(null);
  const raw = detail?.raw_records;
  if (!raw) {
    return (
      <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-sm text-[#93a3bd]">
        Source inspection is restricted for this role.
      </div>
    );
  }
  return (
    <div className="mt-4 grid gap-3">
      <RawActionGrid
        title="Server source inspection"
        onOpen={setRawViewer}
        items={[
          {
            title: 'Server topology record',
            label: 'Open topology row',
            records: raw.topology_record ? [raw.topology_record] : [],
            maxRows: 1,
            description: 'The server-side normalized source row matched to this clicked object.',
          },
          {
            title: 'Current-step matched rows',
            label: 'Open current step rows',
            records: raw.current_step_rows ? [raw.current_step_rows] : [],
            maxRows: 1,
            description: 'The current time-step records used for the visible PF readings.',
          },
          {
            title: 'Full match counts',
            label: 'Open match counts',
            records: raw.full_match_counts ? [raw.full_match_counts] : [],
            maxRows: 1,
            description: 'Counts that explain which raw tables had records for this object.',
          },
        ]}
      />
      <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
    </div>
  );
}

function ServerObjectInspector({ detail, status, currentStep = 0, canReadRaw = false }) {
  const [activePage, setActivePage] = useState('summary');
  if (status === 'loading') {
    return (
      <div className="mt-4 rounded-2xl border border-[#60a5fa]/30 bg-[#60a5fa]/10 p-4 text-xs text-[#dbeafe]">
        Loading role-aware object details...
      </div>
    );
  }
  if (!detail) return null;
  const availability = detail.availability || {};
  const groups = serverGroupMap(detail);
  const pages = availableServerPages(detail, canReadRaw);
  const validActivePage = pages.some(([key]) => key === activePage) ? activePage : pages[0]?.[0] || 'summary';
  const apiUnavailable = Boolean(availability.api_unavailable);
  return (
    <div className="mt-4">
      <ObjectAvailabilityBadge detail={detail} />
      {apiUnavailable ? (
        <div className="mt-4 rounded-2xl border border-[#f59e0b]/30 bg-[#101722] p-4 text-sm leading-relaxed text-[#ffe8bd]">
          Static station/map fields remain available below. Start the PF support API or use the Docker stack to unlock solved readings and server-matched object pages.
        </div>
      ) : (
        <>
          <InspectorPageNav pages={pages} active={validActivePage} onChange={setActivePage} />
          {validActivePage === 'summary' && <ServerSummaryPage detail={detail} />}
          {validActivePage === 'station' && (
            <div className="mt-4 grid gap-3">
              <ServerFieldCard group={groups.identity} />
              <ServerFieldCard group={groups.ev_station} />
            </div>
          )}
          {validActivePage === 'readings' && (
            <div className="mt-4 grid gap-3">
              <ServerFieldCard group={groups.readings} />
              <ServerSeriesCharts detail={detail} activeStep={currentStep} mode="readings" />
            </div>
          )}
          {validActivePage === 'network' && (
            <div className="mt-4 grid gap-3">
              <ServerFieldCard group={groups.network} />
              <ServerSeriesCharts detail={detail} activeStep={currentStep} mode="network" />
            </div>
          )}
          {validActivePage === 'simulation' && <div className="mt-4"><ServerFieldCard group={groups.simulation} /></div>}
          {validActivePage === 'provenance' && <div className="mt-4"><ServerFieldCard group={groups.provenance} /></div>}
          {validActivePage === 'raw' && <ServerRawRecordsPanel detail={detail} />}
        </>
      )}
    </div>
  );
}

function OpfStatusPanel({ opfStatus }) {
  const status = opfStatus || {};
  const enabled = Boolean(status.opf_controls_enabled);
  const color = enabled ? '#22c55e' : '#f59e0b';
  return (
    <section className="rounded-3xl border p-5" style={{ borderColor: `${color}55`, backgroundColor: `${color}12` }}>
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em]" style={{ color: enabled ? '#bbf7d0' : '#ffe8bd' }}>
            OPF overlay status
          </div>
          <div className="mt-2 text-lg font-black text-[#eaffff]">{status.operator_label || 'OPF status unavailable'}</div>
          <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#c8d0e6]">
            {status.caveat || 'Validated OPF overlays have not been discovered by the local PF support server.'}
          </p>
        </div>
        <div className="rounded-2xl border border-[#424655]/35 bg-[#111620] px-4 py-3 text-xs text-[#c8d0e6]">
          <div><strong>Status:</strong> {status.status || 'disabled'}</div>
          <div><strong>Validated folders:</strong> {number(status.validated_worker_overlays?.folder_count)}</div>
          <div><strong>Aggregated files:</strong> {number(status.aggregated?.file_count)}</div>
          <div><strong>Canary diagnostics:</strong> {number(status.canary_diagnostics?.folder_count)}</div>
        </div>
      </div>
      <button
        type="button"
        disabled={!enabled}
        className={`mt-4 rounded-xl border px-4 py-2 text-[10px] font-black uppercase tracking-[0.16em] ${
          enabled
            ? 'border-[#22c55e]/45 bg-[#22c55e]/15 text-[#bbf7d0]'
            : 'cursor-not-allowed border-[#f59e0b]/30 bg-[#111620] text-[#93a3bd]'
        }`}
      >
        {enabled ? 'Open OPF overlay' : 'OPF action disabled'}
      </button>
    </section>
  );
}

function LoadBars({ components = [] }) {
  const maxPeak = Math.max(1, ...components.map((row) => Number(row.peak_kw || 0)));
  return (
    <div className="mt-3 space-y-2">
      {components.map((row) => (
        <div key={`${row.component}-${row.simbench_node_id}`} className="space-y-1">
          <div className="flex justify-between gap-3 text-[10px] uppercase tracking-[0.12em] text-[#93a3bd]">
            <span>{String(row.component || 'load').replaceAll('_', ' ')}</span>
            <span>{number(row.peak_kw, 1)} kW peak</span>
          </div>
          <div className="h-2 rounded-full bg-[#253044]">
            <div
              className="h-2 rounded-full bg-[#fb7185]"
              style={{ width: `${Math.max(3, Math.min(100, (Number(row.peak_kw || 0) / maxPeak) * 100))}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function MixPills({ title, mix = {} }) {
  const entries = Object.entries(mix || {}).sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0));
  if (!entries.length) {
    return (
      <div className="rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3">
        <div className="text-[9px] font-black uppercase tracking-[0.15em] text-[#7f8aa3]">{title}</div>
        <div className="mt-2 text-xs text-[#93a3bd]">No mix fields recorded.</div>
      </div>
    );
  }
  return (
    <div className="rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3">
      <div className="text-[9px] font-black uppercase tracking-[0.15em] text-[#7f8aa3]">{title}</div>
      <div className="mt-2 flex flex-wrap gap-2">
        {entries.map(([key, value]) => (
          <span key={key} className="rounded-full border border-[#60a5fa]/25 bg-[#60a5fa]/10 px-2 py-1 text-[10px] font-bold text-[#dbeafe]">
            {String(key).replaceAll('_', ' ')}: {number(value)}
          </span>
        ))}
      </div>
    </div>
  );
}

function SessionReplayBlock({ trace, summary }) {
  if (!trace) return null;
  const sessionIds = summary?.session_ids || [];
  const previewIds = sessionIds.slice(0, 18);
  const rows = trace.sessionRows || [];
  const hasEvReplay = rows.length > 0;
  return (
    <details open={!trace.stationStrictMode} className="mt-4 rounded-2xl border border-[#22c55e]/25 bg-[#092217]/80 p-4">
      <summary className="cursor-pointer text-[10px] font-black uppercase tracking-[0.18em] text-[#bbf7d0]">
        EV session replay trace ({number(rows.length)} rows)
      </summary>
      <div className="mt-4 space-y-3">
        {trace.stationStrictMode && (
          <div className="rounded-xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#ffe8bd]">
            Session IDs, source mixes, and use-case mixes are sparse replay evidence, not high-coverage station metadata. The station card above only uses fields with broad coverage; this section stays collapsed until you need trace evidence.
          </div>
        )}
        <div className="rounded-xl border border-[#22c55e]/20 bg-[#0d1117] p-3 text-xs leading-relaxed text-[#c8d0e6]">
          <div><strong>Trace level:</strong> {trace.trace_label || trace.trace_scope || 'n/a'}</div>
          <div><strong>Fallback:</strong> {trace.fallback ? 'PCC/area replay shown because this clicked marker has no direct solved injection row.' : 'Direct selected-node/PCC rows.'}</div>
          <div><strong>Session IDs:</strong> {number(summary?.session_id_count)}</div>
          <div><strong>Profile sources:</strong> {(summary?.profile_sources || []).join(', ') || 'n/a'}</div>
        </div>
        {hasEvReplay ? (
          <>
            <div className="grid gap-3">
              <MixPills title="Source dataset mix" mix={summary?.source_mix || summary?.source_dataset_mix} />
              <MixPills title="Use-case mix" mix={summary?.use_case_mix} />
              <MixPills title="Charger current mix" mix={summary?.charger_current_mix} />
            </div>
            <div className="rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3">
              <div className="text-[9px] font-black uppercase tracking-[0.15em] text-[#7f8aa3]">Session ID preview</div>
              <div className="mt-2 max-h-32 overflow-y-auto font-mono text-[10px] leading-relaxed text-[#dfe2eb]">
                {previewIds.length ? previewIds.map((id) => <div key={id}>{id}</div>) : <div className="text-[#93a3bd]">No session IDs decoded.</div>}
              </div>
              {sessionIds.length > previewIds.length && (
                <div className="mt-2 text-[10px] text-[#93a3bd]">
                  Showing {number(previewIds.length)} of {number(sessionIds.length)} IDs. The complete list is stored once in this replay trace so every time-step row does not duplicate the same long array.
                </div>
              )}
            </div>
          </>
        ) : (
          <div className="rounded-xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#ffe8bd]">
            This selected scenario has load rows for the clicked point/context, but no EV-session replay rows at this trace level.
          </div>
        )}
      </div>
    </details>
  );
}

function copyTextToClipboard(value) {
  const text = String(value ?? '');
  if (!text) return;
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).catch(() => {});
  }
}

function CopyFullValueButton({ value }) {
  if (!hasDisplayValue(value)) return null;
  return (
    <button
      type="button"
      onClick={() => copyTextToClipboard(value)}
      className="ml-2 inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-[#64748b]/30 bg-[#0b111a] text-[#93a3bd] transition-colors duration-200 hover:border-[#60a5fa]/60 hover:text-[#dbeafe] focus:border-[#60a5fa] focus:outline-none"
      title="Copy full value"
      aria-label="Copy full value"
    >
      <Copy size={13} strokeWidth={2.2} aria-hidden="true" />
    </button>
  );
}

function StationFieldRow({ label, fieldKey, value, unit, context }) {
  const formatted = fieldKey
    ? formatFieldValue(fieldKey, value, context)
    : {
      hidden: !hasDisplayValue(value),
      displayValue: value,
      fullValue: value,
      copyFullValue: false,
      tooltip: label,
      semanticChip: null,
      warning: null,
    };
  if (formatted.hidden) return null;
  const displayLabel = label || fieldLabelFor(fieldKey);
  return (
    <div className="grid min-w-0 grid-cols-[minmax(92px,0.7fr)_minmax(0,1.3fr)] gap-3 border-t border-[#253044]/70 pt-2 text-xs first:border-t-0 first:pt-0">
      <span className="text-[#93a3bd]" title={formatted.tooltip}>{displayLabel}</span>
      <span className="min-w-0 overflow-hidden break-words font-semibold text-[#eaffff] [overflow-wrap:anywhere]">
        <span title={formatted.fullValue}>{formatted.displayValue}{!fieldKey && unit ? ` ${unit}` : ''}</span>
        {formatted.copyFullValue && <CopyFullValueButton value={formatted.fullValue} />}
        {formatted.semanticChip && (
          <span className="mt-1 block rounded-full border border-[#22c55e]/25 bg-[#22c55e]/10 px-2 py-1 text-[10px] font-bold text-[#bbf7d0]">
            {formatted.semanticChip}
          </span>
        )}
        {formatted.warning && (
          <span className="mt-1 block rounded-full border border-[#f59e0b]/25 bg-[#f59e0b]/10 px-2 py-1 text-[10px] font-bold text-[#ffe8bd]">
            {formatted.warning}
          </span>
        )}
      </span>
    </div>
  );
}

function PopupLine({ label, value, unit }) {
  if (!hasDisplayValue(value)) return null;
  return (
    <div>
      <strong>{label}:</strong> {value}{unit ? ` ${unit}` : ''}
    </div>
  );
}

function isZeroLike(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && Math.abs(parsed) < 1e-9;
}

function publicStationBaseLoadLabel(asset) {
  if (!isPublicEvStation(asset)) return valueWithUnit(asset?.p_base_kw, 1, 'kW');
  const basePZero = isZeroLike(asset?.p_base_kw);
  const baseQZero = isZeroLike(asset?.q_base_kvar);
  const truth = String(asset?.placement_truth_status || '');
  if (basePZero && baseQZero && truth.includes('ev_load_point_not_base_premises_topology')) {
    return 'EV-only attachment; no premises base load modeled';
  }
  return valueWithUnit(asset?.p_base_kw, 1, 'kW');
}

function StationCoverageGroup({ title, children }) {
  const childArray = React.Children.toArray(children).filter(Boolean);
  if (!childArray.length) return null;
  return (
    <section className="rounded-2xl border border-[#424655]/35 bg-[#101722] p-4">
      <div className="mb-3 text-[10px] font-black uppercase tracking-[0.18em] text-[#93a3bd]">{title}</div>
      <div className="grid gap-2">{childArray}</div>
    </section>
  );
}

function EVStationHighCoverageCard({ asset, areaDetail, selectedAssetScope, busResult, showPlacement = true, showSource = true }) {
  if (!asset || !isPublicEvStation(asset)) return null;
  const { metadata, connectors, connectorTypes, connectorCount, maxConnectorKw, totalDevices } = stationCoverageSummary(asset, areaDetail);
  const stationId = firstDisplayValue(metadata.station_id, asset.station_id, asset.asset_id);
  const lat = firstDisplayValue(metadata.latitude, asset.latitude, asset.y);
  const lon = firstDisplayValue(metadata.longitude, asset.longitude, asset.x);
  const coordinateText = hasDisplayValue(lat) && hasDisplayValue(lon) ? `${number(lat, 6)}, ${number(lon, 6)}` : null;
  const rawSources = firstDisplayValue(metadata.raw_sources, metadata.dt_source_system);
  const sourceLabel = rawSources ? String(rawSources).replaceAll('|', ' / ') : null;
  const connectorTypeText = connectorTypes.length ? connectorTypes.join(', ') : null;
  const traceLabel = selectedAssetScope?.trace_is_fallback
    ? 'Scenario/PCC fallback replay; not a station-session ledger'
    : selectedAssetScope?.trace_label;

  return (
    <section className="mt-4 rounded-3xl border border-[#22c55e]/25 bg-[#0b2118]/75 p-5">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">EV station high-coverage profile</div>
          <h3 className="mt-2 text-lg font-black text-[#eaffff]">
            {firstDisplayValue(metadata.name, stationId, 'Public EV station')}
          </h3>
          <p className="mt-2 max-w-2xl text-xs leading-relaxed text-[#c8d0e6]">
            Default station fields are limited to metadata and grid-placement columns with at least 80% coverage in the current inventory. Sparse rating and session-id fields stay out of this card.
          </p>
        </div>
        <div className="rounded-2xl border border-[#60a5fa]/30 bg-[#60a5fa]/10 px-4 py-3 text-xs text-[#dbeafe]">
          <div className="text-[9px] font-black uppercase tracking-[0.16em] text-[#93a3bd]">Coverage policy</div>
          <div className="mt-1 font-black">80%+ fields only</div>
        </div>
      </div>

      <div className="mt-4 grid gap-3">
        <StationCoverageGroup title="Station identity">
          <StationFieldRow fieldKey="station_id" value={stationId} context={{ objectType: 'public_ev_station', asset }} />
          <StationFieldRow label="Operator" value={metadata.operator} />
          <StationFieldRow label="Address" value={metadata.address} />
          <StationFieldRow label="Coordinates" value={coordinateText} />
          <StationFieldRow label="Total devices" value={totalDevices === null ? null : number(totalDevices, 0)} />
        </StationCoverageGroup>

        <StationCoverageGroup title="Connector summary">
          <StationFieldRow label="Connector rows" value={connectorCount ? number(connectorCount, 0) : null} />
          <StationFieldRow label="Connector types" value={connectorTypeText} />
          <StationFieldRow label="Max connector" value={maxConnectorKw === null ? null : number(maxConnectorKw, 1)} unit="kW" />
          <StationFieldRow label="Connector source" value={connectors.length ? 'Canonical connector list' : null} />
        </StationCoverageGroup>

        {showPlacement && (
          <StationCoverageGroup title="Grid/PCC placement">
            <StationFieldRow fieldKey="asset_id" value={asset.asset_id} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="asset_pcc_synthetic_bus_id" value={asset.asset_pcc_synthetic_bus_id} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="electrical_node_id" value={asset.electrical_node_id} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="synthetic_bus_id" value={asset.synthetic_bus_id} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="feeder_synthetic_bus_id" value={asset.feeder_synthetic_bus_id} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="assigned_kw" value={asset.assigned_kw} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="p_ev_capacity_kw" value={asset.p_ev_capacity_kw} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow fieldKey="p_base_kw" value={asset.p_base_kw} context={{ objectType: 'public_ev_station', asset }} />
            {!isZeroLike(asset.q_base_kvar) && <StationFieldRow label="Base Q" value={valueWithUnit(asset.q_base_kvar, 1, 'kvar')} />}
            <StationFieldRow label="Voltage level" value={valueWithUnit(firstDisplayValue(asset.vn_kv, asset.nominal_voltage_kv), 2, 'kV')} />
            <StationFieldRow fieldKey="vm_pu" value={busResult?.vm_pu} context={{ objectType: 'public_ev_station', asset }} />
          </StationCoverageGroup>
        )}

        {showSource && (
          <StationCoverageGroup title="Source and truth">
            <StationFieldRow label="Station source" value={sourceLabel} />
            <StationFieldRow label="Source file" value={metadata.dt_raw_file_name} />
            <StationFieldRow label="Tiles seen" value={metadata.tiles_seen} />
            <StationFieldRow fieldKey="placement_truth_status" value={asset.placement_truth_status} context={{ objectType: 'public_ev_station', asset }} />
            <StationFieldRow label="Topology truth" value={firstDisplayValue(asset.truth_status, asset.source_class)} />
            <StationFieldRow label="Confidence" value={asset.confidence} />
            <StationFieldRow label="Trace status" value={traceLabel} />
          </StationCoverageGroup>
        )}
      </div>
    </section>
  );
}

function ConnectorMetadataBlock({ asset, areaDetail }) {
  const metadata = stationMetadataForAsset(asset, areaDetail);
  const connectors = connectorRowsForAsset(asset, areaDetail);
  if (!metadata && !connectors.length) {
    if (isPublicEvStation(asset)) return null;
    return (
      <div className="mt-4 rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
        Connector metadata is unavailable in the current V3 payload for this clicked point.
      </div>
    );
  }
  const maxKw = Math.max(0, ...connectors.map(connectorPowerKw).filter((value) => value !== null));
  return (
    <details open className="mt-4 rounded-2xl border border-[#60a5fa]/25 bg-[#0c1f34]/70 p-4">
      <summary className="cursor-pointer text-[10px] font-black uppercase tracking-[0.18em] text-[#bfdbfe]">
        Connector detail ({number(connectors.length)})
      </summary>
      <div className="mt-4 grid gap-3">
        <div className="rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3 text-xs leading-relaxed text-[#dbeafe]">
          <div><strong>Canonical station row:</strong> {metadata ? 'linked' : 'not linked in this area payload'}</div>
          <div><strong>Max connector power:</strong> {maxKw ? `${number(maxKw, 1)} kW` : 'Unavailable in current V3 payload'}</div>
        </div>
        {connectors.length ? connectors.slice(0, 12).map((connector, index) => {
          const raw = connector.raw || {};
          const powerKw = connectorPowerKw(connector);
          const powerType = firstDisplayValue(connector.power_type, raw.power_type);
          const voltage = numberFromText(firstDisplayValue(connector.max_voltage, raw.max_voltage));
          const amperage = numberFromText(firstDisplayValue(connector.max_amperage, raw.max_amperage));
          return (
            <div key={`${asset?.asset_id}-connector-${index}`} className="rounded-xl border border-[#424655]/25 bg-[#101722] p-3 text-xs">
              <div className="font-black text-[#dffbff]">{connectorTypeLabel(connector) || 'connector'} {connector.status ? `- ${connector.status}` : ''}</div>
              <div className="mt-3 grid gap-2">
                <StationFieldRow label="Power" value={powerKw === null ? null : number(powerKw, 1)} unit="kW" />
                <StationFieldRow label="AC/DC" value={powerType} />
                <StationFieldRow label="Voltage" value={voltage === null ? null : number(voltage, 0)} unit="V" />
                <StationFieldRow label="Current" value={amperage === null ? null : number(amperage, 0)} unit="A" />
              </div>
            </div>
          );
        }) : (
          <div className="rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3 text-xs text-[#93a3bd]">
            Station row exists, but connector list is empty in the canonical source snapshot.
          </div>
        )}
      </div>
    </details>
  );
}

function AvailabilityChip({ label, status = 'info', detail }) {
  const palette = statusPalette(status);
  return (
    <div className="rounded-2xl border px-3 py-2 text-xs" style={{ borderColor: `${palette.border}66`, backgroundColor: palette.bg }}>
      <div className="font-black uppercase tracking-[0.14em]" style={{ color: palette.text }}>{label}</div>
      {detail && <div className="mt-1 leading-relaxed text-[#c8d0e6]">{detail}</div>}
    </div>
  );
}

function stationSessionStatus(trace, summary, stationTraceResponse = null) {
  const mode = stationTraceResponse?.mode;
  if (stationTraceResponse?.ledger_available) return { label: 'Station session ledger', status: 'safe', sourceKind: 'measured' };
  if (mode === 'not_loaded') return { label: 'Not loaded', status: 'loading' };
  if (mode === 'unavailable') return { label: 'Unavailable', status: 'missing' };
  const sessionCount = Number(summary?.session_id_count || 0);
  if (sessionCount > 0 && mode === 'scenario_session_ids') return { label: 'Scenario IDs only', status: 'partial' };
  if (mode === 'station_pcc_trace') return { label: 'Station/PCC trace only', status: 'partial', sourceKind: 'station/PCC trace' };
  if (mode === 'area_ev_trace_only') return { label: 'Area EV trace only', status: 'partial', sourceKind: 'area ev trace' };
  if (sessionCount > 0 && trace?.fallback) return { label: 'PCC trace only', status: 'partial' };
  if (sessionCount > 0) return { label: 'Scenario-derived', status: 'safe' };
  if (trace?.timeSeries?.length || trace?.rows?.length) return { label: 'PCC trace only', status: 'partial' };
  return { label: 'Not available', status: 'missing' };
}

const STATION_SESSION_TRACE_EXPLANATION = 'This chart shows station/PCC EV injection evidence for the selected scenario. It is not a complete observed per-car session ledger.';

function stationSessionModeCopy(status, stationTraceResponse) {
  if (stationTraceResponse?.ledger_available) {
    return {
      title: 'Station session ledger attached',
      detail: 'A normalized station/session timeline is attached for this station/scenario.',
      sourceKind: 'measured',
      sourceLabel: 'Ledger',
    };
  }
  const mode = stationTraceResponse?.mode;
  if (mode === 'area_ev_trace_only') {
    return {
      title: 'Scenario EV trace evidence',
      detail: 'No direct station/PCC replay row joined for this station, so the support API exposes area EV replay context only.',
      sourceKind: 'area ev trace',
      sourceLabel: 'Area EV fallback',
    };
  }
  if (mode === 'station_pcc_trace') {
    return {
      title: 'Station/PCC trace evidence',
      detail: 'The support API found station/PCC injection rows for the selected scenario.',
      sourceKind: 'station/PCC trace',
      sourceLabel: 'Station/PCC trace',
    };
  }
  if (mode === 'scenario_session_ids') {
    return {
      title: 'Scenario session IDs only',
      detail: 'Scenario rows include session identifiers, but they are not a complete observed station session ledger.',
      sourceKind: 'station/PCC trace',
      sourceLabel: 'Scenario IDs',
    };
  }
  if (mode === 'not_loaded') {
    return {
      title: 'Trace not loaded',
      detail: 'A full scenario_id is required before the support API can attach a station/session trace.',
      sourceKind: 'not loaded',
      sourceLabel: 'Not loaded',
    };
  }
  if (mode === 'unavailable') {
    return {
      title: 'Session trace unavailable',
      detail: stationTraceResponse?.message || 'No station/PCC replay rows or area EV replay rows are available for this selected scenario.',
      sourceKind: 'unavailable',
      sourceLabel: 'Unavailable',
    };
  }
  return {
    title: status.label,
    detail: stationTraceResponse?.message || 'The dashboard can show scenario trace evidence only when source rows are loaded.',
    sourceKind: status.sourceKind || 'partial',
    sourceLabel: status.label,
  };
}

function stationTraceMetrics(traceSeries = [], currentStep = 0) {
  const finiteRows = traceSeries
    .map((row, index) => ({
      ...row,
      index,
      step: Number(row.step ?? row.time_index ?? index),
      active_power_kw: finiteNumber(row.active_power_kw ?? row.p_ev_kw ?? row.p_kw),
      reactive_power_kvar: finiteNumber(row.reactive_power_kvar ?? row.q_ev_kvar ?? row.q_kvar),
    }))
    .filter((row) => row.active_power_kw !== null);
  if (!finiteRows.length) {
    return { currentKw: null, peakKw: null, energyKwh: null, finiteCount: 0, stepCount: traceSeries.length };
  }
  const activeIndex = nearestSeriesIndex(finiteRows, currentStep);
  const currentKw = finiteRows[activeIndex]?.active_power_kw ?? null;
  const peakKw = Math.max(...finiteRows.map((row) => row.active_power_kw));
  const energyKwh = finiteRows.reduce((sum, row) => sum + Math.max(0, Number(row.active_power_kw || 0)) * 0.5, 0);
  return { currentKw, peakKw, energyKwh, finiteCount: finiteRows.length, stepCount: traceSeries.length };
}

function StationSummaryPanel({ asset, areaDetail, selectedAssetScope, busResult, currentStep }) {
  return (
    <div className="grid gap-4">
      <EVStationHighCoverageCard
        asset={asset}
        areaDetail={areaDetail}
        selectedAssetScope={selectedAssetScope}
        busResult={busResult}
      />
      <section className="rounded-3xl border border-[#22c55e]/20 bg-[#092217]/65 p-5">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">Current operating posture</div>
        <div className="mt-4 grid gap-3 md:grid-cols-4">
          <AvailabilityChip
            label="Station risk"
            status={severityForVoltage(busResult?.vm_pu)}
            detail={`Bus voltage ${number(busResult?.vm_pu, 4)} p.u. at step ${Number(currentStep) + 1}`}
          />
          <AvailabilityChip
            label="Trace status"
            status={selectedAssetScope?.active_in_selected_scenario ? (selectedAssetScope?.trace_is_fallback ? 'near' : 'safe') : 'unknown'}
            detail={selectedAssetScope?.trace_label || selectedAssetScope?.no_data_reason || 'No trace loaded yet.'}
          />
          <AvailabilityChip
            label="Base-load model"
            status="info"
            detail={publicStationBaseLoadLabel(asset)}
          />
          <AvailabilityChip
            label="Scenario time"
            status="info"
            detail={`48-step replay, selected step ${Number(currentStep) + 1}`}
          />
        </div>
      </section>
    </div>
  );
}

function StationChartsPanel({ timeSeries, currentStep, selectedAssetScope, localNetwork, metricSeries, scenarioChartSourceKind, scenarioChartEmptyReason }) {
  const traceSourceKind = selectedAssetScope?.trace_is_fallback ? 'station/PCC trace' : 'scenario-derived';
  return (
    <div className="grid gap-4">
      <DataProfileChart
        title="48-step station/PCC EV load trace"
        series={timeSeries}
        activeStep={currentStep}
        color="#22c55e"
        noDataReason={selectedAssetScope?.no_data_reason}
        sourceKind={traceSourceKind}
        sourceLabel={selectedAssetScope?.trace_is_fallback ? 'PCC fallback' : 'Scenario trace'}
        sourceDetail={selectedAssetScope?.trace_label || selectedAssetScope?.no_data_reason}
      />
      <LocalNetworkCharts localNetwork={localNetwork} activeStep={currentStep} />
      <ScenarioCharts metrics={metricSeries} activeStep={currentStep} scopeLabel="Scenario-global" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
    </div>
  );
}

function StationMetricsPanel({ asset, selectedAssetScope, nodeStepLoad, busResult, localNetwork, load, areaDetail, stationTraceResponse }) {
  const assignedKw = finiteNumber(asset?.assigned_kw);
  const currentKw = finiteNumber(nodeStepLoad?.active_power_kw ?? selectedAssetScope?.current_p_kw);
  const utilization = assignedKw && currentKw !== null ? (currentKw / assignedKw) * 100 : null;
  const energyKwh = (selectedAssetScope?.p_kw_series || [])
    .reduce((sum, row) => sum + Math.max(0, Number(row.p_kw || 0)) * 0.5, 0);
  return (
    <div className="grid gap-4">
      <section className="rounded-3xl border border-[#424655]/35 bg-[#101722] p-5">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#93a3bd]">Station metrics</div>
        <div className="mt-4 grid grid-cols-2 gap-3 text-xs xl:grid-cols-4">
          <InspectorStat label="Assigned capacity" value={formatFieldValue('assigned_kw', asset?.assigned_kw, { objectType: 'public_ev_station' }).displayValue} status="safe" />
          <InspectorStat label="EV capacity" value={formatFieldValue('p_ev_capacity_kw', asset?.p_ev_capacity_kw, { objectType: 'public_ev_station' }).displayValue} status="safe" />
          <InspectorStat label="Current P" value={formatFieldValue('assigned_kw', currentKw, { objectType: 'public_ev_station' }).displayValue} status="info" />
          <InspectorStat label="Utilization" value={utilization === null ? 'n/a' : `${number(utilization, 1)}%`} status={utilization > 85 ? 'near' : 'safe'} />
          <InspectorStat label="Energy replay" value={`${number(energyKwh, 1)} kWh`} status="info" />
          <InspectorStat label="Bus voltage" value={formatFieldValue('vm_pu', busResult?.vm_pu, { objectType: 'public_ev_station' }).displayValue} status={severityForVoltage(busResult?.vm_pu)} />
          <InspectorStat label="Local loading" value={valueWithUnit(localNetwork?.local_critical_element?.loading_percent, 1, '%')} status={severityForLoading(localNetwork?.local_critical_element?.loading_percent)} />
          <InspectorStat label="Trace rows" value={number(selectedAssetScope?.trace_row_count)} status={selectedAssetScope?.trace_row_count ? 'safe' : 'unknown'} />
        </div>
      </section>
      <section className="rounded-3xl border border-[#424655]/35 bg-[#101722] p-5">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#93a3bd]">Data availability</div>
        <div className="mt-4 grid gap-3 md:grid-cols-3">
          <AvailabilityChip label="Asset scenarios" status="info" detail={`${number(load?.scenario_count ?? areaDetail?.table_counts?.labels)} scenario rows available in selected area context`} />
          <AvailabilityChip
            label="Station session ledger"
            status={stationTraceResponse?.ledger_available ? 'safe' : 'near'}
            detail={stationTraceResponse?.ledger_available
              ? 'A proven station/session/scenario/time-index ledger is joined.'
              : 'A station-level real session ledger is not joined to this station/scenario yet.'}
          />
          <AvailabilityChip label="PF replay" status={selectedAssetScope?.active_in_selected_scenario ? 'safe' : 'near'} detail={selectedAssetScope?.active_in_selected_scenario ? 'Station/PCC trace is available.' : selectedAssetScope?.no_data_reason} />
        </div>
      </section>
    </div>
  );
}

function StationSessionsPanel({ selectedAssetTrace, sessionSummary, stationTraceResponse, stationTraceStatus, stationTraceError, currentStep = 0, roleMode = 'ev_operator' }) {
  const status = stationSessionStatus(selectedAssetTrace, sessionSummary, stationTraceResponse);
  const traceSeries = selectedAssetTrace?.timeSeries || [];
  const modeCopy = stationSessionModeCopy(status, stationTraceResponse);
  const metrics = stationTraceMetrics(traceSeries, currentStep);
  const rowCounts = stationTraceResponse?.row_counts || {};
  const sessionIds = stationTraceResponse?.session_ids || sessionSummary?.session_ids || [];
  const isAdmin = roleMode === 'admin';
  const hasLedger = Boolean(stationTraceResponse?.ledger_available);
  const ledgerRows = stationTraceResponse?.sessions || [];
  const traceStatusKind = stationTraceResponse?.source_status || (stationTraceStatus === 'loading' ? 'not loaded' : status.sourceKind || 'partial');
  const ledgerKind = hasLedger ? 'measured' : 'requires station session timeline';
  const endpointKind = stationTraceError ? 'missing' : stationTraceStatus === 'loading' ? 'not loaded' : 'support api';
  const sourceDetail = stationTraceResponse?.truth_label || modeCopy.detail || STATION_SESSION_TRACE_EXPLANATION;
  return (
    <section className="rounded-3xl border border-[#22c55e]/20 bg-[#0b1b18]/75 p-5">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">Charging sessions</div>
          <h3 className="mt-2 text-lg font-black text-[#eaffff]">{modeCopy.title}</h3>
          <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#c8d0e6]">
            {hasLedger
              ? 'This chart and table use the proven station/session/scenario/time-index ledger for the selected station.'
              : STATION_SESSION_TRACE_EXPLANATION}
          </p>
          {!hasLedger && modeCopy.detail && (
            <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#93a3bd]">{modeCopy.detail}</p>
          )}
        </div>
        <div className="flex shrink-0 flex-col gap-2 lg:max-w-xs">
          <AvailabilityChip label="Session mode" status={status.status} detail={stationTraceResponse?.message || modeCopy.detail || status.label} />
          <div className="flex flex-wrap justify-start gap-2 lg:justify-end">
            <DataSourceChip kind={modeCopy.sourceKind} label={modeCopy.sourceLabel} detail={sourceDetail} />
            <DataSourceChip kind={ledgerKind} label={hasLedger ? 'Ledger attached' : 'No session ledger'} detail={hasLedger ? 'Full station timeline is available.' : 'station_session_timeline.parquet is not available or not joined.'} />
          </div>
        </div>
      </div>

      <div className="mt-4">
        <StatusChipRow
          items={[
            { kind: traceStatusKind, label: 'Trace source', detail: sourceDetail },
            { kind: ledgerKind, label: 'Session ledger', detail: hasLedger ? 'Full station timeline attached.' : 'Full station/session/scenario/time-index ledger is missing; no per-car rows are invented.' },
            { kind: endpointKind, label: 'Endpoint', detail: stationTraceError || `Trace endpoint status: ${stationTraceStatus || 'fallback'}` },
          ]}
        />
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 text-xs xl:grid-cols-4">
        <InspectorStat label="Current EV P" value={`${number(metrics.currentKw, 2)} kW`} status={metrics.currentKw === null ? 'missing' : 'info'} />
        <InspectorStat label="Peak EV P" value={`${number(metrics.peakKw, 2)} kW`} status={metrics.peakKw === null ? 'missing' : 'safe'} />
        <InspectorStat label="Scenario energy" value={`${number(metrics.energyKwh, 1)} kWh`} status={metrics.energyKwh === null ? 'missing' : 'info'} />
        <InspectorStat label="Trace steps" value={number(rowCounts.steps || metrics.stepCount)} status={(rowCounts.steps || metrics.stepCount) ? 'safe' : 'missing'} />
      </div>

      <DataProfileChart
        title="48-step EV trace evidence"
        series={traceSeries}
        activeStep={currentStep}
        color="#22c55e"
        yMaxHint={Math.max(...traceSeries.map((row) => Number(row.active_power_kw || 0)), 0)}
        noDataReason={stationTraceResponse?.message || 'No trace rows are loaded for this selected station/scenario.'}
        sourceKind={modeCopy.sourceKind}
        sourceLabel={modeCopy.sourceLabel}
        sourceDetail={sourceDetail}
      />

      {hasLedger && ledgerRows.length > 0 && (
        <div className="mt-4 overflow-x-auto rounded-2xl border border-[#22c55e]/20 bg-[#07130f] p-3">
          <div className="mb-3 text-[10px] font-black uppercase tracking-[0.16em] text-[#bbf7d0]">Joined session rows</div>
          <table className="w-full min-w-[760px] text-left text-xs">
            <thead className="text-[10px] uppercase tracking-[0.12em] text-[#93a3bd]">
              <tr>
                <th className="py-2">Session</th>
                <th>Step</th>
                <th>P kW</th>
                <th>Energy kWh</th>
                <th>Source label</th>
                <th>Join</th>
              </tr>
            </thead>
            <tbody>
              {ledgerRows.slice(0, 48).map((row, index) => (
                <tr key={`${row.session_id || row.session_ref || 'session'}-${row.time_index}-${index}`} className="border-t border-[#424655]/20 text-[#d7ffe5]">
                  <td className="py-2 font-mono text-[10px]">{row.session_id || row.session_ref || 'redacted'}</td>
                  <td>{Number(row.time_index) + 1}</td>
                  <td>{number(row.p_kw, 2)}</td>
                  <td>{number(row.energy_kwh, 2)}</td>
                  <td>{row.observed_or_synthetic || (row.scenario_derived ? 'scenario-derived' : 'unknown')}</td>
                  <td>{row.join_status || 'n/a'} ({number(row.confidence, 2)})</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <details className="mt-4 rounded-2xl border border-[#60a5fa]/20 bg-[#0b111a] p-4 text-xs text-[#c8d0e6]" open={isAdmin}>
        <summary className="cursor-pointer text-[10px] font-black uppercase tracking-[0.18em] text-[#bfdbfe]">Source details</summary>
        <div className="mt-4 grid gap-3 md:grid-cols-2">
          <div className="rounded-xl border border-[#424655]/25 bg-[#101722] p-3 leading-relaxed">
            <div><strong>Trace mode:</strong> {stationTraceResponse?.mode || selectedAssetTrace?.trace_scope || 'not loaded'}</div>
            <div><strong>Ledger status:</strong> {stationTraceResponse?.ledger_status || (hasLedger ? 'available' : 'missing')}</div>
            <div><strong>Truth label:</strong> {stationTraceResponse?.truth_label || 'Scenario trace evidence only'}</div>
            <div><strong>Session IDs recorded:</strong> {number(stationTraceResponse?.session_id_count ?? sessionSummary?.session_id_count)}</div>
          </div>
          <div className="rounded-xl border border-[#424655]/25 bg-[#101722] p-3 leading-relaxed">
            <div><strong>Direct rows:</strong> {number(rowCounts.direct_rows)}</div>
            <div><strong>Area EV rows:</strong> {number(rowCounts.area_ev_rows)}</div>
            <div><strong>Used rows:</strong> {number(rowCounts.used_rows)}</div>
            <div><strong>Finite steps:</strong> {number(metrics.finiteCount)} / {number(rowCounts.steps || metrics.stepCount)}</div>
            <div><strong>Eligible ledger rows:</strong> {number(stationTraceResponse?.join_diagnostics?.eligible_ledger_row_count)}</div>
            <div><strong>Join failures:</strong> {number(stationTraceResponse?.join_diagnostics?.failure_record_count)}</div>
          </div>
        </div>
        <div className="mt-3 rounded-xl border border-[#424655]/25 bg-[#101722] p-3 leading-relaxed text-[#93a3bd]">
          {stationTraceResponse?.message || modeCopy.detail || 'No endpoint message is attached.'}
        </div>

        {isAdmin ? (
          <div className="mt-3 grid gap-3">
            {sessionIds.length > 0 && (
              <div className="rounded-xl border border-[#fb7185]/20 bg-[#05070d] p-3">
                <div className="text-[9px] font-black uppercase tracking-[0.15em] text-[#fecdd3]">Admin raw session IDs from scenario rows</div>
                <div className="mt-2 max-h-36 overflow-y-auto font-mono text-[10px] leading-relaxed text-[#f8d5df]">
                  {sessionIds.slice(0, 80).map((id) => <div key={id}>{id}</div>)}
                </div>
              </div>
            )}
            {!hasLedger ? (
              <div className="rounded-xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-3 leading-relaxed text-[#ffe8bd]">
                <div className="font-black uppercase tracking-[0.14em]">Future ledger needed</div>
                <p className="mt-2">
                  Generate station_session_timeline.parquet with station_id, scenario_id, connector/session IDs, time_index,
                  p_kw/q_kvar, source_dataset, observed_or_synthetic, scenario_derived, confidence, and join_status before
                  claiming per-car sessions.
                </p>
              </div>
            ) : (
              <div className="rounded-xl border border-[#22c55e]/25 bg-[#22c55e]/10 p-3 leading-relaxed text-[#bbf7d0]">
                <div className="font-black uppercase tracking-[0.14em]">Ledger join accepted</div>
                <p className="mt-2">
                  Raw session and connector identifiers are visible in Admin. Operator responses use deterministic redacted session references.
                </p>
              </div>
            )}
          </div>
        ) : (
          <div className="mt-3 rounded-xl border border-[#424655]/25 bg-[#101722] p-3 leading-relaxed text-[#93a3bd]">
            Operator view summarizes trace source and coverage only. Raw session identifiers stay in Admin until a real station session ledger exists.
          </div>
        )}
      </details>
    </section>
  );
}

function advisoryStatusForVerdict(verdict) {
  const text = String(verdict || '').toUpperCase();
  if (text === 'OK' || text === 'SAFE') return 'safe';
  if (text === 'CAUTIOUS' || text === 'NEAR') return 'near';
  if (text === 'REJECT' || text === 'VIOLATION') return 'violation';
  return 'missing';
}

function maxRecommendedKw(advisory) {
  const values = advisory?.counter_offer?.recommended_max_ev_kw_by_time || advisory?.recommended_max_ev_kw_by_time || [];
  const finite = values.map(Number).filter(Number.isFinite);
  return finite.length ? Math.max(...finite) : null;
}

function advisoryFixtureKind(advisory) {
  return advisory?.fixture_kind || advisory?.metadata?.source_fixture || null;
}

function advisoryLiveSourceKind(advisory) {
  if (!advisory) return 'missing';
  if (advisoryFixtureKind(advisory)) return 'fixture';
  const fallbackState = String(advisory?.fallback?.state || advisory?.execution?.fallback_status || '').toLowerCase();
  if (fallbackState === 'queued') return 'opf/ac-pf fallback queued';
  if (fallbackState === 'running') return 'opf/ac-pf fallback solving';
  if (advisory.persisted_result || advisory.source_status === 'persisted live result') return 'persisted live result';
  if (advisory?.execution?.decision_source === 'physics_fallback' || advisory?.provenance?.decision_source === 'physics_fallback') {
    return 'validated opf/ac-pf fallback';
  }
  if (advisory.source_status === 'live advisory') {
    if (advisory.model_status === 'checkpoint_provisional' || advisory.provenance?.promotion_status === 'provisional') {
      return 'provisional surrogate';
    }
    return advisory.model_status === 'mock' || advisory.provenance?.model_status === 'mock' ? 'mock model' : 'live advisory';
  }
  return advisory.source_status || 'advisory';
}

function advisoryDisplaySourceLabel(advisory) {
  const kind = advisoryLiveSourceKind(advisory);
  if (kind === 'fixture') return 'Fixture';
  if (kind === 'opf/ac-pf fallback queued') return 'OPF/AC-PF fallback queued';
  if (kind === 'opf/ac-pf fallback solving') return 'OPF/AC-PF fallback solving';
  if (kind === 'validated opf/ac-pf fallback') return 'Validated OPF/AC-PF fallback';
  if (kind === 'persisted live result') return 'Persisted live result';
  if (kind === 'provisional surrogate') return 'Live API / provisional promoted PF surrogate';
  if (kind === 'mock model') return 'Live API / mock model';
  return 'Live advisory result';
}

function advisoryGateDetail(advisory, gateName) {
  const gate = advisory?.gates?.[gateName];
  if (!gate) return 'Unavailable until live advisory evaluation returns.';
  const reasons = Array.isArray(gate.reason_codes) && gate.reason_codes.length ? `; ${gate.reason_codes.join(', ')}` : '';
  return `${gate.status || 'unknown'}${reasons}`;
}

function advisoryGateStatus(advisory, gateName) {
  const status = advisory?.gates?.[gateName]?.status;
  if (status === 'pass') return 'safe';
  if (status === 'warn') return 'near';
  if (status === 'fail') return 'violation';
  return advisory?.verdict ? 'missing' : 'missing';
}

function AdminAdvisoryRawPanel({ advisoryContext, advisoryProposalMapping, advisoryResult, fallbackJob }) {
  const requestPayload = advisoryResult?.raw_request_body || advisoryProposalMapping?.proposal || null;
  const responsePayload = advisoryResult?.raw_response_body || (advisoryResult?.verdict ? advisoryResult : null);
  const metadata = {
    mapper_status: advisoryProposalMapping?.status || null,
    source_mode: advisoryProposalMapping?.source_mode || advisoryResult?.proposal_mapping?.source_mode || null,
    snapshot_id: advisoryProposalMapping?.snapshot_id || advisoryResult?.proposal_mapping?.snapshot_id || advisoryContext?.snapshot_id || null,
    sequence_id: advisoryProposalMapping?.sequence_id || advisoryResult?.proposal_mapping?.sequence_id || advisoryContext?.sequence_id || null,
    area_id: advisoryProposalMapping?.area_id || advisoryResult?.proposal_mapping?.area_id || advisoryContext?.area_id || advisoryContext?.secondary_area_id || null,
    model_status: advisoryResult?.model_status || advisoryResult?.provenance?.model_status || null,
    model_id: advisoryResult?.provenance?.model_id || null,
    adapter_kind: advisoryResult?.provenance?.adapter_kind || null,
    audit_id: advisoryResult?.audit_id || null,
    fallback_job_id: fallbackJob?.job_id || advisoryResult?.fallback?.job_id || null,
    fallback_parent_audit_id: fallbackJob?.parent_audit_id || advisoryResult?.fallback?.parent_audit_id || null,
    fallback_result_audit_id: fallbackJob?.result_audit_id || advisoryResult?.fallback?.result_audit_id || null,
    fallback_duration_seconds: fallbackJob?.duration_seconds || advisoryResult?.fallback?.runtime_seconds || null,
  };
  const blocks = [
    ['Raw advisory request body', requestPayload, 'Exact ProposalRequest sent, or ready to send, to /v1/proposals/evaluate.'],
    ['Raw advisory response body', responsePayload, 'Exact AdvisoryResponse returned by the advisory API after live evaluation.'],
    ['Redacted fallback request', fallbackJob?.request, 'Persisted request accepted by the dedicated OPF/AC-PF worker.'],
    ['Redacted fallback result', fallbackJob?.fallback_result || fallbackJob?.result, 'Exact worker result, validation states, and immutable source hashes.'],
    ['Fallback worker events', fallbackJob?.events, 'Append-only queue, solver, AC-PF validation, completion, or failure events.'],
    ['Model / snapshot / source metadata', metadata, 'Compact source metadata for admin QA and thesis evidence.'],
  ].filter(([, payload]) => payload);
  if (!blocks.length) return null;
  return (
    <div className="mt-4 grid gap-3">
      {blocks.map(([title, payload, description]) => {
        const json = JSON.stringify(payload, null, 2);
        return (
          <details key={title} className="rounded-2xl border border-[#fb7185]/25 bg-[#fb7185]/10 p-4 text-xs text-[#fecdd3]">
            <summary className="cursor-pointer font-black uppercase tracking-[0.14em]">{title}</summary>
            <div className="mt-3 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <p className="max-w-3xl leading-relaxed text-[#f8d5df]">{description}</p>
              <button
                type="button"
                onClick={() => copyTextToClipboard(json)}
                className="min-h-10 rounded-xl border border-[#fb7185]/40 bg-[#0b111a] px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#fecdd3] hover:border-[#fb7185]/70"
              >
                Copy JSON
              </button>
            </div>
            <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-[#fb7185]/20 bg-[#05070d] p-3 text-[11px] leading-relaxed text-[#f8d5df]">
              {json}
            </pre>
          </details>
        );
      })}
    </div>
  );
}

function EvCompanyScheduleIntakePanel({
  advisoryProposalMapping,
  advisoryStatus,
  onEvaluate,
}) {
  const [jsonText, setJsonText] = useState('');
  const [intakeError, setIntakeError] = useState('');
  const [copied, setCopied] = useState(false);
  const canBuild = Boolean(advisoryProposalMapping?.safe_to_evaluate && advisoryProposalMapping?.proposal);

  useEffect(() => {
    if (!canBuild) {
      setJsonText('');
      setIntakeError('');
      return;
    }
    try {
      const request = buildEvCompanyScheduleRequest(advisoryProposalMapping, {
        request_id: 'presentation-schedule-001',
        client_id: 'ev-company-demo',
      });
      setJsonText(JSON.stringify(request, null, 2));
      setIntakeError('');
    } catch (error) {
      setJsonText('');
      setIntakeError(error?.message || 'Could not build the EV-company schedule template.');
    }
  }, [advisoryProposalMapping, canBuild]);

  const submit = async () => {
    try {
      const payload = JSON.parse(jsonText);
      if (!Array.isArray(payload.schedule_kw) || payload.schedule_kw.length !== 48) {
        throw new Error('schedule_kw must contain exactly 48 half-hour values.');
      }
      setIntakeError('');
      await onEvaluate?.(payload);
    } catch (error) {
      setIntakeError(error?.message || 'Invalid EV-company JSON request.');
    }
  };

  const copyCurl = async () => {
    const command = [
      "curl -X POST 'https://geas.live/api/advisory/v1/integrations/ev-company/schedules/evaluate'",
      "-H 'Content-Type: application/json'",
      `--data '${jsonText.replaceAll("'", "'\\''")}'`,
    ].join(' \\\n  ');
    await copyTextToClipboard(command);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <details className="mt-4 rounded-2xl border border-[#38bdf8]/30 bg-[#38bdf8]/8 p-4">
      <summary className="cursor-pointer text-xs font-black uppercase tracking-[0.16em] text-[#bae6fd]">
        EV-company JSON schedule intake
      </summary>
      <p className="mt-3 text-xs leading-relaxed text-[#c8d0e6]">
        Presentation flow: an EV company posts a 48-step station schedule to the integration API. The request is converted to the canonical advisory proposal, evaluated, persisted, and visualized in this same station panel.
      </p>
      <textarea
        aria-label="EV-company schedule JSON"
        value={jsonText}
        onChange={(event) => setJsonText(event.target.value)}
        disabled={!canBuild}
        className="mt-3 h-72 w-full rounded-xl border border-[#38bdf8]/25 bg-[#05070d] p-3 font-mono text-[11px] leading-relaxed text-[#dbeafe] outline-none focus:border-[#38bdf8]/65 disabled:opacity-50"
      />
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={submit}
          disabled={!canBuild || advisoryStatus === 'loading'}
          className="min-h-10 rounded-xl border border-[#22c55e]/40 bg-[#22c55e]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bbf7d0] disabled:cursor-not-allowed disabled:opacity-50"
        >
          Send JSON to advisory API
        </button>
        <button
          type="button"
          onClick={copyCurl}
          disabled={!canBuild}
          className="min-h-10 rounded-xl border border-[#60a5fa]/35 bg-[#60a5fa]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#dbeafe] disabled:cursor-not-allowed disabled:opacity-50"
        >
          {copied ? 'Copied curl' : 'Copy curl demo'}
        </button>
      </div>
      {!canBuild ? (
        <p className="mt-3 text-xs text-[#fde68a]">
          Select a presentation-ready station/scenario with an exact snapshot bridge before generating the external request.
        </p>
      ) : null}
      {intakeError ? <p className="mt-3 text-xs font-bold text-[#fecaca]">{intakeError}</p> : null}
    </details>
  );
}

function StationAdvisoryPanel({
  asset,
  selectedAssetScope,
  opfStatus,
  opfEvidence,
  opfOverlay,
  opfOverlayStatus,
  opfOverlayError,
  fallbackJob,
  fallbackJobError,
  advisoryResult,
  advisoryStatus,
  advisoryError,
  advisoryLastKind,
  advisoryProposalMapping,
  advisoryContext,
  advisoryContextStatus,
  advisoryContextError,
  roleMode = 'ev_operator',
  onEvaluateAdvisory,
  onEvaluateLiveAdvisory,
  onEvaluateEvCompanySchedule,
  onCancelFallback,
}) {
  const advisoryReady = Boolean(advisoryResult?.verdict);
  const fixtureKind = advisoryFixtureKind(advisoryResult);
  const advisorySource = advisoryLiveSourceKind(advisoryResult);
  const verdictStatus = advisoryStatusForVerdict(advisoryResult?.verdict);
  const reasonCodes = advisoryResult?.reason_codes || advisoryResult?.counter_offer?.reason_codes || [];
  const allowedKw = maxRecommendedKw(advisoryResult);
  const auditId = advisoryResult?.audit_id || null;
  const modelStatus = advisoryResult?.model_status || advisoryResult?.provenance?.model_status || null;
  const promotionStatus = advisoryResult?.execution?.promotion_status || advisoryResult?.provenance?.promotion_status || null;
  const decisionSource = advisoryResult?.execution?.decision_source || advisoryResult?.provenance?.decision_source || null;
  const promotionLimitation = (advisoryResult?.provenance?.limitations || []).find((item) => (
    String(item).toLowerCase().includes('provisional')
    || String(item).toLowerCase().includes('must not independently return confident ok')
  )) || (promotionStatus === 'provisional'
    ? 'Provisional promoted PF surrogate; it MUST NOT independently return confident OK.'
    : null);
  const proposalStatus = advisoryProposalMapping?.status || 'missing_station_trace';
  const proposalCanEvaluate = Boolean(advisoryProposalMapping?.safe_to_evaluate && advisoryProposalMapping?.proposal);
  const proposalKind = proposalStatus.replace(/_/g, ' ');
  const snapshotAvailable = advisoryContext?.status === 'available' && advisoryContext?.safe_for_live_advisory;
  const snapshotLabel = snapshotAvailable ? 'available' : advisoryContextStatus === 'loading' ? 'loading' : 'missing';
  const compactSnapshotId = formatDisplayId(advisoryContext?.snapshot_id || advisoryProposalMapping?.snapshot_id, 'scenario');
  const compactSequenceId = formatDisplayId(advisoryContext?.sequence_id || advisoryProposalMapping?.sequence_id, 'scenario');
  const liveButtonTitle = proposalCanEvaluate
    ? 'Evaluate the selected station/scenario proposal with the advisory API.'
    : (advisoryProposalMapping?.message || 'Live proposal mapping is unavailable for this selected context.');
  const liveStatusDetail = proposalCanEvaluate
    ? `Ready: ${advisoryProposalMapping.trace_step_count || 0} trace steps, snapshot ${compactSnapshotId}.`
    : (advisoryProposalMapping?.message || 'Missing a required selected-station advisory field.');
  const loadingMessage = advisoryLastKind === 'live_selected_station'
    ? 'Evaluating live selected-station advisory request...'
    : advisoryLastKind === 'live_ev_company_schedule'
      ? 'Receiving and evaluating the external EV-company JSON schedule...'
      : 'Evaluating predefined advisory fixture...';
  const traceReady = Boolean(selectedAssetScope?.active_in_selected_scenario || advisoryProposalMapping?.trace_step_count);
  const fallbackState = String(fallbackJob?.state || advisoryResult?.fallback?.state || '').toLowerCase();
  const fallbackPhase = [...(fallbackJob?.events || [])].reverse().find((event) => event?.phase)?.phase || '';
  const fallbackLifecycleStatus = fallbackState === 'complete'
    ? 'complete'
    : ['queued', 'running'].includes(fallbackState)
      ? 'active'
      : ['failed', 'cancelled'].includes(fallbackState)
        ? 'blocked'
        : 'pending';
  const fallbackLifecycleDetail = fallbackState === 'running'
    ? (fallbackPhase === 'validating_ac_pf_and_artifacts'
      ? 'The OPF solve completed; nonlinear AC-PF and immutable artifacts are being validated.'
      : fallbackPhase === 'preparing_isolated_scenario'
        ? 'The worker is building a job-local exact-proposal scenario without mutating raw V3 data.'
        : 'The dedicated worker is solving the all48 OPF.')
    : fallbackState === 'queued'
      ? 'Exact proposal hash is queued for the dedicated physics worker.'
      : fallbackState === 'complete'
        ? `Validated result${fallbackJob?.result_audit_id ? `; audit ${formatDisplayId(fallbackJob.result_audit_id, 'scenario')}` : ''}.`
        : fallbackState === 'failed'
          ? (fallbackJob?.error || fallbackJob?.reason_codes?.join(', ') || 'Fallback worker failed closed.')
          : fallbackState === 'cancelled'
            ? 'Fallback job was cancelled.'
            : 'No exact proposal-hash fallback job is active.';
  const lifecycleItems = [
    {
      title: 'Station selected',
      detail: formatDisplayId(asset?.station_id || asset?.asset_id, 'station'),
      status: asset ? 'complete' : 'blocked',
      icon: 'route',
    },
    {
      title: 'Grid context loaded',
      detail: traceReady
        ? `${advisoryProposalMapping?.trace_step_count || 'scenario'} trace steps available for proposal context.`
        : 'Station/PCC trace is required before live evaluation.',
      status: traceReady ? 'complete' : 'blocked',
      icon: 'pending',
    },
    {
      title: 'Snapshot bridge',
      detail: snapshotAvailable ? `Snapshot ${compactSnapshotId}; sequence ${compactSequenceId}.` : 'Exact advisory snapshot context is missing or loading.',
      status: snapshotAvailable ? 'complete' : advisoryContextStatus === 'loading' ? 'active' : 'blocked',
      icon: 'gate',
    },
    {
      title: 'Proposal evaluate',
      detail: proposalCanEvaluate ? 'Ready for /v1/proposals/evaluate.' : proposalStatus.replaceAll('_', ' '),
      status: proposalCanEvaluate ? 'complete' : 'blocked',
      icon: 'gate',
    },
    {
      title: fallbackState === 'running' && fallbackPhase === 'validating_ac_pf_and_artifacts'
        ? 'AC-PF validating'
        : fallbackState === 'running'
          ? 'Fallback solving'
          : 'Physics fallback',
      detail: fallbackLifecycleDetail,
      status: fallbackLifecycleStatus,
      icon: 'gate',
    },
    {
      title: 'Audit result',
      detail: auditId ? `Audit ${formatDisplayId(auditId, 'scenario')}` : 'Audit ID appears after live API response.',
      status: auditId ? 'complete' : advisoryStatus === 'loading' ? 'active' : 'pending',
      icon: 'audit',
    },
  ];
  return (
    <section className="rounded-3xl border border-[#424655]/35 bg-[#101722] p-5">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#93a3bd]">Advisory contract</div>
          <h3 className="mt-2 text-lg font-black text-[#eaffff]">
            {advisoryReady ? `${advisoryResult.verdict} advisory response` : 'No station advisory response attached'}
          </h3>
          <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#c8d0e6]">
            The selected station can seed an advisory proposal, but this workspace labels demo fixture checks separately and will not treat them as station-specific operational approval.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => onEvaluateLiveAdvisory?.(advisoryProposalMapping)}
            disabled={!proposalCanEvaluate || advisoryStatus === 'loading'}
            title={liveButtonTitle}
            className={`min-h-10 rounded-xl border px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] transition-colors ${
              proposalCanEvaluate
                ? 'cursor-pointer border-[#22c55e]/35 bg-[#22c55e]/10 text-[#bbf7d0] hover:border-[#22c55e]/70'
                : 'cursor-not-allowed border-[#64748b]/35 bg-[#64748b]/10 text-[#cbd5e1]/75'
            }`}
          >
            Run live advisory
          </button>
          {['OK', 'CAUTIOUS', 'REJECT', 'OOD'].map((kind) => (
            <button
              key={kind}
              type="button"
              onClick={() => onEvaluateAdvisory?.(kind)}
              className="min-h-10 cursor-pointer rounded-xl border border-[#60a5fa]/25 bg-[#60a5fa]/10 px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#dbeafe] transition-colors hover:border-[#60a5fa]/70"
            >
              Demo {kind}
            </button>
          ))}
          <a
            href="/advisory-runtime"
            className="inline-flex min-h-10 items-center justify-center rounded-xl border border-[#60a5fa]/35 bg-[#60a5fa]/10 px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#dbeafe] transition-colors hover:border-[#60a5fa]/70"
          >
            Open runtime
          </a>
        </div>
      </div>
      <div className="mt-4 rounded-2xl border border-[#22c55e]/25 bg-[#22c55e]/10 p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
          <div>
            <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#bbf7d0]">Live selected-station status</div>
            <div className="mt-1 text-sm font-black text-[#eaffff]">
              {proposalCanEvaluate ? 'Ready to evaluate live' : `Blocked: ${proposalKind}`}
            </div>
            <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#c8d0e6]">{liveStatusDetail}</p>
          </div>
          <DataSourceChip
            kind={advisoryReady ? advisorySource : proposalCanEvaluate ? 'valid proposal' : proposalKind}
            label={advisoryReady ? advisoryDisplaySourceLabel(advisoryResult) : proposalCanEvaluate ? 'Live-ready' : 'Blocked'}
            detail={advisoryReady ? `Response status ${advisoryStatus || 'loaded'}; audit ${auditId || 'n/a'}.` : liveStatusDetail}
          />
        </div>
      </div>
      <div className="mt-4 grid gap-3 md:grid-cols-3">
        <AvailabilityChip label="Proposal mapper" status={statusChipMeta(proposalKind).status} detail={advisoryProposalMapping?.message || statusChipMeta(proposalKind).detail} />
        <AvailabilityChip
          label="Snapshot context"
          status={snapshotAvailable ? 'safe' : advisoryContextStatus === 'loading' ? 'loading' : 'missing'}
          detail={snapshotAvailable
            ? `Snapshot ${compactSnapshotId}; sequence ${compactSequenceId}; ${advisoryContext?.match_status || 'exact'} bridge.`
            : (advisoryContextError || advisoryContext?.message || 'No exact advisory runtime snapshot bridge is attached.')}
        />
        <AvailabilityChip label="Verdict" status={advisoryReady ? verdictStatus : 'missing'} detail={advisoryReady ? `${advisoryResult.verdict} (${advisorySource})` : 'Unavailable until proposal evaluation returns.'} />
        <AvailabilityChip label="Allowed max kW" status={allowedKw === null ? 'missing' : 'info'} detail={allowedKw === null ? (selectedAssetScope?.active_in_selected_scenario ? `Current replay P ${number(selectedAssetScope.current_p_kw, 1)} kW` : 'No replay trace loaded.') : `${number(allowedKw, 1)} kW from advisory response`} />
        <AvailabilityChip label="Audit ID" status={auditId ? 'safe' : 'missing'} detail={auditId || 'Unavailable until live evaluation returns.'} />
        <AvailabilityChip label="Response status" status={advisoryStatus === 'loaded' ? 'safe' : advisoryStatus === 'loading' ? 'loading' : advisoryReady ? 'info' : 'missing'} detail={advisoryReady ? `${advisoryStatus || 'loaded'}; source ${advisorySource}` : (advisoryError || 'No response attached.')} />
        <AvailabilityChip label="Model status" status={modelStatus === 'mock' || modelStatus === 'checkpoint_provisional' ? 'partial' : modelStatus ? 'safe' : 'missing'} detail={modelStatus || 'Unavailable until response returns.'} />
        <AvailabilityChip label="Promotion status" status={promotionStatus === 'approved' ? 'safe' : promotionStatus === 'provisional' ? 'partial' : promotionStatus ? 'info' : 'missing'} detail={promotionStatus || 'Unavailable until response returns.'} />
        <AvailabilityChip label="Decision source" status={decisionSource === 'physics_fallback' ? 'partial' : decisionSource ? 'info' : 'missing'} detail={decisionSource === 'physics_fallback' ? 'Physics fallback (scenario-level evidence; no station schedule fabricated).' : (decisionSource || 'Unavailable until response returns.')} />
        <AvailabilityChip label="Promotion limitation" status={promotionLimitation ? 'partial' : 'missing'} detail={promotionLimitation || 'No promotion limitation is attached.'} />
        <AvailabilityChip label="UQ gate" status={advisoryGateStatus(advisoryResult, 'uq')} detail={advisoryGateDetail(advisoryResult, 'uq')} />
        <AvailabilityChip label="OOD gate" status={advisoryGateStatus(advisoryResult, 'ood')} detail={advisoryGateDetail(advisoryResult, 'ood')} />
        <AvailabilityChip label="OPF overlays" status={opfStatus?.opf_controls_enabled ? 'safe' : 'near'} detail={opfStatus?.operator_label || 'OPF action disabled until validated overlays exist.'} />
        <AvailabilityChip
          label="Selected OPF evidence"
          status={opfEvidence?.status === 'available' ? 'safe' : opfEvidence?.status === 'ambiguous' ? 'near' : 'missing'}
          detail={opfEvidence?.status === 'available'
            ? `${opfEvidence?.summary?.post_control_primary_class_canonical || 'Solved'}; ${number(opfEvidence?.summary?.post_control_v_min_pu, 4)} p.u.; ${number(opfEvidence?.summary?.post_control_max_trafo_loading_percent, 1)}% transformer loading.`
            : (opfEvidence?.message || 'No unique solved OPF/AC-PF evidence is bridged to this selected PF scenario.')}
        />
        <AvailabilityChip label="Reason codes" status={reasonCodes.length ? verdictStatus : 'missing'} detail={reasonCodes.length ? reasonCodes.join(', ') : 'No runtime policy decision is attached to this selected station.'} />
        <AvailabilityChip label="Counter-offer" status={advisoryResult?.counter_offer ? 'info' : 'missing'} detail={advisoryResult?.counter_offer?.counter_offer_status || 'Unavailable until the advisory service evaluates a 48-step proposal.'} />
        <AvailabilityChip label="Requires reevaluation" status={advisoryResult?.counter_offer?.requires_reevaluation ? 'near' : advisoryReady ? 'safe' : 'near'} detail={advisoryReady ? String(Boolean(advisoryResult?.counter_offer?.requires_reevaluation)) : 'Any generated schedule must be reevaluated by the runtime advisory gates.'} />
      </div>
      <div className="mt-4">
        <StatusChipRow
          items={[
            { kind: advisorySource, label: 'Advisory source', detail: advisoryReady ? `Proposal ${advisoryResult?.proposal_id || 'n/a'}; audit ${advisoryResult?.audit_id || 'n/a'}` : advisoryError || `API base ${getAdvisoryApiBaseUrl()}` },
            { kind: proposalKind, label: 'Selected station mapper', detail: advisoryProposalMapping?.safe_to_evaluate ? `Snapshot ${formatDisplayId(advisoryProposalMapping.snapshot_id, 'scenario')}; ${advisoryProposalMapping.trace_step_count || 0} trace steps.` : advisoryProposalMapping?.message },
            { kind: snapshotAvailable ? 'support api' : snapshotLabel, label: 'Snapshot bridge', detail: snapshotAvailable ? `${advisoryContext?.source_kind || 'bridge'} / ${advisoryContext?.match_status || 'exact'}` : (advisoryContext?.match_status || 'No exact mapping loaded.') },
            { kind: fixtureKind ? 'fixture' : 'missing', label: 'Fixture mode', detail: fixtureKind ? `Demo fixture ${fixtureKind}; not station-specific approval.` : 'No fixture or signed advisory result attached.' },
            { kind: 'scenario-derived', label: 'Station trace context', detail: selectedAssetScope?.active_in_selected_scenario ? `Replay P ${number(selectedAssetScope.current_p_kw, 1)} kW at selected step.` : 'No selected station replay trace loaded.' },
          ]}
        />
      </div>
      <div className="mt-4">
        <AdvisoryLifecycleTimeline items={lifecycleItems} />
      </div>
      <EvCompanyScheduleIntakePanel
        advisoryProposalMapping={advisoryProposalMapping}
        advisoryStatus={advisoryStatus}
        onEvaluate={onEvaluateEvCompanySchedule}
      />
      <div className="mt-4">
        <OpfOverlayPanel
          overlay={opfOverlay}
          overlayStatus={opfOverlayStatus}
          fallbackJob={fallbackJob}
          error={fallbackJobError || opfOverlayError}
          onCancel={onCancelFallback}
          showRaw={roleMode === 'admin'}
        />
      </div>
      {advisoryStatus === 'loading' && (
        <div className="mt-4 rounded-2xl border border-[#38bdf8]/25 bg-[#38bdf8]/10 p-4 text-xs font-bold text-[#bae6fd]">
          {loadingMessage}
        </div>
      )}
      {advisoryError && (
        <div className="mt-4 rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
          Advisory API unavailable or rejected the request: {advisoryError}. Saved fixture response remains labeled as fixture/demo evidence.
        </div>
      )}
      <div className="mt-4 rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
        Station: {formatDisplayId(asset?.station_id || asset?.asset_id, 'station')}. Runtime advisory verdicts stay separate from `/final-twin`; `/advisory-runtime` remains the contract dashboard.
      </div>
      {roleMode === 'admin' && advisoryContext && (
        <AdminAdvisoryRawPanel
          advisoryContext={advisoryContext}
          advisoryProposalMapping={advisoryProposalMapping}
          advisoryResult={advisoryResult}
          fallbackJob={fallbackJob}
        />
      )}
    </section>
  );
}

function StationNetworkPlacementPanel({ asset, topologyMetadata, roleMode }) {
  const ctx = { objectType: 'public_ev_station', asset };
  const summaryRows = [
    ['station_id', asset?.station_id],
    ['secondary_area_id', asset?.secondary_area_id || topologyMetadata?.secondary_area_id],
    ['asset_pcc_synthetic_bus_id', asset?.asset_pcc_synthetic_bus_id],
    ['electrical_node_id', asset?.electrical_node_id],
  ];
  const advancedRows = [
    ['asset_id', asset?.asset_id],
    ['synthetic_bus_id', asset?.synthetic_bus_id],
    ['feeder_synthetic_bus_id', asset?.feeder_synthetic_bus_id],
    ['topology_candidate_id', asset?.topology_candidate_id],
    ['placement_truth_status', asset?.placement_truth_status],
    ['route_truth_status', topologyMetadata?.route_truth_status],
    ['electrical_truth_status', topologyMetadata?.electrical_truth_status],
  ].filter(([, value]) => hasDisplayValue(value));
  const showAdvancedOpen = roleMode === 'admin';
  return (
    <div className="grid gap-4">
      <section className="rounded-3xl border border-[#424655]/35 bg-[#101722] p-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
          <div>
            <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#93a3bd]">Network placement</div>
            <h3 className="mt-2 text-lg font-black text-[#eaffff]">Station-to-grid attachment summary</h3>
            <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#c8d0e6]">
              Public EV stations attach as EV-only load terminals. PCC and node IDs are shortened here; full values remain copyable and visible in Admin/raw views.
            </p>
          </div>
          <DataSourceChip kind="static topology" label="Placement source" detail="Static topology is valid for map and station placement. It is not a solved voltage/loading timeline." />
        </div>
        <div className="mt-4">
          <StatusChipRow
            items={[
              { kind: 'static topology', label: 'Placement truth', detail: asset?.placement_truth_status || 'Placement row loaded from station asset topology.' },
              { kind: 'not modeled', label: 'Premises base load', detail: publicStationBaseLoadLabel(asset) },
              { kind: roleMode === 'admin' ? 'raw/debug' : 'partial', label: 'Exact IDs', detail: roleMode === 'admin' ? 'Admin can inspect full raw/source IDs.' : 'Exact IDs stay behind copy buttons/tooltips to keep the operator view readable.' },
            ]}
          />
        </div>
        <div className="mt-4 grid gap-2">
          {summaryRows.map(([key, value]) => <StationFieldRow key={key} fieldKey={key} value={value} context={ctx} />)}
        </div>
        <details open={showAdvancedOpen} className="mt-4 rounded-2xl border border-[#424655]/30 bg-[#0d1117] p-4">
          <summary className="cursor-pointer text-[10px] font-black uppercase tracking-[0.18em] text-[#93a3bd]">
            {roleMode === 'admin' ? 'Admin exact placement and provenance' : 'Advanced exact placement IDs'}
          </summary>
          <div className="mt-4 grid gap-2">
            {advancedRows.map(([key, value]) => (
              (roleMode === 'admin' || isFieldVisibleForRole(key, roleMode, { advanced: true }))
                ? <StationFieldRow key={key} fieldKey={key} value={value} context={ctx} />
                : null
            ))}
          </div>
        </details>
      </section>
      <TopologyMetadataBlock metadata={topologyMetadata} />
    </div>
  );
}

function StressKpiStrip({ scenario, stepLoad }) {
  const tier = scenario?.overall_tier || 'unknown';
  return (
    <div className="mt-4 rounded-2xl border border-[#424655]/30 bg-[#0d1117]/70 p-3">
      <div className="mb-2 flex items-center justify-between gap-3">
        <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Operator severity index</span>
        <span
          className="rounded-full px-3 py-1 text-[10px] font-black uppercase tracking-[0.16em]"
          style={{ color: tierAccent(tier), backgroundColor: `${tierAccent(tier)}22`, border: `1px solid ${tierAccent(tier)}55` }}
        >
          {tierLabel(tier)}
        </span>
      </div>
      <div className="grid grid-cols-3 gap-2 text-xs">
        <Stat label="Severity" value={stressDisplay(scenario)} />
        <Stat label="Min V" value={`${number(scenario?.v_min_pu, 3)} p.u.`} />
        <Stat label="Max Thermal" value={`${number(scenario?.max_loading_percent, 1)}%`} />
        <Stat label="Step P" value={`${number(stepLoad?.active_power_kw, 1)} kW`} />
        <Stat label="Step Q" value={`${number(stepLoad?.reactive_power_kvar, 1)} kvar`} />
        <Stat label="Raw Penalty" value={number(scenario?.stress_max, 1)} />
      </div>
    </div>
  );
}

function compactValue(value) {
  if (value === null || value === undefined || value === '') return 'n/a';
  if (typeof value === 'number') return Number.isFinite(value) ? number(value, 4) : 'n/a';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  return text && text.length > 180 ? `${text.slice(0, 180)}...` : text;
}

function compactLabel(label, max = 28) {
  return registryCompactLabel(label, max);
}

function rawActionLabel(title) {
  return compactLabel(title, 34)
    .replace(/row$/i, '')
    .replace(/rows$/i, '')
    .trim();
}

function KeyValueGrid({ record = {}, maxItems = 80 }) {
  const entries = Object.entries(record || {}).filter(([, value]) => value !== null && value !== undefined && value !== '').slice(0, maxItems);
  if (!entries.length) {
    return <div className="text-xs text-[#7f8aa3]">No row data available.</div>;
  }
  return (
    <div className="grid min-w-0 gap-2 text-xs md:grid-cols-2">
      {entries.map(([key, value]) => {
        const formatted = formatFieldValue(key, value, { objectType: record.asset_type || record.object_type });
        const displayValue = formatted.hidden ? compactValue(value) : formatted.displayValue;
        return (
          <div key={key} className="min-w-0 rounded-xl border border-[#424655]/25 bg-[#0d1117] p-3">
            <div title={key} className="min-w-0 overflow-hidden break-words text-[9px] font-black uppercase tracking-[0.08em] text-[#7f8aa3]">
              {compactLabel(key)}
            </div>
            <div className="mt-1 flex min-w-0 items-start gap-1 overflow-hidden break-words font-mono text-[11px] text-[#dfe2eb] [overflow-wrap:anywhere]">
              <span title={formatted.fullValue || String(value)}>{displayValue}</span>
              {formatted.copyFullValue && <CopyFullValueButton value={formatted.fullValue} />}
            </div>
            {formatted.semanticChip && (
              <div className="mt-2 rounded-full border border-[#22c55e]/25 bg-[#22c55e]/10 px-2 py-1 text-[10px] font-bold text-[#bbf7d0]">
                {formatted.semanticChip}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function RawRecordsViewer({ title, records = [], maxRows = 8 }) {
  const rows = Array.isArray(records) ? records.slice(0, maxRows) : [];
  return (
    <div className="space-y-4">
      {rows.length ? rows.map((row, index) => (
        <div key={`${title}-${index}`} className="rounded-2xl border border-[#424655]/25 bg-[#151a22] p-3">
          <div className="mb-2 text-[9px] font-black uppercase tracking-[0.16em] text-[#7f8aa3]">Row {index + 1}</div>
          <KeyValueGrid record={row} maxItems={60} />
        </div>
      )) : <div className="rounded-2xl border border-[#424655]/30 bg-[#101722] p-5 text-sm text-[#93a3bd]">No records in this table.</div>}
      {Array.isArray(records) && records.length > maxRows && (
        <div className="rounded-xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-3 text-xs text-[#ffe8bd]">
          Showing {number(maxRows)} preview rows. The chunk contains {number(records.length)} rows.
        </div>
      )}
    </div>
  );
}

function RawDataModal({ item, onClose }) {
  if (!item) return null;
  return (
    <div className="fixed inset-0 z-[7000] flex items-start justify-center overflow-y-auto bg-black/70 p-4 md:p-8" role="dialog" aria-modal="true">
      <div className="w-full max-w-6xl rounded-3xl border border-[#424655]/50 bg-[#0b111a] p-5 shadow-[0_28px_120px_rgba(0,0,0,0.85)]">
        <div className="flex flex-col gap-3 border-b border-[#253044] pb-4 md:flex-row md:items-start md:justify-between">
          <div>
            <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#7f8aa3]">Data viewer</div>
            <h3 className="mt-2 break-words text-xl font-black text-[#eaffff]">{item.title}</h3>
            {item.description && <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#93a3bd]">{item.description}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="min-h-11 rounded-xl border border-[#424655]/45 bg-[#101722] px-4 py-2 text-sm font-bold text-[#dfe2eb] hover:border-[#60a5fa]/50"
          >
            Close
          </button>
        </div>
        <div className="mt-5">
          <RawRecordsViewer title={item.title} records={item.records || []} maxRows={item.maxRows || 8} />
        </div>
      </div>
    </div>
  );
}

function RawActionGrid({ title = 'Data actions', items = [], onOpen }) {
  const visible = items.filter((item) => Array.isArray(item.records));
  if (!visible.length) return null;
  return (
    <section className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4">
      <div className="flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#93a3bd]">{title}</div>
          <p className="mt-1 text-xs text-[#7f8aa3]">Open detailed rows in a focused viewer.</p>
        </div>
      </div>
      <div className="mt-3 grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
        {visible.map((item) => (
          <button
            key={item.title}
            type="button"
            onClick={() => onOpen(item)}
            className="min-h-12 rounded-xl border border-[#60a5fa]/25 bg-[#60a5fa]/10 px-3 py-2 text-left text-xs font-bold text-[#dbeafe] transition-colors hover:border-[#60a5fa]/55 hover:bg-[#60a5fa]/15"
          >
            <span className="block text-[9px] uppercase tracking-[0.12em] text-[#93a3bd]">{number(item.records.length)} rows</span>
            <span className="mt-1 block break-words">{item.label || `Open ${rawActionLabel(item.title)}`}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

function AreaDataCatalog({ areaDetail }) {
  const [rawViewer, setRawViewer] = useState(null);
  if (!areaDetail) return null;
  const counts = areaDetail.table_counts || {};
  const tables = areaDetail.tables || {};
  const topologyTables = tables.topology || {};
  const scenarioTables = tables.scenario || {};
  const rawItems = [
    {
      title: 'Topology QA',
      label: 'Open topology QA',
      records: areaDetail.quality?.topology_qa || [],
      maxRows: 4,
      description: 'Quality and provenance records for the selected-area topology bundle.',
    },
    {
      title: 'Boundary ladder',
      label: 'Open boundary ladder',
      records: areaDetail.quality?.boundary_ladder_summary || [],
      maxRows: 4,
      description: 'Area boundary and feeder ladder summary records.',
    },
    tables.labels && {
      title: 'Area label rows',
      label: 'Open label rows',
      records: tables.labels,
      maxRows: 6,
      description: 'Scenario-level labels for this selected area.',
    },
    tables.boundary_ladder_summary && {
      title: 'Area boundary ladder rows',
      label: 'Open area ladder rows',
      records: tables.boundary_ladder_summary,
      maxRows: 6,
      description: 'Selected-area boundary ladder records loaded from the support API.',
    },
    ...Object.entries(topologyTables).map(([name, rows]) => ({
      title: `Topology table: ${name}`,
      label: `Open ${compactLabel(name, 20)}`,
      records: rows,
      maxRows: 5,
      description: `Raw topology table rows for ${name}.`,
    })),
    ...Object.entries(scenarioTables).map(([name, rows]) => ({
      title: `Scenario table: ${name}`,
      label: `Open ${compactLabel(name, 20)}`,
      records: rows,
      maxRows: 5,
      description: `Raw selected-scenario table rows for ${name}.`,
    })),
  ].filter(Boolean);
  return (
    <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-6">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#aab2c8]">Operator Area Data</div>
          <p className="mt-2 text-xs text-[#c8d0e6]">
            Full selected-area source rows are kept in a lazy detail chunk; scenario PF rows load from the selected scenario chunk.
          </p>
        </div>
        <div className="grid grid-cols-3 gap-2 text-xs">
          <Stat label="Label Rows" value={number(counts.labels)} />
          <Stat label="Node PF Rows" value={number(counts.pf_node_labels)} />
          <Stat label="Edge PF Rows" value={number(counts.pf_edge_labels)} />
        </div>
      </div>
        <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {Object.entries(counts).map(([name, count]) => (
          <div key={name} className="rounded-2xl border border-[#424655]/25 bg-[#101722] p-3">
            <div title={name} className="min-w-0 break-words text-[9px] font-black uppercase tracking-[0.08em] text-[#7f8aa3]">{compactLabel(name, 22)}</div>
            <div className="mt-1 text-lg font-black text-[#dffbff]">{number(count)}</div>
          </div>
        ))}
      </div>
      <RawActionGrid title="Area data viewers" items={rawItems} onOpen={setRawViewer} />
      <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
    </section>
  );
}

function OperatorOverviewPanel({ summary, selectedScenario, selectedRegion, metricStep, currentStep, sourceKind }) {
  return (
    <section className="grid gap-4 xl:grid-cols-4">
      <StatCard label="System Severity" value={stressDisplay(selectedScenario)} sublabel={`${tierLabel(selectedScenario?.overall_tier)} at step ${Number(currentStep) + 1}`} accent={tierAccent(selectedScenario?.overall_tier)} sourceKind="scenario summary" />
      <StatCard label="Worst Voltage" value={`${number(metricStep?.min_v_pu ?? selectedScenario?.v_min_pu, 4)} p.u.`} sublabel="Voltage result uses the active scenario source mode." accent="#60a5fa" sourceKind={sourceKind} />
      <StatCard label="Worst Loading" value={`${number(metricStep?.max_loading_percent ?? selectedScenario?.max_loading_percent, 1)}%`} sublabel="Cable/transformer thermal loading source is labeled below." accent="#f59e0b" sourceKind={sourceKind} />
      <StatCard label="Coverage" value={`${number(summary?.region_count)} areas`} sublabel={`${number(selectedRegion?.scenario_count)} scenarios in selected area`} accent="#22c55e" sourceKind="static topology" />
    </section>
  );
}

function AdminCommandCenterPanel({ summary, selectedRegion, selectedScenario, bundleInfo, opfStatus, areaDetailStatus, scenarioLoadStatus, demoPreset, videoMode = false }) {
  const [checkResults, setCheckResults] = useState({});
  const [commandResult, setCommandResult] = useState(null);
  const supportBaseUrl = getFinalTwinApiBaseUrl();
  const advisoryBaseUrl = getAdvisoryApiBaseUrl();
  const runCheck = useCallback(async (check) => {
    if (!check?.url) return;
    setCheckResults((current) => ({ ...current, [check.key]: { status: 'checking', detail: check.url } }));
    const started = performance.now();
    try {
      const response = await fetch(check.url, {
        method: check.method || 'GET',
        headers: {
          Accept: 'application/json',
          ...(check.body ? { 'Content-Type': 'application/json' } : {}),
        },
        body: check.body ? JSON.stringify(check.body) : undefined,
      });
      const contentType = response.headers.get('content-type') || '';
      const payload = contentType.includes('application/json') ? await response.json().catch(() => null) : await response.text().catch(() => '');
      const verdict = payload?.verdict || payload?.status || payload?.model_status || response.status;
      const detail = `${check.method || 'GET'} ${response.status} in ${Math.round(performance.now() - started)} ms | ${verdict}`;
      setCheckResults((current) => ({
        ...current,
        [check.key]: {
          status: response.ok ? 'safe' : 'near',
          detail,
          payload,
        },
      }));
    } catch (error) {
      setCheckResults((current) => ({
        ...current,
        [check.key]: { status: 'violation', detail: error?.message || 'Request failed' },
      }));
    }
  }, []);
  const copyState = () => {
    copyTextToClipboard(JSON.stringify({
      bundle: bundleInfo?.key,
      region: selectedRegion?.region_key,
      scenario: selectedScenario?.scenario_id,
      support_api: supportBaseUrl,
      advisory_api: advisoryBaseUrl,
      opf_status: opfStatus?.status,
    }, null, 2));
    setCheckResults((current) => ({ ...current, state: { status: 'safe', detail: 'Current dashboard state copied.' } }));
  };
  const checkRows = useMemo(() => {
    const fixtureChecks = [
      ['advisory_ok', 'Advisory SAFE fixture', 'OK', ShieldCheck],
      ['advisory_near', 'Advisory NEAR fixture', 'CAUTIOUS', Activity],
      ['advisory_violation_repaired', 'VIOLATION repaired fixture', 'REJECT', Zap],
      ['advisory_violation_unrepaired', 'VIOLATION infeasible fixture', 'OOD', Terminal],
      ['advisory_ood', 'OOD/high uncertainty fixture', 'OOD', ShieldCheck],
    ].map(([key, label, kind, iconComponent]) => ({
      key,
      label,
      url: `${advisoryBaseUrl}/v1/proposals/evaluate`,
      method: 'POST',
      body: makeProposalFromFixture(fixtureByKind(kind)),
      iconComponent,
      sourceKind: 'fixture',
    }));
    return [
      { key: 'support', label: 'Check support API', url: `${supportBaseUrl}/api/pf-surrogate/opf/status`, method: 'GET', iconComponent: Server, sourceKind: 'measured' },
      { key: 'advisory', label: 'Check advisory API', url: `${advisoryBaseUrl}/health`, method: 'GET', iconComponent: ShieldCheck, sourceKind: 'advisory' },
      { key: 'active_model', label: 'Active model', url: `${advisoryBaseUrl}/v1/models/active`, method: 'GET', iconComponent: Database, sourceKind: 'model-predicted' },
      ...fixtureChecks,
      { key: 'state', label: 'Copy current state', url: null, method: 'COPY', iconComponent: Copy, sourceKind: 'raw/debug' },
    ];
  }, [advisoryBaseUrl, supportBaseUrl]);
  useEffect(() => {
    const demoKey = {
      admin_api: 'advisory_ok',
      safe: 'advisory_ok',
      near: 'advisory_near',
      violation_repaired: 'advisory_violation_repaired',
      violation_unrepaired: 'advisory_violation_unrepaired',
      ood: 'advisory_ood',
    }[normalizedDemoValue(demoPreset)];
    if (!demoKey || checkResults[demoKey]) return;
    const safeCheck = checkRows.find((item) => item.key === demoKey);
    if (safeCheck) runCheck(safeCheck);
  }, [checkResults, checkRows, demoPreset, runCheck]);
  const runSafeCommand = (command) => {
    const commandCheckKey = {
      'health.support': 'support',
      'health.advisory': 'advisory',
      'request.safe.run': 'advisory_ok',
      'request.near.run': 'advisory_near',
      'request.violation.run': 'advisory_violation_repaired',
      'request.ood.run': 'advisory_ood',
    }[command];
    const check = commandCheckKey ? checkRows.find((item) => item.key === commandCheckKey) : null;
    if (check) {
      runCheck(check);
      setCommandResult({ command, status: 'safe', detail: `Queued predefined request ${check.label}.` });
      return;
    }
    if (command === 'state.copy' || command === 'export.debug.bundle') {
      copyState();
      setCommandResult({ command, status: 'safe', detail: 'Copied current dashboard state/debug bundle to clipboard.' });
      return;
    }
    if (command === 'area.reload') {
      setCommandResult({ command, status: 'near', detail: 'Use the region selector or browser refresh to reload area data; no shell command is executed.' });
      return;
    }
    if (command === 'object.raw.open') {
      setCommandResult({ command, status: 'info', detail: 'Select an object and open its Raw tab. Raw viewers are Admin-only.' });
      return;
    }
    setCommandResult({ command, status: 'missing', detail: 'MCP/local command execution requires explicit backend enablement and permission model.' });
  };
  const safeCommands = [
    'health.support',
    'health.advisory',
    'state.copy',
    'area.reload',
    'object.raw.open',
    'request.safe.run',
    'request.near.run',
    'request.violation.run',
    'request.ood.run',
    'export.debug.bundle',
  ];
  return (
    <section className="rounded-3xl border border-[#a78bfa]/25 bg-[#090a12] p-5 shadow-[0_18px_55px_rgba(0,0,0,0.28)]">
      <div className="flex flex-col gap-3 xl:flex-row xl:items-start xl:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.22em] text-[#c4b5fd]">Admin command center</div>
          <h2 className="mt-2 text-xl font-black text-[#f4f0ff]">Safe diagnostics and source visibility</h2>
          {!videoMode && <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#b9bdd1]">
            These controls are predefined local/demo checks. This panel does not execute arbitrary shell commands.
          </p>}
        </div>
        <div className="rounded-2xl border border-[#a78bfa]/25 bg-[#11101d] px-4 py-3 font-mono text-[11px] text-[#d8ccff]">
          <div>mode=admin</div>
          <div>bundle={bundleInfo?.label || 'unknown'}</div>
          <div>region={regionDisplayCode(selectedRegion)}</div>
        </div>
      </div>
      <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <RoleInsightCard label="Support API" value={areaDetailStatus || 'idle'} detail={supportBaseUrl} accent="#a78bfa" icon={Server} />
        <RoleInsightCard label="Scenario payload" value={scenarioLoadStatus || 'idle'} detail={selectedScenario?.scenario_family || 'No scenario selected'} accent="#60a5fa" icon={Database} />
        {(!videoMode || opfStatus?.opf_controls_enabled) && (
          <RoleInsightCard label="OPF overlays" value={opfStatus?.operator_label || opfStatus?.status || 'unknown'} detail={videoMode ? 'Planning overlays tracked separately from PF replay.' : (opfStatus?.caveat || 'No OPF caveat loaded')} accent={opfStatus?.opf_controls_enabled ? '#22c55e' : '#f59e0b'} icon={ShieldCheck} />
        )}
          <RoleInsightCard label="Data coverage" value={`${number(summary?.region_count)} areas`} detail={`${number(summary?.scenario_count)} scenarios, ${number(summary?.node_count || summary?.totals?.topology_nodes)} nodes`} accent="#22c55e" icon={Database} />
        </div>
      <div className="mt-5 rounded-2xl border border-[#a78bfa]/20 bg-[#05070d] p-3 sm:p-4">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#c4b5fd]">Safe API tester</div>
        {!videoMode && <p className="mt-2 text-xs leading-relaxed text-[#b9bdd1]">
          Predefined GET/POST calls only: support status, advisory health/model, and saved SAFE/NEAR/VIOLATION/OOD advisory proposal fixtures.
        </p>}
        <div className="mt-3 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          {checkRows.map((check) => {
            const { key, label, url, iconComponent } = check;
            const result = checkResults[key];
            const palette = statusPalette(result?.status === 'checking' ? 'loading' : result?.status || 'info');
            const iconNode = React.createElement(iconComponent, { size: 18, strokeWidth: 2.2, 'aria-hidden': 'true' });
            return (
              <SpotlightCard
                as="button"
                key={key}
                accent="#a78bfa"
                type="button"
                onClick={() => (url ? runCheck(check) : copyState())}
                className="min-h-[96px] cursor-pointer rounded-2xl border border-[#a78bfa]/20 bg-[#10111d] p-3 text-left transition-colors duration-200 hover:border-[#a78bfa]/45 sm:p-4"
              >
                <div className="flex items-center gap-3">
                  <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-[#a78bfa]/30 bg-[#a78bfa]/10 text-[#c4b5fd]">
                    {iconNode}
                  </span>
                  <span className="text-xs font-black uppercase leading-tight tracking-[0.12em] text-[#f4f0ff]">{label}</span>
                </div>
                <div className="mt-3 rounded-xl border px-3 py-2 text-[11px]" style={{ borderColor: `${palette.border}55`, backgroundColor: palette.bg, color: palette.text }}>
                  {result?.detail || (url ? 'Not checked yet' : 'Copy bundle/region/scenario/API state')}
                </div>
                <div className="mt-2 text-[9px] font-black uppercase tracking-[0.14em] text-[#7f8aa3]">
                  {check.method || 'GET'} | {statusChipMeta(check.sourceKind).label || check.sourceKind}
                </div>
              </SpotlightCard>
            );
          })}
        </div>
      </div>
      {!videoMode && <div className="mt-5 rounded-2xl border border-[#a78bfa]/20 bg-[#05070d] p-3 sm:p-4">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#c4b5fd]">Safe developer console</div>
        <p className="mt-2 text-xs leading-relaxed text-[#b9bdd1]">
          Command palette only. These actions call predefined dashboard/API helpers and never execute arbitrary shell commands.
        </p>
        <div className="mt-3 grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
          {safeCommands.map((command) => (
            <SpotlightCard
              as="button"
              key={command}
              accent="#a78bfa"
              type="button"
              onClick={() => runSafeCommand(command)}
              className="min-h-10 cursor-pointer rounded-xl border border-[#a78bfa]/20 bg-[#10111d] px-3 py-2 text-left font-mono text-[10px] font-bold text-[#d8ccff] transition-colors hover:border-[#a78bfa]/45"
            >
              {command}
            </SpotlightCard>
          ))}
        </div>
        {commandResult && (
          <div
            className="mt-3 rounded-xl border px-3 py-2 text-xs"
            style={{
              borderColor: `${statusPalette(commandResult.status).border}55`,
              backgroundColor: statusPalette(commandResult.status).bg,
              color: statusPalette(commandResult.status).text,
            }}
          >
            <span className="font-mono">{commandResult.command}</span>: {commandResult.detail}
          </div>
        )}
        <div className="mt-3 rounded-xl border border-dashed border-[#64748b]/35 bg-[#0b111a] p-3 text-xs leading-relaxed text-[#93a3bd]">
          MCP / local command execution requires explicit backend enablement and a permission model.
        </div>
      </div>}
      {!videoMode && <div className="mt-5 rounded-2xl border border-dashed border-[#64748b]/35 bg-[#0b111a] p-4 text-xs leading-relaxed text-[#93a3bd]">
        <div className="font-black uppercase tracking-[0.16em] text-[#c4b5fd]">Research/API operator tools</div>
        <div className="mt-2">
          Planned: model API access, PF/OPF request access, replay package export, MCP server integration, and permissioned evidence-pack downloads. Status: local-dev placeholder.
        </div>
      </div>}
    </section>
  );
}

function EvRlAlignmentPanel({
  selectedAsset,
  selectedScenario,
  scenarioLoad,
  recommendation,
  recommendationRequest,
  recommendationStatus,
  recommendationError,
  roleMode,
  onRefresh,
  onSelectStation,
}) {
  const stationId = selectedAsset?.station_id || selectedAsset?.asset_id;
  return (
    <>
      <section className="mt-4 rounded-2xl border border-[#22c55e]/20 bg-[#06170f] p-4">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">EV-side RL alignment</div>
        <p className="mt-2 text-xs leading-relaxed text-[#d7ffe5]">
          The EV-side RL policy chooses a station/recommendation action. It does not solve power flow or predict voltage; DigitalTwin supplies physical-grid truth and advisory risk.
        </p>
        <StatusChipRow
          items={[
            { kind: stationId ? 'observed' : 'not loaded', label: 'RL action context', detail: stationId ? `Selected station action ${formatDisplayId(stationId, 'station')}` : 'Select a public station to align with the RL action space.' },
            { kind: scenarioLoad ? 'scenario-derived' : 'not loaded', label: 'Grid feedback', detail: scenarioLoad ? `Scenario ${selectedScenario?.scenario_family || 'loaded'} supplies PF replay/risk.` : 'PF replay is not loaded yet.' },
            { kind: recommendation?.mode === 'live' ? 'live runtime' : recommendation?.mode === 'replay' ? 'scenario-derived' : 'partial', label: 'EV-side strategy', detail: recommendation?.message || recommendationError || 'Portable context pending live integration.' },
          ]}
        />
      </section>
      <EVRecommendationPanel
        recommendation={recommendation}
        request={recommendationRequest}
        status={recommendationStatus}
        error={recommendationError}
        onRefresh={onRefresh}
        onSelectStation={onSelectStation}
        onEvaluateCandidate={onSelectStation}
        showRaw={roleMode === 'admin'}
      />
    </>
  );
}

function EvOperationsPanel({
  areaDetail,
  scenarioLoad,
  selectedAsset,
  selectedScenario,
  currentStep,
  assets = [],
  loads = null,
  onSelectAsset,
  recommendation,
  recommendationRequest,
  recommendationStatus,
  recommendationError,
  roleMode,
  onRefreshRecommendation,
  onSelectRecommendedStation,
}) {
  const [stationQuery, setStationQuery] = useState('');
  const [evToggles, setEvToggles] = useState({
    pccPath: true,
    nearbyRisk: true,
    pfReplay: true,
    advancedElectrical: false,
  });
  const selected = selectedAsset?.asset || null;
  const trace = selected ? selectedAssetTraceFor(selected, scenarioLoad, assetScenarioSeries(scenarioLoad, [selected.asset_id, selected.synthetic_bus_id, selected.asset_pcc_synthetic_bus_id])) : null;
  const summary = trace ? sessionTraceSummary(trace, scenarioLoad) : null;
  const stationStrictTrace = trace && selected && isPublicEvStation(selected) ? { ...trace, stationStrictMode: true } : trace;
  const loadMaps = useMemo(() => assetLoadMaps(loads), [loads]);
  const stations = useMemo(() => assets
    .filter((asset) => isPublicEvStation(asset))
    .filter((asset) => {
      const query = stationQuery.trim().toLowerCase();
      if (!query) return true;
      return [asset.station_id, asset.asset_id, asset.asset_pcc_synthetic_bus_id, asset.synthetic_bus_id]
        .some((value) => String(value || '').toLowerCase().includes(query));
    })
    .sort((a, b) => Number(b.assigned_kw || 0) - Number(a.assigned_kw || 0))
    .slice(0, 18), [assets, stationQuery]);
  const handlePickStation = (asset) => {
    const assetKeys = [asset.asset_id, asset.synthetic_bus_id, asset.simbench_node_id, asset.asset_pcc_synthetic_bus_id];
    const load = firstById(loadMaps.totals, assetKeys);
    const componentKey = assetKeys.map((key) => String(key || '')).find((key) => loadMaps.components.has(key));
    const components = componentKey ? loadMaps.components.get(componentKey) || [] : [];
    onSelectAsset?.({ asset, load, components });
  };
  return (
    <section className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_420px]">
      <div className="rounded-3xl border border-[#22c55e]/20 bg-[#092217]/70 p-5">
        <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">EV Operations</div>
        <p className="mt-2 text-xs leading-relaxed text-[#d7ffe5]">
          Public station cards show only broad-coverage inventory and grid-placement fields first. Replay/session evidence stays behind trace detail because it is sparse and scenario-dependent.
        </p>
        <div className="mt-4 grid gap-3 md:grid-cols-4">
          <Stat label="Station fields" value="80%+ coverage" />
          <Stat label="Detail source" value={scenarioLoad ? 'API/static loaded' : 'static map'} />
          <Stat label="Current step" value={String(Number(currentStep) + 1)} />
          <Stat label="Scenario" value={selectedScenario?.scenario_family || 'n/a'} />
        </div>
        <div className="mt-5 rounded-2xl border border-[#22c55e]/20 bg-[#06170f] p-4">
          <div className="mb-4 flex flex-wrap gap-2">
            {[
              ['pccPath', 'Show local PCC path'],
              ['nearbyRisk', 'Show nearby grid risk'],
              ['pfReplay', 'Show PF replay'],
              ['advancedElectrical', 'Advanced electrical'],
            ].map(([key, label]) => (
              <Toggle
                key={key}
                active={evToggles[key]}
                onClick={() => setEvToggles((current) => ({ ...current, [key]: !current[key] }))}
              >
                {label}
              </Toggle>
            ))}
          </div>
          <label className="flex min-h-11 items-center gap-3 rounded-xl border border-[#22c55e]/25 bg-[#0b111a] px-3 text-sm text-[#dffbff]">
            <Search size={16} strokeWidth={2.2} aria-hidden="true" />
            <span className="sr-only">Search public EV stations</span>
            <input
              value={stationQuery}
              onChange={(event) => setStationQuery(event.target.value)}
              placeholder="Search station, asset, PCC bus..."
              className="min-w-0 flex-1 bg-transparent text-sm font-semibold outline-none placeholder:text-[#64748b]"
            />
          </label>
          <div className="mt-3 max-h-[360px] overflow-y-auto pr-1">
            {stations.length ? stations.map((station) => (
              <button
                key={station.synthetic_asset_placement_id || station.asset_id || station.station_id}
                type="button"
                onClick={() => handlePickStation(station)}
                className="mb-2 flex w-full cursor-pointer items-start justify-between gap-3 rounded-2xl border border-[#22c55e]/15 bg-[#0d1117] p-3 text-left transition-colors duration-200 hover:border-[#22c55e]/45 hover:bg-[#102019]"
              >
                <div className="min-w-0">
                  <div className="text-xs font-black text-[#eaffff]">{formatDisplayId(station.station_id || station.asset_id, 'station')}</div>
                  <div className="mt-1 text-[11px] leading-relaxed text-[#93a3bd]">
                    PCC {formatDisplayId(station.asset_pcc_synthetic_bus_id || station.synthetic_bus_id, 'node')}
                  </div>
                </div>
                <div className="shrink-0 rounded-xl border border-[#22c55e]/25 bg-[#22c55e]/10 px-3 py-2 text-right text-[10px] font-black text-[#bbf7d0]">
                  {number(station.assigned_kw || station.p_ev_capacity_kw, 0)} kW
                </div>
              </button>
            )) : (
              <div className="rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#ffe8bd]">
                No public EV station rows match this search in the selected area.
              </div>
            )}
          </div>
        </div>
        <EvRlAlignmentPanel
          selectedAsset={selected}
          selectedScenario={selectedScenario}
          scenarioLoad={scenarioLoad}
          recommendation={recommendation}
          recommendationRequest={recommendationRequest}
          recommendationStatus={recommendationStatus}
          recommendationError={recommendationError}
          roleMode={roleMode}
          onRefresh={onRefreshRecommendation}
          onSelectStation={onSelectRecommendedStation}
        />
      </div>
      <div>
        <EVStationHighCoverageCard
          asset={selected}
          areaDetail={areaDetail}
          showPlacement={evToggles.pccPath}
          showSource={evToggles.advancedElectrical}
        />
        {selected && !evToggles.pccPath && (
          <div className="mt-4 rounded-2xl border border-[#64748b]/25 bg-[#0b111a] p-4 text-xs leading-relaxed text-[#93a3bd]">
            Local PCC path is hidden in this EV view. Enable the toggle or open the station workspace Network Placement tab.
          </div>
        )}
        {selected && !evToggles.nearbyRisk && (
          <div className="mt-4 rounded-2xl border border-[#64748b]/25 bg-[#0b111a] p-4 text-xs leading-relaxed text-[#93a3bd]">
            Nearby grid risk is hidden. Enable the toggle or inspect the station Charts tab for voltage/loading timelines.
          </div>
        )}
        {evToggles.advancedElectrical && <ConnectorMetadataBlock asset={selected} areaDetail={areaDetail} />}
        {evToggles.pfReplay && <SessionReplayBlock trace={stationStrictTrace} summary={summary} />}
        {!evToggles.advancedElectrical && selected && (
          <div className="mt-4 rounded-2xl border border-[#22c55e]/20 bg-[#0b111a] p-4 text-xs leading-relaxed text-[#c8d0e6]">
            Advanced electrical connector/source rows are hidden. Use the station workspace Advanced tab or enable the toggle when needed.
          </div>
        )}
      </div>
    </section>
  );
}

function WhatIfSimulationPanel({ selectedRegionKey, selectedScenarioId, selectedAsset, currentStep, auth, opfStatus }) {
  const [peakKw, setPeakKw] = useState(50);
  const [durationSteps, setDurationSteps] = useState(4);
  const [scheduleMode, setScheduleMode] = useState('window');
  const [runRealPf, setRunRealPf] = useState(() => ['operator', 'admin', 'researcher'].includes(roleForAuth(auth)));
  const [job, setJob] = useState(null);
  const [jobError, setJobError] = useState('');
  const selected = selectedAsset?.asset || selectedAsset?.bus || selectedAsset?.transformer || null;

  useEffect(() => {
    setRunRealPf(['operator', 'admin', 'researcher'].includes(roleForAuth(auth)));
  }, [auth]);

  const buildScheduleRows = () => {
    const start = Math.max(0, Math.min(47, Number(currentStep || 0)));
    const duration = Math.max(1, Math.min(48, Number(durationSteps) || 1));
    const peak = Number(peakKw) || 0;
    return Array.from({ length: 48 }, (_, step) => {
      const inWindow = scheduleMode === 'full_day'
        ? true
        : scheduleMode === 'night'
          ? step <= 12 || step >= 38
          : step >= start && step < Math.min(48, start + duration);
      const pKw = inWindow ? peak : 0;
      return {
        time_index: step,
        p_kw: pKw,
        q_kvar: Math.round(pKw * 0.2 * 100) / 100,
        connector_type: 'operator-entered',
        session_id: `dashboard_what_if_${Date.now()}_${step}`,
        source: `operator_manual_${scheduleMode}`,
      };
    });
  };

  const submitJob = async () => {
    setJobError('');
    const rows = buildScheduleRows();
    try {
      const created = await createWhatIfSimulationJob({
        region_key: selectedRegionKey,
        scenario_id: selectedScenarioId,
        asset_id: selected?.asset_id || selected?.station_id || selected?.synthetic_asset_placement_id || selected?.synthetic_bus_id || null,
        pcc_bus_id: selected?.asset_pcc_synthetic_bus_id || selected?.synthetic_bus_id || selected?.electrical_node_id || null,
        schedule_rows: rows,
        run_real_pf: runRealPf,
        pf_mode: runRealPf ? 'peak' : 'screening',
      });
      setJob(created);
      setTimeout(async () => {
        try {
          setJob(await loadWhatIfSimulationJob(created.job_id));
        } catch {
          // The queued result will still be visible through refresh/poll.
        }
      }, 1500);
    } catch (error) {
      setJobError(error.message || String(error));
    }
  };

  return (
    <section className="grid gap-4">
      <OpfStatusPanel opfStatus={opfStatus} />
      <div className="rounded-3xl border border-[#60a5fa]/25 bg-[#0c1f34]/60 p-5">
        <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
          <div>
            <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bfdbfe]">48-step PF simulation composer</div>
            <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#dbeafe]">
              Builds a normalized all48 schedule for the selected asset/PCC and submits it to the local support server.
              Operator/admin roles default to pandapower replay; screening remains available when replay is unavailable.
            </p>
            <div className="mt-3 rounded-xl border border-[#60a5fa]/25 bg-[#111620] px-3 py-2 text-xs text-[#c8d0e6]">
              Selected target: {selected?.asset_id || selected?.station_id || selected?.synthetic_bus_id || selected?.electrical_node_id || 'click an EV station, service terminal, or bus first'}
            </div>
          </div>
          <div className="grid gap-3 md:grid-cols-5">
            <label className="text-xs text-[#dbeafe]">
              Added kW
              <input value={peakKw} onChange={(event) => setPeakKw(event.target.value)} type="number" min="0" className="mt-1 w-full rounded-xl border border-[#424655]/40 bg-[#111620] px-3 py-2 text-[#eaffff]" />
            </label>
            <label className="text-xs text-[#dbeafe]">
              Steps
              <input value={durationSteps} onChange={(event) => setDurationSteps(event.target.value)} type="number" min="1" max="48" className="mt-1 w-full rounded-xl border border-[#424655]/40 bg-[#111620] px-3 py-2 text-[#eaffff]" />
            </label>
            <label className="text-xs text-[#dbeafe]">
              Shape
              <select value={scheduleMode} onChange={(event) => setScheduleMode(event.target.value)} className="mt-1 w-full rounded-xl border border-[#424655]/40 bg-[#111620] px-3 py-2 text-[#eaffff]">
                <option value="window">Current window</option>
                <option value="night">Night shoulders</option>
                <option value="full_day">Full day</option>
              </select>
            </label>
            <label className="flex items-center gap-2 rounded-xl border border-[#424655]/40 bg-[#111620] px-3 py-2 text-xs text-[#dbeafe]">
              <input type="checkbox" checked={runRealPf} onChange={(event) => setRunRealPf(event.target.checked)} />
              PF replay
            </label>
            <button onClick={submitJob} className="rounded-xl border border-[#60a5fa]/40 bg-[#60a5fa]/15 px-4 py-2 text-xs font-black uppercase tracking-[0.16em] text-[#dbeafe]">
              {runRealPf ? 'Run PF replay' : 'Run screening'}
            </button>
          </div>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 text-xs md:grid-cols-4">
          <Stat label="Schedule rows" value="48" />
          <Stat label="Start step" value={String(Number(currentStep) + 1)} />
          <Stat label="Engine" value={runRealPf ? 'pandapower PF' : 'screening'} />
          <Stat label="OPF" value={opfStatus?.opf_controls_enabled ? 'available' : 'disabled'} />
        </div>
        {jobError && <div className="mt-4 rounded-2xl border border-[#ef4444]/30 bg-[#ef4444]/10 p-3 text-xs text-[#fecaca]">{jobError}</div>}
        {job && (
          <div className="mt-4 grid gap-3 md:grid-cols-4">
            <Stat label="Job" value={job.job_id} />
            <Stat label="Status" value={job.status} />
            <Stat label="Progress" value={`${number(job.progress)}%`} />
            <Stat label="Result" value={job.result?.state || job.result_label || 'queued'} />
          </div>
        )}
        {job?.result?.baseline_vs_proposed && (
          <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs text-[#c8d0e6]">
            <div className="font-black uppercase tracking-[0.16em] text-[#93a3bd]">Baseline vs proposed</div>
            <div className="mt-2 grid gap-2 md:grid-cols-3">
              <Stat label="Voltage min" value={`${number(job.result.baseline_vs_proposed.voltage_min_pu, 4)} p.u.`} />
              <Stat label="Max loading" value={`${number(job.result.baseline_vs_proposed.max_loading_percent, 1)}%`} />
              <Stat label="Engine" value={job.result.engine} />
            </div>
            <p className="mt-3 text-[#93a3bd]">{job.result.caveat}</p>
          </div>
        )}
      </div>
    </section>
  );
}

function findAreaTableRow(areaDetail, tableName, predicate) {
  const tables = areaDetail?.tables?.topology || {};
  const rows = tables[tableName] || [];
  return rows.find(predicate) || null;
}

function InspectorWorkspace({ eyebrow, title, onClose, children, demoLabel = '' }) {
  return (
    <div className="fixed inset-0 z-[5000] overflow-y-auto overflow-x-hidden bg-[#07101a]/96 p-2 text-[#eaffff] sm:p-3 md:p-6" role="dialog" aria-modal="true">
      <div className="mx-auto min-h-[calc(100vh-1rem)] w-full max-w-[1500px] rounded-2xl border border-[#424655]/45 bg-[#0b111a] shadow-[0_28px_120px_rgba(0,0,0,0.85)] md:min-h-[calc(100vh-3rem)] md:rounded-3xl">
        <div className="sticky top-0 z-20 rounded-t-2xl border-b border-[#253044] bg-[#0b111a]/96 px-3 py-3 backdrop-blur md:rounded-t-3xl md:px-6 md:py-4">
          <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <div className="text-[10px] font-black uppercase tracking-[0.22em] text-[#7f8aa3]">{eyebrow}</div>
                {demoLabel && <DataSourceChip kind="support api" label={demoLabel} detail="Pinned PR-D2 golden demo route." />}
              </div>
              <h2 className="mt-2 min-w-0 break-words text-xl font-black leading-tight md:text-2xl">{title || 'Selected object'}</h2>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="min-h-11 rounded-xl border border-[#424655]/45 bg-[#101722] px-4 py-2 text-sm font-bold text-[#dfe2eb] transition-colors hover:border-[#60a5fa]/50"
            >
              Close
            </button>
          </div>
        </div>
        <div className="min-w-0 p-3 sm:p-4 md:p-6">
          {children}
        </div>
      </div>
    </div>
  );
}

function AssetDetailPanel({
  selection,
  onClose,
  canReadRaw = true,
  roleMode = 'grid_operator',
  opfStatus = null,
  opfEvidence = null,
  opfOverlay = null,
  opfOverlayStatus = '',
  opfOverlayError = '',
  fallbackJob = null,
  fallbackJobError = '',
  initialDetailTab = null,
  demoLabel = '',
  advisoryLastKind = '',
  onEvaluateAdvisory,
  onEvaluateLiveAdvisory,
  onEvaluateEvCompanySchedule,
  onCancelFallback,
}) {
  const [detailTab, setDetailTab] = useState('summary');
  const [rawViewer, setRawViewer] = useState(null);
  const selectedIsEvStation = Boolean(selection?.asset && isPublicEvStation(selection.asset));
  const selectionKey = selection
    ? selection.area?.region_key
      || selection.asset?.asset_id
      || selection.asset?.station_id
      || selection.bus?.synthetic_bus_id
      || selection.edge?.synthetic_cable_id
      || selection.edge?.electrical_edge_id
      || 'selection'
    : '';
  useEffect(() => {
    setRawViewer(null);
    setDetailTab(initialDetailTab || 'summary');
  }, [initialDetailTab, selectionKey]);
  if (!selection) return null;
  const {
    area,
    asset,
    bus,
    edge,
    load,
    components,
    stepComponents,
    nodeStepLoad,
    busStepLoad,
    busResult,
    timeSeries,
    metricSeries,
    currentStep,
    selectedAssetScope,
    selectedAssetTrace,
    sessionTraceSummary: sessionSummary,
    stationTraceResponse,
    stationTraceStatus,
    stationTraceError,
    advisoryResult,
    advisoryStatus,
    advisoryError,
    advisoryProposalMapping,
    advisoryContext,
    advisoryContextStatus,
    advisoryContextError,
    selectedBusScope,
    localNetwork,
    scenarioGlobal,
    topologyMetadata,
    areaDetail,
    serverObjectDetail,
    objectDetailStatus,
    rawTopologyRecord,
    rawScenarioRecords,
    scenarioLoadStatus,
    scenarioLoadError,
    scenarioChartSourceKind,
    scenarioChartEmptyReason,
  } = selection;
  const selectedAssetActive = selectedAssetScope?.active_in_selected_scenario !== false;
  if (area) {
    return (
      <InspectorWorkspace eyebrow="Area workspace" title={regionDisplayCode(area)} onClose={onClose} demoLabel={demoLabel}>
        <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={canReadRaw} />
        <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
          <InspectorStat label="Nodes" value={number(area.node_count)} status="info" />
          <InspectorStat label="Cables" value={number(area.cable_count)} status="info" />
          <InspectorStat label="Assets" value={number(area.asset_count)} status="safe" />
          <InspectorStat label="Scenarios" value={number(area.scenario_count)} status="safe" />
        </div>
        <ScenarioCharts metrics={metricSeries} activeStep={currentStep} scopeLabel="Area selected scenario" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
        <CriticalElementDetails scenarioGlobal={scenarioGlobal} />
        <TopologyMetadataBlock metadata={topologyMetadata} />
        {canReadRaw && <AreaDataCatalog areaDetail={areaDetail} />}
      </InspectorWorkspace>
    );
  }
  if (edge) {
    const edgeSeries = rawScenarioRecords?.line_step_results || [];
    const maxLoading = edgeSeries.reduce((maxValue, row) => Math.max(maxValue, Number(row.loading_percent || 0)), 0);
    const edgeRawItems = [
      {
        title: 'Raw edge topology row',
        label: 'Open topology row',
        records: rawTopologyRecord ? [rawTopologyRecord] : [edge],
        maxRows: 1,
        description: 'The topology row used to draw this selected cable or transformer link.',
      },
      {
        title: 'Raw PF edge rows in selected scenario',
        label: 'Open PF rows',
        records: edgeSeries,
        maxRows: 6,
        description: 'Per-step solved PF rows matched to this edge in the selected scenario.',
      },
    ];
    return (
      <InspectorWorkspace eyebrow="Edge workspace" title={formatDisplayId(edge.synthetic_cable_id || edge.electrical_edge_id, 'node')} onClose={onClose} demoLabel={demoLabel}>
        <DetailTabs active={detailTab} onChange={setDetailTab} tabs={canReadRaw ? [...GENERAL_OBJECT_TABS, ['raw', 'Raw']] : GENERAL_OBJECT_TABS} />
        {detailTab === 'summary' && <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={false} />}
        {detailTab === 'metrics' ? (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <InspectorStat label="Max Loading" value={valueWithUnit(maxLoading, 1, '%')} status={severityForLoading(maxLoading)} />
              <InspectorStat label="Length" value={valueWithUnit(edge.route_length_km ?? edge.length_km, 4, 'km')} status="info" />
              <InspectorStat label="R total" value={valueWithUnit(edge.r_total_ohm, 5, 'ohm')} status="info" />
              <InspectorStat label="X total" value={valueWithUnit(edge.x_total_ohm, 5, 'ohm')} status="info" />
              <InspectorStat label="Rating" value={valueWithUnit(edge.max_i_ka, 3, 'kA')} status="info" />
              <InspectorStat label="Rows" value={number(edgeSeries.length)} status="safe" />
            </div>
            <DataProfileChart
              title="Selected-edge loading profile"
              series={edgeSeries.map((row) => ({ step: row.step, active_power_kw: row.loading_percent }))}
              activeStep={currentStep}
              valueKey="active_power_kw"
              unit="%"
              color="#f59e0b"
              noDataReason={
                scenarioLoadStatus === 'unavailable'
                  ? `Scenario payload is unavailable from the local PF API, so selected-edge PF rows cannot be resolved. ${scenarioLoadError || ''}`.trim()
                  : 'No PF edge row was found for this clicked cable in the selected critical-state scenario.'
              }
            />
          </>
        ) : detailTab === 'charts' || detailTab === 'network' ? (
          <>
            <ScenarioCharts metrics={metricSeries} activeStep={currentStep} scopeLabel="Scenario-global" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
            <CriticalElementDetails scenarioGlobal={scenarioGlobal} />
          </>
        ) : detailTab === 'provenance' ? (
          <TopologyMetadataBlock metadata={topologyMetadata} />
        ) : detailTab === 'advanced' ? (
          <>
            <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={canReadRaw} />
          </>
        ) : detailTab === 'raw' && canReadRaw ? (
          <RawActionGrid title="Edge data viewers" items={edgeRawItems} onOpen={setRawViewer} />
        ) : (
          null
        )}
        <TopologyMetadataBlock metadata={topologyMetadata} />
        <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs leading-relaxed text-[#c8d0e6]">
          <div><strong>From:</strong> {edge.from_synthetic_bus_id || edge.from_node_id || 'n/a'}</div>
          <div><strong>To:</strong> {edge.to_synthetic_bus_id || edge.to_node_id || 'n/a'}</div>
          <div><strong>Type:</strong> {edge.edge_type || edge.cable_role || 'n/a'}</div>
          <div><strong>Route truth:</strong> {edge.route_truth_status || 'n/a'}</div>
          <div><strong>Electrical truth:</strong> {edge.electrical_truth_status || 'n/a'}</div>
        </div>
        <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
      </InspectorWorkspace>
    );
  }
  if (bus) {
    const busRawItems = [
      {
        title: 'Raw node topology row',
        label: 'Open topology row',
        records: rawTopologyRecord ? [rawTopologyRecord] : [bus],
        maxRows: 1,
        description: 'The topology/source row used to draw this selected bus.',
      },
      {
        title: 'Raw injection rows on this bus',
        label: 'Open injection rows',
        records: rawScenarioRecords?.injections || [],
        maxRows: 6,
        description: 'Scenario injection rows matched to this bus.',
      },
      {
        title: 'Raw PF node rows in selected scenario',
        label: 'Open PF rows',
        records: rawScenarioRecords?.pf_node_labels || [],
        maxRows: 6,
        description: 'Per-step solved PF node rows matched to this bus.',
      },
    ];
    return (
      <InspectorWorkspace eyebrow="Bus workspace" title={formatDisplayId(bus.synthetic_bus_id, 'node')} onClose={onClose} demoLabel={demoLabel}>
        <DetailTabs active={detailTab} onChange={setDetailTab} tabs={canReadRaw ? [...GENERAL_OBJECT_TABS, ['raw', 'Raw']] : GENERAL_OBJECT_TABS} />
        {detailTab === 'summary' && <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={false} />}
        {detailTab === 'metrics' ? (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <InspectorStat label="Solved V" value={`${number(busResult?.vm_pu, 4)} p.u.`} status={severityForVoltage(busResult?.vm_pu)} />
              <InspectorStat label="Step P" value={valueWithUnit(busStepLoad?.active_power_kw, 1, 'kW')} status="info" />
              <InspectorStat label="Step Q" value={valueWithUnit(busStepLoad?.reactive_power_kvar, 1, 'kvar')} status="info" />
              <InspectorStat label="P Load" value={`${number(busResult?.p_load_mw, 4)} MW`} status="info" />
              <InspectorStat label="Q Load" value={`${number(busResult?.q_load_mvar, 4)} Mvar`} status="info" />
              <InspectorStat label="Min V" value={`${number(selectedBusScope?.min_vm_pu, 4)} p.u.`} status={severityForVoltage(selectedBusScope?.min_vm_pu)} />
            </div>
            <DataProfileChart
              title="Selected-local bus load profile"
              series={timeSeries}
              activeStep={currentStep}
              color="#60a5fa"
              noDataReason={
                scenarioLoadStatus === 'unavailable'
                  ? `Scenario payload is unavailable from the local PF API, so selected-bus PF rows cannot be resolved. ${scenarioLoadError || ''}`.trim()
                  : 'No PF bus time-series row was found for this bus in the selected critical-state scenario.'
              }
            />
          </>
        ) : detailTab === 'charts' || detailTab === 'network' ? (
          <>
            <LocalNetworkCharts localNetwork={localNetwork} activeStep={currentStep} />
            <ScenarioCharts metrics={metricSeries} activeStep={currentStep} scopeLabel="Scenario-global" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
            <CriticalElementDetails scenarioGlobal={scenarioGlobal} />
          </>
        ) : detailTab === 'provenance' ? (
          <TopologyMetadataBlock metadata={topologyMetadata} />
        ) : detailTab === 'advanced' ? (
          <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={canReadRaw} />
        ) : detailTab === 'raw' && canReadRaw ? (
          <RawActionGrid title="Bus data viewers" items={busRawItems} onOpen={setRawViewer} />
        ) : (
          null
        )}
        <TopologyMetadataBlock metadata={topologyMetadata} />
        <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs leading-relaxed text-[#c8d0e6]">
          <div><strong>Bus kind:</strong> {bus.bus_kind || 'n/a'}</div>
          <div><strong>Voltage level:</strong> {number(bus.nominal_voltage_kv, 2)} kV</div>
          <div><strong>Region:</strong> {compactRegionCode(bus.ukpn_region_id) || 'n/a'}</div>
          <div><strong>Truth status:</strong> {bus.truth_status || 'synthetic/representative bus'}</div>
          <div><strong>Current step:</strong> {Number(currentStep) + 1}</div>
        </div>
        <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
      </InspectorWorkspace>
    );
  }
  const assetRawItems = [
    {
      title: 'Raw asset / terminal row',
      label: 'Open asset row',
      records: rawTopologyRecord ? [rawTopologyRecord] : [asset],
      maxRows: 1,
      description: 'The source placement row for this clicked station, load point, or service terminal.',
    },
    {
      title: 'Raw injection rows in selected scenario',
      label: 'Open injection rows',
      records: rawScenarioRecords?.injections || [],
      maxRows: 6,
      description: 'Scenario injection rows matched to this selected point or its PCC fallback.',
    },
  ];
  if (selectedIsEvStation) {
    const evTabs = canReadRaw ? [...EV_STATION_TABS, ['raw', 'Raw']] : EV_STATION_TABS;
    const activeEvTab = evTabs.some(([key]) => key === detailTab) ? detailTab : 'summary';
    return (
      <InspectorWorkspace eyebrow="EV station workspace" title={assetDisplayName(asset)} onClose={onClose} demoLabel={demoLabel}>
        <DetailTabs active={activeEvTab} onChange={setDetailTab} tabs={evTabs} />

        {activeEvTab === 'summary' && (
          <StationSummaryPanel
            asset={asset}
            areaDetail={areaDetail}
            selectedAssetScope={selectedAssetScope}
            busResult={busResult}
            currentStep={currentStep}
          />
        )}

        {activeEvTab === 'charts' && (
          <StationChartsPanel
            timeSeries={timeSeries}
            currentStep={currentStep}
            selectedAssetScope={selectedAssetScope}
            localNetwork={localNetwork}
            metricSeries={metricSeries}
            scenarioChartSourceKind={scenarioChartSourceKind}
            scenarioChartEmptyReason={scenarioChartEmptyReason}
          />
        )}

        {activeEvTab === 'metrics' && (
          <StationMetricsPanel
            asset={asset}
            selectedAssetScope={selectedAssetScope}
            nodeStepLoad={nodeStepLoad}
            busResult={busResult}
            localNetwork={localNetwork}
            load={load}
            areaDetail={areaDetail}
            stationTraceResponse={stationTraceResponse}
          />
        )}

        {activeEvTab === 'sessions' && (
          <StationSessionsPanel
            selectedAssetTrace={selectedAssetTrace}
            sessionSummary={sessionSummary}
            stationTraceResponse={stationTraceResponse}
            stationTraceStatus={stationTraceStatus}
            stationTraceError={stationTraceError}
            currentStep={currentStep}
            roleMode={roleMode}
          />
        )}

        {activeEvTab === 'advisory' && (
          <StationAdvisoryPanel
            asset={asset}
            selectedAssetScope={selectedAssetScope}
            opfStatus={opfStatus}
            opfEvidence={opfEvidence}
            opfOverlay={opfOverlay}
            opfOverlayStatus={opfOverlayStatus}
            opfOverlayError={opfOverlayError}
            fallbackJob={fallbackJob}
            fallbackJobError={fallbackJobError}
            advisoryResult={advisoryResult}
            advisoryStatus={advisoryStatus}
            advisoryError={advisoryError}
            advisoryLastKind={advisoryLastKind}
            advisoryProposalMapping={advisoryProposalMapping}
            advisoryContext={advisoryContext}
            advisoryContextStatus={advisoryContextStatus}
            advisoryContextError={advisoryContextError}
            roleMode={roleMode}
            onEvaluateAdvisory={onEvaluateAdvisory}
            onEvaluateLiveAdvisory={onEvaluateLiveAdvisory}
            onEvaluateEvCompanySchedule={onEvaluateEvCompanySchedule}
            onCancelFallback={onCancelFallback}
          />
        )}

        {activeEvTab === 'network' && (
          <StationNetworkPlacementPanel asset={asset} topologyMetadata={topologyMetadata} roleMode={roleMode} />
        )}

        {activeEvTab === 'advanced' && (
          <div className="grid gap-4">
            <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={canReadRaw} />
            <ConnectorMetadataBlock asset={asset} areaDetail={areaDetail} />
            <TopologyMetadataBlock metadata={topologyMetadata} />
          </div>
        )}

        {activeEvTab === 'raw' && canReadRaw && (
          <RawActionGrid title="Load point data viewers" items={assetRawItems} onOpen={setRawViewer} />
        )}

        <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
      </InspectorWorkspace>
    );
  }
  return (
    <InspectorWorkspace eyebrow="Selected load point" title={assetDisplayName(asset)} onClose={onClose} demoLabel={demoLabel}>
      <DetailTabs active={detailTab} onChange={setDetailTab} tabs={canReadRaw ? [...GENERAL_OBJECT_TABS, ['raw', 'Raw']] : GENERAL_OBJECT_TABS} />
      {detailTab === 'summary' && <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={false} />}
      {detailTab === 'metrics' ? (
        <>
          {selectedAssetScope?.active_in_selected_scenario === false && (
            <div className="mt-4 rounded-2xl border border-[#f59e0b]/35 bg-[#f59e0b]/10 p-4 text-sm font-semibold text-[#ffe8bd]">
              {selectedAssetScope.no_data_reason}
            </div>
          )}
          {selectedAssetScope?.trace_is_fallback && (
            <div className="mt-4 rounded-2xl border border-[#60a5fa]/35 bg-[#60a5fa]/10 p-4 text-sm leading-relaxed text-[#dbeafe]">
              This clicked point has no direct station-level injection row in the selected scenario. Showing the electrically solved PCC/area EV replay trace instead, so the load is still inspectable without inventing a station-specific value.
            </div>
          )}
          <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <InspectorStat label="Step P" value={valueWithUnit(selectedAssetScope?.current_p_kw, 1, 'kW')} status="info" />
            <InspectorStat label="Step Q" value={valueWithUnit(selectedAssetScope?.current_q_kvar, 1, 'kvar')} status="info" />
            <InspectorStat label="Peak P" value={valueWithUnit(selectedAssetScope?.peak_p_kw, 1, 'kW')} status="info" />
            <InspectorStat label="Mean P" value={valueWithUnit(selectedAssetScope?.mean_p_kw, 1, 'kW')} status="info" />
            <InspectorStat label="Node/PCC P" value={valueWithUnit(nodeStepLoad?.active_power_kw ?? selectedAssetScope?.current_p_kw, 1, 'kW')} status="info" />
            <InspectorStat label="Scenarios" value={number(load?.scenario_count ?? areaDetail?.table_counts?.labels)} status="safe" />
            <InspectorStat label="Bus V" value={`${number(busResult?.vm_pu, 3)} p.u.`} status={severityForVoltage(busResult?.vm_pu)} />
            <InspectorStat label="Local max loading" value={valueWithUnit(localNetwork?.local_critical_element?.loading_percent, 1, '%')} status={severityForLoading(localNetwork?.local_critical_element?.loading_percent)} />
            <InspectorStat label="Trace rows" value={number(selectedAssetScope?.trace_row_count)} status="safe" />
            {!isPublicEvStation(asset) && <InspectorStat label="Session IDs" value={number(sessionSummary?.session_id_count)} status="safe" />}
          </div>
          <DataProfileChart
            title="Selected-local load point profile"
            series={timeSeries}
            activeStep={currentStep}
            color="#fb7185"
            yMaxHint={Math.max(Number(load?.peak_kw || 0), Number(asset?.assigned_kw || 0))}
            noDataReason={selectedAssetScope?.no_data_reason}
          />
          <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4">
            <LoadBars components={stepComponents?.length ? stepComponents.map((row) => ({
              component: row.injection_type || row.component || selectedAssetScope?.trace_label,
              peak_kw: row.active_power_kw,
            })) : selectedAssetActive ? components : []} />
          </div>
          <SessionReplayBlock
            trace={selectedAssetTrace && isPublicEvStation(asset) ? { ...selectedAssetTrace, stationStrictMode: true } : selectedAssetTrace}
            summary={sessionSummary}
          />
          <ConnectorMetadataBlock asset={asset} areaDetail={areaDetail} />
        </>
      ) : detailTab === 'charts' || detailTab === 'network' ? (
        <>
          <LocalNetworkCharts localNetwork={localNetwork} activeStep={currentStep} />
          <ScenarioCharts metrics={metricSeries} activeStep={currentStep} scopeLabel="Scenario-global" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
          <CriticalElementDetails scenarioGlobal={scenarioGlobal} />
        </>
      ) : detailTab === 'provenance' ? (
        <TopologyMetadataBlock metadata={topologyMetadata} />
      ) : detailTab === 'advanced' ? (
        <ServerObjectInspector detail={serverObjectDetail} status={objectDetailStatus} currentStep={currentStep} canReadRaw={canReadRaw} />
      ) : detailTab === 'raw' && canReadRaw ? (
        <RawActionGrid title="Load point data viewers" items={assetRawItems} onOpen={setRawViewer} />
      ) : (
        null
      )}
      <TopologyMetadataBlock metadata={topologyMetadata} />
      {!isPublicEvStation(asset) && <div className="mt-4 rounded-2xl border border-[#424655]/35 bg-[#101722] p-4 text-xs leading-relaxed text-[#c8d0e6]">
        <div><strong>Asset ID:</strong> {asset.asset_id}</div>
        <div><strong>Synthetic bus:</strong> {asset.synthetic_bus_id || 'n/a'}</div>
        <div><strong>Feeder bus:</strong> {asset.feeder_synthetic_bus_id || 'n/a'}</div>
        <div><strong>PCC bus:</strong> {asset.asset_pcc_synthetic_bus_id || 'n/a'}</div>
        <div><strong>SimBench node:</strong> {asset.simbench_node_id || 'n/a'}</div>
        <div><strong>Service edge:</strong> {asset.service_edge_id || 'n/a'}</div>
        <div><strong>Bus voltage:</strong> {number(busResult?.vm_pu, 4)} p.u.</div>
        <div><strong>Selected-local critical loading:</strong> {number(localNetwork?.local_critical_element?.loading_percent, 1)}%</div>
        <div><strong>Loading scope:</strong> {localNetwork?.local_metric_scope || 'Unavailable in current V3 payload'}</div>
        <div><strong>Assigned capacity:</strong> {number(asset.assigned_kw, 1)} kW</div>
        <div><strong>Placement truth:</strong> {asset.placement_truth_status || 'n/a'}</div>
        <div><strong>Trace scope:</strong> {selectedAssetScope?.trace_scope || 'n/a'}</div>
        <div><strong>Trace source:</strong> {selectedAssetScope?.local_profile_source || 'n/a'}</div>
        <div><strong>Current step:</strong> {Number(currentStep) + 1}</div>
      </div>}
      <RawDataModal item={rawViewer} onClose={() => setRawViewer(null)} />
    </InspectorWorkspace>
  );
}

export default function FinalTwinExplorer() {
  const { auth, hasPermission } = useAuth();
  const [bundleKey, setBundleKeyState] = useState(() => getFinalTwinBundleKey());
  const [startup, setStartup] = useState(null);
  const [loadedRegions, setLoadedRegions] = useState({});
  const [selectedRegionKey, setSelectedRegionKey] = useState('');
  const [visibleRegionKeys, setVisibleRegionKeys] = useState([]);
  const [layers, setLayers] = useState(() => {
    const fromUrl = roleModeFromUrl();
    if (!fromUrl) return DEFAULT_LAYERS;
    const resolved = resolvePermittedRoleMode(fromUrl, auth, hasPermission);
    return layersForViewScope(ROLE_MODES[resolved]?.defaultViewScope);
  });
  const [viewScope, setViewScope] = useState(() => {
    const fromUrl = roleModeFromUrl();
    if (!fromUrl) return 'scenario';
    const resolved = resolvePermittedRoleMode(fromUrl, auth, hasPermission);
    return ROLE_MODES[resolved]?.defaultViewScope || 'scenario';
  });
  const [panelMode, setPanelMode] = useState('full');
  const [baseMap, setBaseMap] = useState('dark');
  const [mapZoom, setMapZoom] = useState(8);
  const [selectedAsset, setSelectedAsset] = useState(null);
  const [selectedScenarioId, setSelectedScenarioId] = useState('');
  const [regionScenarioCoverage, setRegionScenarioCoverage] = useState(null);
  const [, setRegionScenarioCoverageStatus] = useState('');
  const [, setRegionScenarioCoverageError] = useState('');
  const [scenarioCoverage, setScenarioCoverage] = useState(null);
  const [scenarioCoverageStatus, setScenarioCoverageStatus] = useState('');
  const [scenarioCoverageError, setScenarioCoverageError] = useState('');
  const [scenarioLoad, setScenarioLoad] = useState(null);
  const [scenarioLoadStatus, setScenarioLoadStatus] = useState('');
  const [scenarioLoadError, setScenarioLoadError] = useState('');
  const [areaDetail, setAreaDetail] = useState(null);
  const [areaDetailStatus, setAreaDetailStatus] = useState('');
  const [objectDetail, setObjectDetail] = useState(null);
  const [objectDetailStatus, setObjectDetailStatus] = useState('');
  const [opfStatus, setOpfStatus] = useState(null);
  const [opfEvidence, setOpfEvidence] = useState(null);
  const [opfOverlay, setOpfOverlay] = useState(null);
  const [opfOverlayStatus, setOpfOverlayStatus] = useState('');
  const [opfOverlayError, setOpfOverlayError] = useState('');
  const [fallbackJob, setFallbackJob] = useState(null);
  const [fallbackJobError, setFallbackJobError] = useState('');
  const [evsideRecommendation, setEvsideRecommendation] = useState(null);
  const [evsideRecommendationRequest, setEvsideRecommendationRequest] = useState(null);
  const [evsideRecommendationStatus, setEvsideRecommendationStatus] = useState('');
  const [evsideRecommendationError, setEvsideRecommendationError] = useState('');
  const [currentStep, setCurrentStep] = useState(() => Math.max(0, Math.min(47, finalTwinUrlNumberParam('step', finalTwinUrlNumberParam('time_index', 0)))));
  const [isPlaying, setIsPlaying] = useState(false);
  const [error, setError] = useState('');
  const [workspaceView, setWorkspaceView] = useState(() => {
    const fromWorkspaceUrl = finalTwinUrlParam('workspace') || finalTwinUrlParam('view');
    if (fromWorkspaceUrl && WORKSPACE_CATALOG[fromWorkspaceUrl]) return fromWorkspaceUrl;
    const fromUrl = roleModeFromUrl();
    if (fromUrl) {
      const resolved = resolveRoleMode(fromUrl, auth);
      return ROLE_MODES[resolved]?.defaultWorkspace || 'overview';
    }
    const saved = localStorage.getItem('geas_final_twin_workspace_view');
    return saved || 'overview';
  });
  const [roleMode, setRoleMode] = useState(() => {
    const fromUrl = roleModeFromUrl();
    if (fromUrl) return resolvePermittedRoleMode(fromUrl, auth, hasPermission);
    const saved = localStorage.getItem(ROLE_MODE_STORAGE_KEY);
    return resolvePermittedRoleMode(saved, auth, hasPermission);
  });
  const [theme, setTheme] = useState(() => localStorage.getItem('geas_final_twin_theme') || 'dark');
  const [stationTrace, setStationTrace] = useState(null);
  const [stationTraceStatus, setStationTraceStatus] = useState('');
  const [stationTraceError, setStationTraceError] = useState('');
  const [advisoryContext, setAdvisoryContext] = useState(null);
  const [advisoryContextStatus, setAdvisoryContextStatus] = useState('');
  const [advisoryContextError, setAdvisoryContextError] = useState('');
  const [advisoryResult, setAdvisoryResult] = useState(null);
  const [advisoryStatus, setAdvisoryStatus] = useState('');
  const [advisoryError, setAdvisoryError] = useState('');
  const [advisoryLastKind, setAdvisoryLastKind] = useState('');
  const bundleInfo = getFinalTwinBundleInfo(bundleKey);
  const roleConfig = ROLE_MODES[roleMode] || ROLE_MODES.grid_operator;
  const workspaceOptions = useMemo(() => workspaceOptionsForRole(roleMode, hasPermission), [roleMode, hasPermission]);
  const demoPreset = normalizedDemoValue(finalTwinUrlParam('demo') || '');
  const activeDemoPreset = useMemo(() => demoPresetConfig(demoPreset), [demoPreset]);
  const [requestedAuditId] = useState(() => finalTwinUrlParam('audit_id'));
  const [requestedFallbackJobId, setRequestedFallbackJobId] = useState(() => finalTwinUrlParam('fallback_job_id'));
  const videoMode = finalTwinVideoMode();
  const requestedDetailTab = finalTwinUrlParam('station_tab') || finalTwinUrlParam('tab') || null;
  const [scenarioResolutionNotice, setScenarioResolutionNotice] = useState(null);
  const [scenarioFilters, setScenarioFilters] = useState(() => ({
    ...SCENARIO_FILTER_DEFAULTS,
    search: finalTwinUrlParam('scenario_search') || SCENARIO_FILTER_DEFAULTS.search,
    readiness: finalTwinUrlParam('scenario_filter') || SCENARIO_FILTER_DEFAULTS.readiness,
    evBucket: finalTwinUrlParam('ev_bucket') || SCENARIO_FILTER_DEFAULTS.evBucket,
    areaStress: finalTwinUrlParam('area_stress') || SCENARIO_FILTER_DEFAULTS.areaStress,
    scenarioStress: finalTwinUrlParam('scenario_stress') || SCENARIO_FILTER_DEFAULTS.scenarioStress,
    scenarioClass: finalTwinUrlParam('scenario_class') || SCENARIO_FILTER_DEFAULTS.scenarioClass,
    familyType: finalTwinUrlParam('family_type') || SCENARIO_FILTER_DEFAULTS.familyType,
  }));
  const [scenarioFilterDraft, setScenarioFilterDraft] = useState(() => ({ ...scenarioFilters }));
  const [regionSearch, setRegionSearch] = useState('');

  const applyViewScope = useCallback((scope) => {
    setViewScope(scope);
    setLayers(layersForViewScope(scope));
  }, []);

  useEffect(() => {
    localStorage.setItem('geas_final_twin_workspace_view', workspaceView);
  }, [workspaceView]);

  useEffect(() => {
    localStorage.setItem(ROLE_MODE_STORAGE_KEY, roleMode);
  }, [roleMode]);

  useEffect(() => {
    localStorage.setItem('geas_final_twin_theme', theme);
    if (theme === 'light' || theme === 'ev-provider-light') setBaseMap('roads');
    if (theme === 'dark' || theme === 'high-contrast') setBaseMap('dark');
  }, [theme]);

  useEffect(() => {
    if (!activeDemoPreset) return;
    if (activeDemoPreset.bundleKey && activeDemoPreset.bundleKey !== bundleKey) {
      const resolved = setFinalTwinBundleKey(activeDemoPreset.bundleKey);
      setBundleKeyState(resolved);
    }
    const permittedPresetRole = activeDemoPreset.role
      ? resolvePermittedRoleMode(activeDemoPreset.role, auth, hasPermission)
      : null;
    if (permittedPresetRole && roleMode !== permittedPresetRole) {
      setRoleMode(permittedPresetRole);
    }
    if (activeDemoPreset.workspace && WORKSPACE_CATALOG[activeDemoPreset.workspace] && workspaceView !== activeDemoPreset.workspace) {
      setWorkspaceView(activeDemoPreset.workspace);
    }
    if (activeDemoPreset.viewScope && viewScope !== activeDemoPreset.viewScope) {
      setViewScope(activeDemoPreset.viewScope);
    }
    if (activeDemoPreset.layerPreset && LAYER_PRESETS[activeDemoPreset.layerPreset]) {
      setLayers(LAYER_PRESETS[activeDemoPreset.layerPreset]);
    }
    if (Number.isFinite(Number(activeDemoPreset.timeIndex)) && Number(currentStep) !== Number(activeDemoPreset.timeIndex)) {
      setCurrentStep(Math.max(0, Math.min(47, Number(activeDemoPreset.timeIndex))));
    }
    writeFinalTwinUrlState({
      role: permittedPresetRole || activeDemoPreset.role,
      twin: activeDemoPreset.bundleKey,
      region: activeDemoPreset.regionKey,
      scenario: activeDemoPreset.scenarioId,
      object_type: activeDemoPreset.objectType,
      object_id: activeDemoPreset.stationId,
      station_id: activeDemoPreset.stationId,
      workspace: activeDemoPreset.workspace,
      tab: activeDemoPreset.stationTab,
      time_index: activeDemoPreset.timeIndex,
      step: activeDemoPreset.timeIndex,
      layer: activeDemoPreset.layerPreset,
      advisory_kind: activeDemoPreset.advisoryKind,
    });
  }, [activeDemoPreset, auth, bundleKey, currentStep, hasPermission, roleMode, viewScope, workspaceView]);

  useEffect(() => {
    if (canUseRoleMode(roleMode, hasPermission)) return;
    const fallbackRole = resolvePermittedRoleMode(null, auth, hasPermission);
    const fallbackConfig = ROLE_MODES[fallbackRole] || ROLE_MODES.grid_operator;
    setRoleMode(fallbackRole);
    writeFinalTwinUrlState({ role: fallbackRole, workspace: fallbackConfig.defaultWorkspace });
    applyViewScope(fallbackConfig.defaultViewScope || 'scenario');
  }, [applyViewScope, auth, hasPermission, roleMode]);

  useEffect(() => {
    if (isPublicGuestAuth(auth)) {
      setOpfStatus({
        status: 'restricted',
        opf_controls_enabled: false,
        operator_label: 'OPF status restricted in public guest mode',
        caveat: 'Sign in with elevated access to inspect OPF service status.',
      });
      return undefined;
    }
    let active = true;
    loadFinalTwinOpfStatus()
      .then((payload) => {
        if (active) setOpfStatus(payload);
      })
      .catch((err) => {
        if (active) {
          setOpfStatus({
            status: 'disabled',
            opf_controls_enabled: false,
            operator_label: 'OPF status unavailable',
            caveat: err?.message || 'Local PF support API is not running.',
          });
        }
      });
    return () => {
      active = false;
    };
  }, [auth]);

  useEffect(() => {
    if (!selectedRegionKey || !selectedScenarioId || bundleKey !== 'v3') {
      setOpfEvidence(null);
      return undefined;
    }
    if (isPublicGuestAuth(auth)) {
      setOpfEvidence({
        status: 'restricted',
        source_kind: 'opf_ac_pf_evidence',
        safe_for_dashboard_overlay: false,
        message: 'OPF evidence inspection requires elevated access.',
      });
      return undefined;
    }
    let active = true;
    loadFinalTwinScenarioOpfEvidence(selectedRegionKey, selectedScenarioId)
      .then((payload) => {
        if (active) setOpfEvidence(payload);
      })
      .catch((err) => {
        if (active) {
          setOpfEvidence({
            status: 'unavailable',
            source_kind: 'opf_ac_pf_evidence',
            safe_for_dashboard_overlay: false,
            message: err?.message || 'Selected-scenario OPF evidence endpoint unavailable.',
          });
        }
      });
    return () => {
      active = false;
    };
  }, [auth, bundleKey, selectedRegionKey, selectedScenarioId]);

  useEffect(() => {
    if (!selectedRegionKey || !selectedScenarioId || bundleKey !== 'v3') {
      setOpfOverlay(null);
      setOpfOverlayStatus('');
      setOpfOverlayError('');
      return undefined;
    }
    if (isPublicGuestAuth(auth)) {
      setOpfOverlay(null);
      setOpfOverlayStatus('restricted');
      setOpfOverlayError('OPF overlay inspection requires elevated access.');
      return undefined;
    }
    let active = true;
    setOpfOverlay(null);
    setOpfOverlayStatus('loading');
    setOpfOverlayError('');
    loadScenarioOpfOverlay(selectedRegionKey, selectedScenarioId)
      .then((payload) => {
        if (!active) return;
        setOpfOverlay(payload);
        setOpfOverlayStatus(payload?.status || 'available');
      })
      .catch((err) => {
        if (!active) return;
        setOpfOverlay(null);
        setOpfOverlayStatus('unavailable');
        setOpfOverlayError(err?.message || 'Validated OPF overlay is unavailable for this scenario.');
      });
    return () => {
      active = false;
    };
  }, [auth, bundleKey, selectedRegionKey, selectedScenarioId]);

  useEffect(() => {
    if (!workspaceOptions.length) return;
    if (!workspaceOptions.some((item) => item.key === workspaceView)) {
      const preferred = workspaceOptions.find((item) => item.key === roleConfig.defaultWorkspace) || workspaceOptions[0];
      setWorkspaceView(preferred.key);
    }
  }, [roleConfig.defaultWorkspace, workspaceOptions, workspaceView]);

  useEffect(() => {
    let active = true;
    setStartup(null);
    setLoadedRegions({});
    setSelectedRegionKey('');
    setVisibleRegionKeys([]);
    setSelectedAsset(null);
    setSelectedScenarioId('');
    setRegionScenarioCoverage(null);
    setRegionScenarioCoverageStatus('');
    setRegionScenarioCoverageError('');
    setScenarioCoverage(null);
    setScenarioCoverageStatus('');
    setScenarioCoverageError('');
    setScenarioLoad(null);
    setScenarioLoadStatus('');
    setScenarioLoadError('');
    setAreaDetail(null);
    setAreaDetailStatus('');
    setObjectDetail(null);
    setObjectDetailStatus('');
    setScenarioResolutionNotice(null);
    setError('');
    loadFinalTwinStartup(bundleKey)
      .then(async (payload) => {
        if (!active) return;
        setStartup(payload);
        const requestedScenarioId = activeDemoPreset?.scenarioId || finalTwinUrlParam('scenario') || finalTwinUrlParam('scenario_id');
        const requestedRegionKey = activeDemoPreset?.regionKey || finalTwinUrlParam('region') || finalTwinUrlParam('region_key');
        if (bundleKey === 'v3' && requestedScenarioId && requestedRegionKey) {
          try {
            const supportResolution = await resolveFinalTwinScenarioWithSupport(requestedRegionKey, requestedScenarioId, { bundleKey });
            if (!active) return;
            if (['exact', 'safe_key_exact', 'resolved'].includes(supportResolution?.status) && supportResolution.resolved_scenario_id) {
              setSelectedScenarioId(supportResolution.resolved_scenario_id);
              setSelectedRegionKey(requestedRegionKey);
              setScenarioResolutionNotice(supportResolution.status === 'exact' ? null : {
                status: supportResolution.status,
                warning: supportResolution.message,
                ambiguity: false,
                candidateCount: supportResolution.candidate_count || 1,
                candidates: supportResolution.candidates || [],
              });
              if (supportResolution.resolved_scenario_id !== requestedScenarioId) {
                writeFinalTwinUrlState({ scenario: supportResolution.resolved_scenario_id, region: requestedRegionKey });
              }
              return;
            }
            if (['ambiguous', 'unresolved', 'index_missing'].includes(supportResolution?.status)) {
              setSelectedScenarioId(requestedScenarioId);
              setSelectedRegionKey(requestedRegionKey);
              setScenarioResolutionNotice({
                status: supportResolution.status,
                warning: supportResolution.message,
                ambiguity: supportResolution.status === 'ambiguous',
                candidateCount: supportResolution.candidate_count || 0,
                candidates: supportResolution.candidates || [],
              });
              return;
            }
          } catch {
            // Fall back to static bundle resolution when the support API is not running.
          }
        }
        const scenarioResolution = requestedScenarioId
          ? resolveFinalTwinScenarioId(payload.scenarioIndex || [], requestedScenarioId, requestedRegionKey)
          : null;
        if (scenarioResolution?.scenario) {
          setSelectedScenarioId(scenarioResolution.scenario.scenario_id);
          setSelectedRegionKey(scenarioResolution.scenario.region_key);
          setScenarioResolutionNotice(scenarioResolution.warning ? scenarioResolution : null);
          if (scenarioResolution.scenario.scenario_id !== requestedScenarioId) {
            writeFinalTwinUrlState({ scenario: scenarioResolution.scenario.scenario_id, region: scenarioResolution.scenario.region_key });
          }
          return;
        }
        if (scenarioResolution?.warning) {
          setScenarioResolutionNotice(scenarioResolution);
          if (requestedScenarioId && requestedRegionKey && ['ambiguous', 'unresolved'].includes(scenarioResolution.status)) {
            setSelectedScenarioId(requestedScenarioId);
            setSelectedRegionKey(requestedRegionKey);
            return;
          }
        }
        if (requestedRegionKey && (payload.regionIndex || []).some((region) => region.region_key === requestedRegionKey)) {
          setSelectedRegionKey(requestedRegionKey);
        }
        const firstScenario = [...(payload.scenarioIndex || [])]
          .filter((scenario) => !requestedRegionKey || scenario.region_key === requestedRegionKey)
          .sort((a, b) => compareScenariosByTruth(a, b, { trainingBundle: bundleKey === 'empirical-balanced' }))[0];
        if (firstScenario) {
          setSelectedScenarioId(firstScenario.scenario_id);
          if (!requestedRegionKey) setSelectedRegionKey(firstScenario.region_key);
        } else {
          const firstEvDenseRegion = [...payload.regionIndex]
            .filter((region) => Number(region.public_station_count || 0) > 0)
            .sort((a, b) => Number(b.public_station_count || 0) - Number(a.public_station_count || 0))[0];
          const firstDepot = payload.regionIndex.find((region) => Number(region.depot_count || 0) > 0);
          if (firstEvDenseRegion || firstDepot) setSelectedRegionKey((firstEvDenseRegion || firstDepot).region_key);
        }
      })
      .catch((err) => setError(err.message));
    return () => {
      active = false;
    };
  }, [activeDemoPreset, bundleKey]);

  useEffect(() => {
    // Region markers are summary-only. Loading every visible topology chunk
    // generated request storms and restarted the support service on the
    // 8 GiB deployment. Load the selected region only.
    const keys = Array.from(new Set([selectedRegionKey].filter(Boolean)));
    keys.forEach((key) => {
      if (loadedRegions[key]) return;
      loadFinalTwinRegion(key, bundleKey)
        .then((payload) => {
          setLoadedRegions((current) => ({ ...current, [key]: payload }));
        })
        .catch((err) => setError(err.message));
    });
  }, [selectedRegionKey, loadedRegions, bundleKey]);

  useEffect(() => {
    if (!selectedRegionKey || bundleKey !== 'v3') {
      setRegionScenarioCoverage(null);
      setRegionScenarioCoverageStatus('');
      setRegionScenarioCoverageError('');
      return;
    }
    let active = true;
    setRegionScenarioCoverageStatus('loading');
    setRegionScenarioCoverageError('');
    loadFinalTwinRegionScenarioCoverage(selectedRegionKey, { bundleKey })
      .then((payload) => {
        if (!active) return;
        setRegionScenarioCoverage(payload);
        setRegionScenarioCoverageStatus(payload?.status || 'loaded');
      })
      .catch((err) => {
        if (!active) return;
        setRegionScenarioCoverage(null);
        setRegionScenarioCoverageStatus('unavailable');
        setRegionScenarioCoverageError(err?.message || 'Scenario coverage unavailable');
      });
    return () => {
      active = false;
    };
  }, [selectedRegionKey, bundleKey]);

  useEffect(() => {
    if (!selectedScenarioId || !selectedRegionKey || bundleKey !== 'v3') {
      setScenarioCoverage(null);
      setScenarioCoverageStatus('');
      setScenarioCoverageError('');
      return;
    }
    let active = true;
    setScenarioCoverage(null);
    setScenarioCoverageStatus('loading');
    setScenarioCoverageError('');
    loadFinalTwinScenarioCoverage(selectedRegionKey, selectedScenarioId, { bundleKey })
      .then((payload) => {
        if (!active) return;
        setScenarioCoverage(payload);
        setScenarioCoverageStatus(payload?.status || 'loaded');
      })
      .catch((err) => {
        if (!active) return;
        setScenarioCoverage(null);
        setScenarioCoverageStatus('unavailable');
        setScenarioCoverageError(err?.message || 'Scenario coverage unavailable');
      });
    return () => {
      active = false;
    };
  }, [selectedRegionKey, selectedScenarioId, bundleKey]);

  useEffect(() => {
    if (!selectedScenarioId || !selectedRegionKey) {
      return;
    }
    if (bundleKey === 'v3') {
      if (scenarioCoverageStatus === 'loading') return;
      if (!scenarioCoverage && scenarioCoverageStatus !== 'unavailable') return;
      if (scenarioCoverage && !scenarioCoverage.support_payload_available) {
        setScenarioLoad(null);
        setScenarioLoadStatus('unavailable');
        setScenarioLoadError(scenarioCoverage.message || `Scenario coverage is ${scenarioCoverage.status}; detailed PF chunks are not available.`);
        return;
      }
      if (!scenarioCoverage && scenarioCoverageStatus === 'unavailable') {
        setScenarioLoad(null);
        setScenarioLoadStatus('unavailable');
        setScenarioLoadError(scenarioCoverageError || 'Scenario coverage unavailable; skipping heavy PF payload load.');
        return;
      }
    }
    let active = true;
    setScenarioLoad(null);
    setScenarioLoadStatus('loading');
    setScenarioLoadError('');
    loadFinalTwinScenarioLoadForBundle(selectedRegionKey, selectedScenarioId, bundleKey)
      .then((payload) => {
        if (!active) return;
        setScenarioLoad(payload);
        setScenarioLoadStatus('loaded');
        setScenarioLoadError('');
      })
      .catch((err) => {
        if (!active) return;
        setScenarioLoad(null);
        setScenarioLoadStatus('unavailable');
        setScenarioLoadError(err?.message || 'Scenario payload unavailable');
      });
    return () => {
      active = false;
    };
  }, [selectedRegionKey, selectedScenarioId, bundleKey, scenarioCoverage, scenarioCoverageStatus, scenarioCoverageError]);

  useEffect(() => {
    if (!selectedRegionKey || roleMode !== 'admin') {
      setAreaDetail(null);
      setAreaDetailStatus(roleMode === 'admin' ? '' : 'deferred');
      return;
    }
    let active = true;
    setAreaDetailStatus('loading');
    loadFinalTwinAreaDetailForBundle(selectedRegionKey, bundleKey)
      .then((payload) => {
        if (!active) return;
        setAreaDetail(payload);
        setAreaDetailStatus('loaded');
      })
      .catch(() => {
        if (!active) return;
        setAreaDetail(null);
        setAreaDetailStatus('unavailable');
      });
    return () => {
      active = false;
    };
  }, [selectedRegionKey, bundleKey, roleMode]);

  const selectedObjectRequest = useMemo(
    () => operatorObjectRequestForSelection(selectedAsset),
    [selectedAsset],
  );

  useEffect(() => {
    if (!selectedRegionKey || !selectedObjectRequest?.objectId || roleMode !== 'admin') {
      setObjectDetail(null);
      setObjectDetailStatus(roleMode === 'admin' ? '' : 'deferred');
      return;
    }
    if (bundleKey !== 'v3') {
      setObjectDetail(null);
      setObjectDetailStatus('planned_topology_static');
      return;
    }
    let active = true;
    setObjectDetail(null);
    setObjectDetailStatus('loading');
    loadFinalTwinObjectDetailForBundle(selectedRegionKey, selectedObjectRequest.objectType, selectedObjectRequest.objectId, {
      scenarioId: selectedScenarioId,
      step: currentStep,
      bundleKey,
    })
      .then((payload) => {
        if (!active) return;
        setObjectDetail(payload);
        setObjectDetailStatus('loaded');
      })
      .catch((err) => {
        if (!active) return;
        const apiUnavailable = String(err?.message || '').includes('Local PF support API unavailable');
        setObjectDetail({
          object_type: selectedObjectRequest.objectType,
          object_id: selectedObjectRequest.objectId,
          role: roleForAuth(auth),
          bundle_truth_status: {
            label: apiUnavailable ? 'PF support API offline' : 'Local object endpoint unavailable',
            has_local_pf_labels: bundleKey === 'v3',
          },
          availability: {
            object_found: false,
            api_unavailable: apiUnavailable,
            scenario_error: apiUnavailable ? null : (err?.message || 'Object detail endpoint unavailable'),
            hidden_missing_fields: true,
          },
          field_groups: [],
          series: {},
          simulation_capabilities: {},
        });
        setObjectDetailStatus('unavailable');
      });
    return () => {
      active = false;
    };
  }, [auth, bundleKey, currentStep, roleMode, selectedObjectRequest, selectedRegionKey, selectedScenarioId]);

  const selectedStationAsset = selectedAsset?.asset && isPublicEvStation(selectedAsset.asset) ? selectedAsset.asset : null;

  useEffect(() => {
    if (!fallbackJob || !selectedStationAsset || !selectedScenarioId) return;
    const stationId = selectedStationAsset.station_id || selectedStationAsset.asset_id;
    const stationMismatch = fallbackJob.station_id && String(fallbackJob.station_id) !== String(stationId);
    const scenarioMismatch = fallbackJob.scenario_id && String(fallbackJob.scenario_id) !== String(selectedScenarioId);
    if (!stationMismatch && !scenarioMismatch) return;
    setFallbackJob(null);
    setFallbackJobError('');
    setRequestedFallbackJobId('');
    writeFinalTwinUrlState({ fallback_job_id: null });
  }, [fallbackJob, selectedScenarioId, selectedStationAsset]);

  useEffect(() => {
    if (!selectedRegionKey || !selectedScenarioId || !selectedStationAsset) {
      setStationTrace(null);
      setStationTraceStatus('');
      setStationTraceError('');
      setAdvisoryResult(null);
      setAdvisoryStatus('');
      setAdvisoryError('');
      setAdvisoryLastKind('');
      return;
    }
    let active = true;
    setStationTrace(null);
    setStationTraceStatus('loading');
    setStationTraceError('');
    loadFinalTwinStationSessionsForBundle(selectedRegionKey, selectedStationAsset.station_id || selectedStationAsset.asset_id, {
      scenarioId: selectedScenarioId,
      assetId: selectedStationAsset.asset_id,
      syntheticBusId: selectedStationAsset.synthetic_bus_id,
      pccBusId: selectedStationAsset.asset_pcc_synthetic_bus_id,
      bundleKey,
    })
      .then((payload) => {
        if (!active) return;
        setStationTrace({
          ...(payload?.trace || {}),
          mode: payload?.mode || payload?.trace?.mode,
          truth_label: payload?.truth_label || payload?.trace?.truth_label,
          time_series: payload?.ledger_available
            ? (payload?.timeline || []).map((row) => ({
                step: row.time_index,
                active_power_kw: row.p_ev_kw,
                reactive_power_kvar: row.q_ev_kvar,
                active_session_count: row.active_session_count,
              }))
            : payload?.trace?.time_series,
          ledger_available: Boolean(payload?.ledger_available),
          ledger_status: payload?.ledger_available ? 'available' : 'missing',
          sessions: payload?.sessions || [],
          join_diagnostics: payload?.join_diagnostics || null,
          join_failure_sample: payload?.join_failure_sample || [],
          sessions_mode: payload?.mode,
          sessions_message: payload?.message,
        });
        setStationTraceStatus(payload?.data_status || payload?.trace?.source_status || 'loaded');
        setStationTraceError('');
      })
      .catch((err) => {
        if (!active) return;
        setStationTrace(null);
        setStationTraceStatus('frontend_fallback');
        setStationTraceError(err?.message || 'Station trace endpoint unavailable');
      });
    return () => {
      active = false;
    };
  }, [bundleKey, selectedRegionKey, selectedScenarioId, selectedStationAsset]);

  useEffect(() => {
    if (!selectedRegionKey || !selectedScenarioId) {
      setAdvisoryContext(null);
      setAdvisoryContextStatus('');
      setAdvisoryContextError('');
      return undefined;
    }
    let active = true;
    setAdvisoryContext(null);
    setAdvisoryContextStatus('loading');
    setAdvisoryContextError('');
    loadFinalTwinAdvisoryContextForBundle(selectedRegionKey, selectedScenarioId, { bundleKey })
      .then((payload) => {
        if (!active) return;
        setAdvisoryContext(payload);
        setAdvisoryContextStatus(payload?.status || 'loaded');
        setAdvisoryContextError('');
      })
      .catch((err) => {
        if (!active) return;
        setAdvisoryContext(null);
        setAdvisoryContextStatus('missing');
        setAdvisoryContextError(err?.message || 'Advisory snapshot bridge unavailable');
      });
    return () => {
      active = false;
    };
  }, [bundleKey, selectedRegionKey, selectedScenarioId]);

  useEffect(() => {
    if (!selectedStationAsset || !selectedScenarioId) return undefined;
    if (demoPreset === 'advisory_fixture' || demoPreset === 'advisory') return undefined;
    let active = true;
    const stationId = selectedStationAsset.station_id || selectedStationAsset.asset_id;
    setAdvisoryStatus('persisted_lookup');
    restorePersistedAdvisory({
      auditId: requestedAuditId,
      stationId,
      scenarioId: selectedScenarioId,
    })
      .then((persisted) => {
        if (!active) return;
        if (!persisted) {
          setAdvisoryStatus('');
          return;
        }
        setAdvisoryResult(persisted);
        setAdvisoryStatus('persisted');
        setAdvisoryError('');
        setAdvisoryLastKind('persisted_exact');
        writeFinalTwinUrlState({ audit_id: persisted.audit_id });
      })
      .catch((err) => {
        if (!active) return;
        setAdvisoryStatus('persisted_unavailable');
        setAdvisoryError(err?.message || 'Persisted advisory lookup unavailable.');
      });
    return () => {
      active = false;
    };
  }, [demoPreset, requestedAuditId, selectedScenarioId, selectedStationAsset]);

  useEffect(() => {
    const fallbackJobId = requestedFallbackJobId
      || advisoryResult?.fallback?.job_id
      || fallbackJob?.job_id;
    if (!fallbackJobId || !selectedStationAsset || !selectedScenarioId) return undefined;
    let active = true;
    let timer = null;
    const stationId = selectedStationAsset.station_id || selectedStationAsset.asset_id;
    const poll = async () => {
      try {
        const job = await loadFallbackJob(fallbackJobId);
        if (!active) return;
        setFallbackJob(job);
        setFallbackJobError('');
        setRequestedFallbackJobId(job.job_id);
        writeFinalTwinUrlState({ fallback_job_id: job.job_id });
        if (job.state === 'complete' && job.result_audit_id && advisoryResult?.audit_id !== job.result_audit_id) {
          const persisted = await restorePersistedAdvisory({
            auditId: job.result_audit_id,
            stationId,
            scenarioId: selectedScenarioId,
          });
          if (active && persisted) {
            setAdvisoryResult(persisted);
            setAdvisoryStatus('persisted');
            setAdvisoryError('');
            setAdvisoryLastKind('persisted_fallback');
            writeFinalTwinUrlState({ audit_id: persisted.audit_id || job.result_audit_id });
          }
        }
        if (!fallbackJobTerminal(job)) {
          timer = window.setTimeout(poll, 1500);
        }
      } catch (err) {
        if (!active) return;
        setFallbackJobError(err?.message || 'Fallback job polling failed.');
      }
    };
    poll();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [
    advisoryResult?.audit_id,
    advisoryResult?.fallback?.job_id,
    fallbackJob?.job_id,
    requestedFallbackJobId,
    selectedScenarioId,
    selectedStationAsset,
  ]);

  const runStationAdvisoryFixture = useCallback(async (kind = 'OK') => {
    const fixture = fixtureByKind(kind);
    setAdvisoryStatus('loading');
    setAdvisoryError('');
    setAdvisoryLastKind(kind);
    setFallbackJob(null);
    setFallbackJobError('');
    setRequestedFallbackJobId('');
    writeFinalTwinUrlState({ audit_id: null, fallback_job_id: null });
    try {
      const advisory = await evaluateFixtureResponse(fixture);
      setAdvisoryResult({
        ...advisory,
        fixture_kind: kind,
        source_status: 'fixture',
        api_evaluation_status: 'advisory_api_evaluated_fixture',
      });
      setAdvisoryStatus('loaded');
    } catch (err) {
      setAdvisoryResult({
        ...fixture,
        fixture_kind: kind,
        source_status: 'fixture',
        fallback_reason: err?.message || 'Advisory API unavailable',
      });
      setAdvisoryStatus('fixture_fallback');
      setAdvisoryError(err?.message || 'Advisory API unavailable');
    }
  }, []);

  const runSelectedStationAdvisoryProposal = useCallback(async (mapping) => {
    setAdvisoryStatus('loading');
    setAdvisoryError('');
    setAdvisoryLastKind('live_selected_station');
    try {
      const { advisory } = await evaluateSelectedStationProposal(mapping);
      setAdvisoryResult(advisory);
      setAdvisoryStatus('loaded');
      const fallbackJobId = advisory?.fallback?.job_id || null;
      setRequestedFallbackJobId(fallbackJobId || '');
      writeFinalTwinUrlState({
        audit_id: advisory.audit_id || null,
        fallback_job_id: fallbackJobId,
      });
      if (fallbackJobId) {
        try {
          const job = await loadFallbackJob(fallbackJobId);
          setFallbackJob(job);
          setFallbackJobError('');
        } catch (jobError) {
          setFallbackJob(null);
          setFallbackJobError(jobError?.message || 'Fallback job was queued but could not be loaded.');
        }
      } else {
        setFallbackJob(null);
        setFallbackJobError('');
      }
    } catch (err) {
      setAdvisoryStatus(err?.mapping?.status || 'advisory_error');
      setAdvisoryError(err?.message || 'Selected station advisory proposal could not be evaluated.');
      const failedMapping = err?.mapping || mapping || null;
      setAdvisoryResult((current) => ({
        ...(current || {}),
        source_status: 'live advisory',
        api_evaluation_status: 'live_selected_station_error',
        raw_request_body: err?.requestBody || failedMapping?.proposal || null,
        raw_response_body: err?.payload || null,
        error_message: err?.message || 'Selected station advisory proposal could not be evaluated.',
        proposal_mapping: failedMapping ? {
          status: failedMapping.status,
          source_mode: failedMapping.source_mode,
          scenario_id: failedMapping.scenario_id,
          station_id: failedMapping.station_id,
          snapshot_id: failedMapping.snapshot_id,
          sequence_id: failedMapping.sequence_id,
          area_id: failedMapping.area_id,
          snapshot_source_kind: failedMapping.snapshot_source_kind,
        } : current?.proposal_mapping,
      }));
    }
  }, []);

  const runEvCompanySchedule = useCallback(async (requestBody) => {
    setAdvisoryStatus('loading');
    setAdvisoryError('');
    setAdvisoryLastKind('live_ev_company_schedule');
    setFallbackJob(null);
    setFallbackJobError('');
    try {
      const advisory = await evaluateEvCompanySchedule(requestBody);
      setAdvisoryResult(advisory);
      setAdvisoryStatus('loaded');
      const fallbackJobId = advisory?.fallback?.job_id || null;
      setRequestedFallbackJobId(fallbackJobId || '');
      writeFinalTwinUrlState({
        audit_id: advisory.audit_id || null,
        fallback_job_id: fallbackJobId,
      });
      if (fallbackJobId) {
        const job = await loadFallbackJob(fallbackJobId);
        setFallbackJob(job);
      }
      return advisory;
    } catch (error) {
      setAdvisoryStatus('external_schedule_error');
      setAdvisoryError(error?.message || 'EV-company schedule evaluation failed.');
      throw error;
    }
  }, []);

  const cancelSelectedFallback = useCallback(async () => {
    const jobId = fallbackJob?.job_id || requestedFallbackJobId;
    if (!jobId) return;
    try {
      const cancelled = await cancelFallbackJob(jobId);
      setFallbackJob(cancelled);
      setFallbackJobError('');
    } catch (err) {
      setFallbackJobError(err?.message || 'Fallback job cancellation failed.');
    }
  }, [fallbackJob?.job_id, requestedFallbackJobId]);

  useEffect(() => {
    if (!selectedStationAsset) return;
    const presetKind = advisoryKindForDemoPreset(demoPreset);
    const shouldAutoRun = demoPreset === 'advisory_fixture'
      || demoPreset === 'advisory'
      || demoPreset === 'ev_station_advisory'
      || Boolean(presetKind);
    if (!shouldAutoRun || advisoryLastKind) return;
    runStationAdvisoryFixture(finalTwinUrlParam('advisory_kind') || presetKind || 'OK');
  }, [advisoryLastKind, demoPreset, runStationAdvisoryFixture, selectedStationAsset]);

  const selectedRegion = useMemo(
    () => startup?.regionIndex?.find((region) => region.region_key === selectedRegionKey),
    [startup, selectedRegionKey],
  );
  const selectedRegionPayload = loadedRegions[selectedRegionKey] || null;
  useEffect(() => {
    const localScenarios = selectedRegionPayload?.scenarios || [];
    if (!selectedRegionKey || !localScenarios.length) return;
    if (scenarioResolutionNotice?.ambiguity || ['ambiguous', 'unresolved', 'index_missing'].includes(scenarioResolutionNotice?.status)) return;
    const selectedIsLocal = localScenarios.some((scenario) => scenario.scenario_id === selectedScenarioId);
    if (selectedIsLocal) return;
    const coverageMap = new Map();
    (regionScenarioCoverage?.records || []).forEach((record) => {
      const scenarioId = record?.resolved_scenario_id || record?.requested_scenario_id;
      if (scenarioId) coverageMap.set(scenarioId, record);
      if (record?.safe_scenario_id) coverageMap.set(record.safe_scenario_id, record);
    });
    const firstLocalScenario = [...localScenarios]
      .sort((a, b) => compareScenariosByCoverage(a, b, coverageMap, { trainingBundle: bundleKey === 'empirical-balanced' }))[0];
    if (firstLocalScenario) {
      setSelectedScenarioId(firstLocalScenario.scenario_id);
      setScenarioLoadStatus('loading');
    }
  }, [bundleKey, regionScenarioCoverage, scenarioResolutionNotice, selectedRegionKey, selectedRegionPayload, selectedScenarioId]);
  const selectedScenario = useMemo(
    () => (
      selectedRegionPayload?.scenarios?.find((scenario) => scenario.scenario_id === selectedScenarioId)
      || startup?.scenarioIndex?.find((scenario) => scenario.scenario_id === selectedScenarioId)
      || null
    ),
    [selectedRegionPayload, startup, selectedScenarioId],
  );
  const refreshEvsideRecommendation = useCallback(async () => {
    const stations = (selectedRegionPayload?.assets || []).filter((asset) => isPublicEvStation(asset));
    if (!stations.length || !selectedScenarioId) {
      const fallback = portableEvsideFallback('No candidate station/scenario context is loaded.');
      setEvsideRecommendation(fallback);
      setEvsideRecommendationRequest(null);
      setEvsideRecommendationStatus('portable');
      setEvsideRecommendationError('');
      return fallback;
    }
    const request = buildEvsideRecommendationRequest({
      selectedStation: selectedStationAsset,
      stations,
      scenarioId: selectedScenarioId,
      timeIndex: currentStep,
      advisoryResult,
      sessionContext: stationTrace?.ledger_available
        ? { mode: 'full_session_ledger', station_id: selectedStationAsset?.station_id || selectedStationAsset?.asset_id }
        : { mode: stationTrace?.mode || 'trace_only' },
    });
    setEvsideRecommendationRequest(request);
    setEvsideRecommendationStatus('loading');
    setEvsideRecommendationError('');
    try {
      const response = await loadEvsideRecommendation(request);
      setEvsideRecommendation(response);
      setEvsideRecommendationStatus(response?.mode || 'loaded');
      return response;
    } catch (err) {
      const fallback = portableEvsideFallback(err);
      setEvsideRecommendation(fallback);
      setEvsideRecommendationStatus('portable');
      setEvsideRecommendationError(err?.message || 'EV-side recommendation API unavailable.');
      return fallback;
    }
  }, [
    advisoryResult,
    currentStep,
    selectedRegionPayload,
    selectedScenarioId,
    selectedStationAsset,
    stationTrace,
  ]);
  useEffect(() => {
    refreshEvsideRecommendation();
  }, [refreshEvsideRecommendation]);
  const selectEvsideRecommendedStation = useCallback((stationId) => {
    const station = (selectedRegionPayload?.assets || []).find((asset) => (
      String(asset.station_id || asset.asset_id || '') === String(stationId)
    ));
    if (!station) return;
    setSelectedAsset({ asset: station });
    writeFinalTwinUrlState({
      object_type: 'ev_station',
      object_id: station.station_id || station.asset_id,
      station_id: station.station_id || station.asset_id,
      station_tab: 'advisory',
      tab: 'advisory',
    });
  }, [selectedRegionPayload]);
  const selectedScenarioQa = useMemo(() => scenarioQaFlags(selectedScenario), [selectedScenario]);
  const scenarioCoverageById = useMemo(() => {
    const map = new Map();
    (regionScenarioCoverage?.records || []).forEach((record) => {
      const scenarioId = record?.resolved_scenario_id || record?.requested_scenario_id;
      if (scenarioId) map.set(scenarioId, record);
      if (record?.safe_scenario_id) map.set(record.safe_scenario_id, record);
    });
    return map;
  }, [regionScenarioCoverage]);
  const scenarioCandidateOptions = useMemo(() => {
    const scenarios = startup?.scenarioIndex || [];
    const localScenarios = selectedRegionPayload?.scenarios || [];
    return [...(localScenarios.length ? localScenarios : scenarios.slice(0, 50))]
      .sort((a, b) => compareScenariosByCoverage(a, b, scenarioCoverageById, { trainingBundle: bundleKey === 'empirical-balanced' }));
  }, [bundleKey, startup, selectedRegionPayload, scenarioCoverageById]);
  const scenarioOptions = useMemo(() => {
    return scenarioCandidateOptions.filter((scenario) => scenarioMatchesCleanFilters(
      scenario,
      coverageForScenario(scenarioCoverageById, scenario),
      scenarioFilters,
      { trainingBundle: bundleKey === 'empirical-balanced' },
    ));
  }, [bundleKey, scenarioCandidateOptions, scenarioCoverageById, scenarioFilters]);
  useEffect(() => {
    if (!scenarioOptions.length) return;
    if (scenarioResolutionNotice?.ambiguity || ['ambiguous', 'unresolved', 'index_missing'].includes(scenarioResolutionNotice?.status)) return;
    if (scenarioOptions.some((scenario) => scenario.scenario_id === selectedScenarioId)) return;
    setSelectedScenarioId(scenarioOptions[0].scenario_id);
    setScenarioLoadStatus('loading');
  }, [scenarioOptions, scenarioResolutionNotice, selectedScenarioId]);
  useEffect(() => {
    const objectType = String(finalTwinUrlParam('object_type') || '').toLowerCase();
    const wantsStation = objectType === 'ev_station'
      || ['ev_station', 'ev_station_advisory', 'raw', 'timeline'].includes(String(demoPreset || '').toLowerCase())
      || Boolean(finalTwinUrlParam('station_id'));
    if (!wantsStation || !selectedRegionPayload?.assets?.length) return;
    const requestedId = finalTwinUrlParam('object_id') || finalTwinUrlParam('station_id') || finalTwinUrlParam('asset_id');
    const stationMatches = (station) => {
      if (!requestedId) return false;
      const id = String(requestedId);
      return [
        station.station_id,
        station.asset_id,
        station.synthetic_asset_placement_id,
        station.synthetic_bus_id,
        station.asset_pcc_synthetic_bus_id,
      ].some((value) => String(value || '') === id);
    };
    const currentStation = selectedAsset?.asset && isPublicEvStation(selectedAsset.asset) ? selectedAsset.asset : null;
    if (currentStation && (!requestedId || stationMatches(currentStation))) return;
    const station = selectedRegionPayload.assets.find((asset) => isPublicEvStation(asset) && stationMatches(asset))
      || selectedRegionPayload.assets.find((asset) => isPublicEvStation(asset));
    if (!station) return;
    const loadMaps = assetLoadMaps(selectedRegionPayload.loads);
    const assetKeys = [station.asset_id, station.synthetic_bus_id, station.simbench_node_id, station.asset_pcc_synthetic_bus_id];
    const load = firstById(loadMaps.totals, assetKeys);
    const componentKey = assetKeys.map((key) => String(key || '')).find((key) => loadMaps.components.has(key));
    const components = componentKey ? loadMaps.components.get(componentKey) || [] : [];
    setSelectedAsset({ asset: station, load, components });
    if (roleMode === 'ev_operator' && workspaceView !== 'ev') {
      setWorkspaceView('ev');
    }
  }, [demoPreset, roleMode, selectedAsset, selectedRegionPayload, workspaceView]);
  const scenarioLoadMatches = scenarioLoad
    && scenarioLoad.scenario_id === selectedScenarioId
    && scenarioLoad.ukpn_region_id === selectedRegion?.ukpn_region_id;
  const selectedScenarioTruth = useMemo(() => scenarioTruthFor(selectedScenario, {
    trainingBundle: bundleKey === 'empirical-balanced',
    supportLoaded: scenarioLoadStatus === 'loaded' && scenarioLoadMatches,
    supportReplayLoaded: scenarioLoadStatus === 'loaded' && scenarioLoadMatches && scenarioHasSolvedPfReplay(scenarioLoad),
  }), [bundleKey, scenarioLoad, scenarioLoadMatches, scenarioLoadStatus, selectedScenario]);
  const regionOptions = useMemo(() => {
    const globalScenarios = startup?.scenarioIndex || [];
    const hasGlobalPolicy = globalScenarios.some((scenario) => Object.prototype.hasOwnProperty.call(scenario, 'dashboard_primary'));
    const globalMatches = new Set(
      globalScenarios
        .filter((scenario) => scenarioMatchesCleanFilters(
          scenario,
          Object.prototype.hasOwnProperty.call(scenario, 'dashboard_primary') ? scenario : null,
          scenarioFilters,
          { trainingBundle: bundleKey === 'empirical-balanced' },
        ))
      .map((scenario) => scenario.region_key),
    );
    const query = regionSearch.trim().toLowerCase();
    return [...(startup?.regionIndex || [])]
      .filter((region) => Number(region.public_station_count || 0) > 0)
      .filter((region) => !hasGlobalPolicy || globalMatches.has(region.region_key))
      .filter((region) => !query || [
        region.region_key,
        region.ukpn_region_id,
        region.secondary_area_id,
        regionDisplayCode(region),
      ].some((value) => String(value || '').toLowerCase().includes(query)))
      .sort((a, b) => (
        compareRegionsByDisplayCode(a, b)
        || Number(b.scenario_count || 0) - Number(a.scenario_count || 0)
        || Number(b.public_station_count || 0) - Number(a.public_station_count || 0)
        || Number(b.depot_count || 0) - Number(a.depot_count || 0)
      ));
  }, [bundleKey, regionSearch, scenarioFilters, startup]);
  const selectedScenarioSeries = useMemo(
    () => (scenarioLoadMatches ? scenarioTimeSeries(scenarioLoad) : []),
    [scenarioLoad, scenarioLoadMatches],
  );
  const selectedScenarioMetrics = useMemo(
    () => (scenarioLoadMatches ? scenarioMetricSeries(scenarioLoad) : []),
    [scenarioLoad, scenarioLoadMatches],
  );
  const selectedTopologyMetadata = useMemo(
    () => topologyMetadataFor(scenarioLoad, selectedScenario, startup?.summary || {}),
    [scenarioLoad, selectedScenario, startup],
  );
  const selectedScenarioGlobal = useMemo(
    () => scenarioGlobalScopeFor(scenarioLoad, selectedScenario, selectedScenarioMetrics),
    [scenarioLoad, selectedScenario, selectedScenarioMetrics],
  );
  const selectedScenarioStep = selectedScenarioSeries.find((row) => Number(row.step) === Number(currentStep));
  const selectedMetricStep = selectedScenarioMetrics.find((row) => Number(row.step) === Number(currentStep));
  const selectedStepMaps = useMemo(
    () => (scenarioLoadMatches ? scenarioStepMaps(scenarioLoad, currentStep) : emptyStepMaps()),
    [scenarioLoad, scenarioLoadMatches, currentStep],
  );
  const scenarioChartSourceKind = scenarioChartSourceKindFor({
    bundleKey,
    scenarioLoadStatus,
    scenarioLoadMatches,
    scenarioLoad,
    scenarioCoverage,
  });
  const scenarioChartEmptyReason = scenarioChartEmptyReasonFor({
    bundleKey,
    scenarioLoadStatus,
    scenarioLoadError,
    scenarioResolutionNotice,
    scenarioCoverage,
    scenarioCoverageError,
  });
  const selectedDetail = useMemo(() => {
    if (!selectedAsset) return null;
    if (selectedAsset.area) {
      return {
        area: selectedAsset.area,
        serverObjectDetail: objectDetail,
        objectDetailStatus,
        metricSeries: selectedScenarioMetrics,
        scenarioGlobal: selectedScenarioGlobal,
        topologyMetadata: selectedTopologyMetadata,
        areaDetail,
        scenarioLoadStatus,
        scenarioLoadError,
        scenarioChartSourceKind,
        scenarioChartEmptyReason,
        currentStep,
      };
    }
    if (selectedAsset.bus) {
      const bus = selectedAsset.bus;
      const timeSeries = busScenarioSeries(scenarioLoad, bus.synthetic_bus_id);
      const rawNodeRows = (scenarioLoad?.raw_tables?.pf_node_labels || []).filter((row) => String(row.node_id || row.synthetic_bus_id || '') === String(bus.synthetic_bus_id));
      const compactNodeRows = (scenarioLoad?.bus_step_results || []).filter((row) => String(row.node_id || row.synthetic_bus_id || '') === String(bus.synthetic_bus_id));
      const rawInjectionRows = scenarioInjectionRows(scenarioLoad)
        .map(normalizeInjectionRow)
        .filter((row) => rowNodeId(row) === String(bus.synthetic_bus_id));
      return {
        bus,
        serverObjectDetail: objectDetail,
        objectDetailStatus,
        busStepLoad: selectedStepMaps.busTotals.get(String(bus.synthetic_bus_id)),
        busResult: selectedStepMaps.busResults.get(String(bus.synthetic_bus_id)),
        timeSeries,
        metricSeries: selectedScenarioMetrics,
        selectedBusScope: selectedBusScopeFor(bus, timeSeries, currentStep),
        localNetwork: localNetworkScopeFor(scenarioLoad, { bus }),
        scenarioGlobal: selectedScenarioGlobal,
        topologyMetadata: selectedTopologyMetadata,
        areaDetail,
        rawTopologyRecord: findAreaTableRow(areaDetail, 'electrical_nodes', (row) => String(row.electrical_node_id || '') === String(bus.synthetic_bus_id)),
        rawScenarioRecords: { pf_node_labels: rawNodeRows.length ? rawNodeRows : compactNodeRows, injections: rawInjectionRows },
        scenarioLoadStatus,
        scenarioLoadError,
        scenarioChartSourceKind,
        scenarioChartEmptyReason,
        currentStep,
      };
    }
    if (selectedAsset.edge) {
      const edge = selectedAsset.edge;
      const edgeId = String(edge.synthetic_cable_id || edge.electrical_edge_id || '');
      const rawEdgeRows = (scenarioLoad?.raw_tables?.pf_edge_labels || []).filter((row) => String(row.edge_id || row.synthetic_cable_id || '') === edgeId);
      const compactEdgeRows = (scenarioLoad?.line_step_results || []).filter((row) => String(row.edge_id || row.synthetic_cable_id || '') === edgeId);
      return {
        edge,
        serverObjectDetail: objectDetail,
        objectDetailStatus,
        metricSeries: selectedScenarioMetrics,
        scenarioGlobal: selectedScenarioGlobal,
        topologyMetadata: selectedTopologyMetadata,
        areaDetail,
        rawTopologyRecord: findAreaTableRow(areaDetail, 'electrical_edges', (row) => String(row.electrical_edge_id || '') === edgeId),
        rawScenarioRecords: { line_step_results: rawEdgeRows.length ? rawEdgeRows : compactEdgeRows },
        scenarioLoadStatus,
        scenarioLoadError,
        scenarioChartSourceKind,
        scenarioChartEmptyReason,
        currentStep,
      };
    }
    if (selectedAsset.transformer) {
      const transformer = selectedAsset.transformer;
      const transformerId = String(transformer.synthetic_transformer_link_id || transformer.transformer_id || transformer.trafo_ref || '');
      const rawTrafoRows = (scenarioLoad?.trafo_step_results || []).filter((row) => (
        String(row.synthetic_transformer_link_id || row.transformer_id || row.trafo_ref || row.line_ref || '') === transformerId
      ));
      return {
        edge: {
          ...transformer,
          synthetic_cable_id: transformer.synthetic_transformer_link_id || transformerId,
          edge_type: 'transformer_link',
          route_length_km: 0,
          max_i_ka: transformer.rated_power_mva,
        },
        serverObjectDetail: objectDetail,
        objectDetailStatus,
        metricSeries: selectedScenarioMetrics,
        scenarioGlobal: selectedScenarioGlobal,
        topologyMetadata: selectedTopologyMetadata,
        areaDetail,
        rawTopologyRecord: findAreaTableRow(areaDetail, 'transformer_links', (row) => String(row.synthetic_transformer_link_id || '') === transformerId),
        rawScenarioRecords: { line_step_results: rawTrafoRows },
        scenarioLoadStatus,
        scenarioLoadError,
        scenarioChartSourceKind,
        scenarioChartEmptyReason,
        currentStep,
      };
    }
    if (selectedAsset.asset) {
      const asset = selectedAsset.asset;
      const assetKeys = uniqueNonEmpty([asset.asset_id, asset.synthetic_bus_id, asset.simbench_node_id, asset.asset_pcc_synthetic_bus_id]);
      const exactTimeSeries = assetScenarioSeries(scenarioLoad, assetKeys);
      const frontendAssetTrace = selectedAssetTraceFor(asset, scenarioLoad, exactTimeSeries);
      const fallbackSessionSummary = sessionTraceSummary(frontendAssetTrace, scenarioLoad);
      const fallbackStationTrace = isPublicEvStation(asset)
        ? stationTraceResponseFromFallback(asset, frontendAssetTrace, fallbackSessionSummary, scenarioLoadStatus, scenarioLoadError)
        : null;
      const resolvedStationTraceResponse = isPublicEvStation(asset) ? (stationTrace || fallbackStationTrace) : null;
      const selectedAssetTrace = isPublicEvStation(asset)
        ? traceFromStationTraceResponse(resolvedStationTraceResponse, frontendAssetTrace)
        : frontendAssetTrace;
      const resolvedSessionSummary = isPublicEvStation(asset)
        ? sessionSummaryFromStationTraceResponse(resolvedStationTraceResponse, fallbackSessionSummary)
        : fallbackSessionSummary;
      const timeSeries = selectedAssetTrace.timeSeries;
      const resolvedBusIds = assetBusIds(asset, selectedAssetTrace);
      const assetIds = new Set(uniqueNonEmpty([asset.asset_id, asset.synthetic_bus_id, asset.simbench_node_id, asset.asset_pcc_synthetic_bus_id, ...traceBusIds(selectedAssetTrace)]));
      const rawInjections = selectedAssetTrace.rows.length
        ? selectedAssetTrace.rows
        : (scenarioLoad?.node_step_loads || []).filter((row) => assetIds.has(String(row.simbench_node_id || row.asset_id || '')));
      const traceCurrentRow = timeSeries.find((row) => Number(row.step) === Number(currentStep));
      const traceStepRows = selectedAssetTrace.rows.filter((row) => Number(row.step ?? row.time_index) === Number(currentStep));
      const exactStepComponents = selectedStepMaps.assetComponents.get(String(asset.asset_id)) || [];
      const assetScope = selectedAssetScopeFor(asset, timeSeries, currentStep, {
        status: scenarioLoadStatus,
        error: scenarioLoadError,
        matches: scenarioLoadMatches,
        trace: selectedAssetTrace,
      });
      const advisoryProposalMapping = isPublicEvStation(asset)
        ? buildSelectedStationAdvisoryProposal({
            asset,
            regionKey: selectedRegionKey,
            scenarioId: selectedScenarioId,
            timeIndex: currentStep,
            stationTraceResponse: resolvedStationTraceResponse,
            selectedAssetScope: assetScope,
            scenarioLoad,
            advisoryContext,
          })
        : null;
      return {
        asset,
        serverObjectDetail: objectDetail,
        objectDetailStatus,
        load: selectedAsset.load,
        components: selectedAsset.components || [],
        stepLoad: firstById(selectedStepMaps.assetTotals, assetKeys) || firstById(selectedStepMaps.nodeTotals, assetKeys) || traceCurrentRow,
        stepComponents: exactStepComponents.length ? exactStepComponents : traceStepRows,
        nodeStepLoad: firstById(selectedStepMaps.nodeTotals, assetKeys) || firstById(selectedStepMaps.busTotals, resolvedBusIds) || traceCurrentRow,
        busResult: firstById(selectedStepMaps.busResults, resolvedBusIds),
        timeSeries,
        metricSeries: selectedScenarioMetrics,
        selectedAssetScope: assetScope,
        selectedAssetTrace,
        sessionTraceSummary: resolvedSessionSummary,
        stationTraceResponse: resolvedStationTraceResponse,
        stationTraceStatus,
        stationTraceError,
        advisoryResult,
        advisoryStatus,
        advisoryError,
        advisoryProposalMapping,
        advisoryContext,
        advisoryContextStatus,
        advisoryContextError,
        localNetwork: localNetworkScopeFor(scenarioLoad, { asset, trace: selectedAssetTrace }),
        scenarioGlobal: selectedScenarioGlobal,
        topologyMetadata: selectedTopologyMetadata,
        areaDetail,
        rawTopologyRecord: findAreaTableRow(areaDetail, 'service_terminals', (row) => String(row.service_terminal_id || '') === String(asset.asset_id || asset.synthetic_bus_id)),
        rawScenarioRecords: { injections: rawInjections },
        scenarioLoadStatus,
        scenarioLoadError,
        scenarioChartSourceKind,
        scenarioChartEmptyReason,
        currentStep,
      };
    }
    return null;
  }, [advisoryContext, advisoryContextError, advisoryContextStatus, advisoryError, advisoryResult, advisoryStatus, areaDetail, currentStep, objectDetail, objectDetailStatus, scenarioChartEmptyReason, scenarioChartSourceKind, scenarioLoad, scenarioLoadError, scenarioLoadMatches, scenarioLoadStatus, selectedAsset, selectedRegionKey, selectedScenarioGlobal, selectedScenarioId, selectedScenarioMetrics, selectedStepMaps, selectedTopologyMetadata, stationTrace, stationTraceError, stationTraceStatus]);
  const handleBundleChange = useCallback((nextBundleKey) => {
    const resolved = setFinalTwinBundleKey(nextBundleKey);
    setBundleKeyState(resolved);
    const url = new URL(window.location.href);
    url.searchParams.set('twin', resolved);
    window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
  }, []);
  const handleScenarioChange = useCallback((scenarioId) => {
    setSelectedScenarioId(scenarioId);
    setScenarioResolutionNotice(null);
    setCurrentStep(0);
    setSelectedAsset(null);
    setScenarioLoad(null);
    setScenarioLoadStatus('loading');
    const scenario = startup?.scenarioIndex?.find((item) => item.scenario_id === scenarioId);
    if (scenario?.region_key) setSelectedRegionKey(scenario.region_key);
    writeFinalTwinUrlState({ scenario: scenarioId, region: scenario?.region_key || selectedRegionKey, step: 0 });
  }, [selectedRegionKey, startup]);
  const handleScenarioFilterChange = useCallback((key, value) => {
    setScenarioFilterDraft((current) => ({
      ...current,
      [key]: key === 'search' ? String(value || '') : (value || 'all'),
    }));
  }, []);
  const applyScenarioFilters = useCallback(() => {
    const next = { ...scenarioFilterDraft };
    setScenarioFilters(next);
    writeFinalTwinUrlState({
      scenario_search: next.search || null,
      scenario_filter: next.readiness === SCENARIO_FILTER_DEFAULTS.readiness ? null : next.readiness,
      ev_bucket: next.evBucket === 'all' ? null : next.evBucket,
      area_stress: next.areaStress === 'all' ? null : next.areaStress,
      scenario_stress: next.scenarioStress === 'all' ? null : next.scenarioStress,
      scenario_class: next.scenarioClass === 'all' ? null : next.scenarioClass,
      family_type: next.familyType === 'all' ? null : next.familyType,
    });
  }, [scenarioFilterDraft]);
  const resetScenarioFilters = useCallback(() => {
    const next = { ...SCENARIO_FILTER_DEFAULTS };
    setScenarioFilterDraft(next);
    setScenarioFilters(next);
    setRegionSearch('');
    writeFinalTwinUrlState({
      scenario_search: null,
      scenario_filter: null,
      ev_bucket: null,
      area_stress: null,
      scenario_stress: null,
      scenario_class: null,
      family_type: null,
    });
  }, []);
  const handleRegionChange = useCallback((regionKey) => {
    setSelectedRegionKey(regionKey);
    setSelectedAsset(null);
    setScenarioLoad(null);
    setScenarioLoadStatus('loading');
    const localScenarios = loadedRegions[regionKey]?.scenarios || [];
    const scenario = [...(localScenarios.length ? localScenarios : startup?.scenarioIndex || [])]
      .filter((item) => item.region_key === regionKey)
      .filter((item) => scenarioMatchesCleanFilters(
        item,
        Object.prototype.hasOwnProperty.call(item, 'dashboard_primary') ? item : null,
        scenarioFilters,
        { trainingBundle: bundleKey === 'empirical-balanced' },
      ))
      .sort((a, b) => compareScenariosByTruth(a, b, { trainingBundle: bundleKey === 'empirical-balanced' }))[0];
    if (scenario) {
      setSelectedScenarioId(scenario.scenario_id);
    } else {
      setSelectedScenarioId('');
      setScenarioLoadStatus('unavailable');
    }
    setCurrentStep(0);
    writeFinalTwinUrlState({ region: regionKey, scenario: scenario?.scenario_id || null, step: 0 });
  }, [bundleKey, loadedRegions, scenarioFilters, startup]);
  useEffect(() => {
    if (!regionOptions.length || regionOptions.some((region) => region.region_key === selectedRegionKey)) return;
    handleRegionChange(regionOptions[0].region_key);
  }, [handleRegionChange, regionOptions, selectedRegionKey]);
  const handleWorkspaceViewChange = useCallback((workspaceKey) => {
    setWorkspaceView(workspaceKey);
    writeFinalTwinUrlState({ workspace: workspaceKey });
  }, []);
  const handleStepChange = useCallback((step) => {
    setCurrentStep(step);
    writeFinalTwinUrlState({ step });
  }, []);
  const handleRoleModeChange = useCallback((nextRoleMode) => {
    const nextConfig = ROLE_MODES[nextRoleMode];
    if (!nextConfig || nextConfig.disabled) return;
    if (!canUseRoleMode(nextRoleMode, hasPermission)) return;
    const nextOptions = workspaceOptionsForRole(nextRoleMode, hasPermission);
    const preferredWorkspace = nextOptions.find((item) => item.key === nextConfig.defaultWorkspace) || nextOptions[0];
    setRoleMode(nextRoleMode);
    writeRoleModeToUrl(nextRoleMode);
    if (preferredWorkspace) {
      setWorkspaceView(preferredWorkspace.key);
      writeFinalTwinUrlState({ role: nextRoleMode, workspace: preferredWorkspace.key, demo: null });
    }
    applyViewScope(nextConfig.defaultViewScope || 'scenario');
    if (nextRoleMode === 'ev_operator') setTheme((current) => (current === 'dark' ? 'ev-provider-light' : current));
    if (nextRoleMode === 'admin') setTheme((current) => (current === 'ev-provider-light' ? 'dark' : current));
  }, [applyViewScope, hasPermission]);

  const activeChunks = useMemo(
    () => Object.entries(loadedRegions)
      .filter(([key]) => key === selectedRegionKey || (viewScope !== 'scenario' && visibleRegionKeys.includes(key)))
      .slice(0, viewScope === 'engineering' ? 16 : viewScope === 'evArea' ? 8 : 1)
      .map(([key, payload]) => ({ key, payload })),
    [loadedRegions, selectedRegionKey, visibleRegionKeys, viewScope],
  );

  const center = useMemo(() => {
    if (selectedRegion?.latitude && selectedRegion?.longitude) {
      return [Number(selectedRegion.latitude), Number(selectedRegion.longitude)];
    }
    const region = startup?.regionIndex?.find((item) => Number.isFinite(Number(item.latitude)) && Number.isFinite(Number(item.longitude)));
    return region ? [Number(region.latitude), Number(region.longitude)] : [51.5074, -0.1278];
  }, [startup, selectedRegion]);

  if (error) {
    return (
      <Layout healthState={{ label: 'Final Twin Error', accent: '#ef4444' }}>
        <div className="error-container">
          <h2>Final Twin payload failed to load</h2>
          <p>{error}</p>
          <p>Run <code>python scripts/build_latest_dashboard_payloads.py</code> from the project root, then reload.</p>
        </div>
      </Layout>
    );
  }

  if (!startup) {
    return (
      <Layout healthState={{ label: 'Loading Final Twin', accent: '#bdf4ff' }}>
        <div className="loading-container">
          <div className="loading-spinner"></div>
          <p>Loading final twin manifest and region index...</p>
        </div>
      </Layout>
    );
  }

  const { manifest, summary, regionIndex } = startup;
  const healthState = {
    label: selectedScenario?.overall_tier ? tierLabel(selectedScenario.overall_tier) : summary.readiness_tier || 'Final Twin',
    accent: selectedScenario?.overall_tier ? tierAccent(selectedScenario.overall_tier) : summary.readiness_tier === 'research_ready' ? '#22c55e' : '#f59e0b',
    bundleLabel: `${bundleInfo.label} | ${manifest.payload_version}`,
    networkId: selectedRegion ? regionDisplayCode(selectedRegion) : summary.topology_source,
    scenarioId: selectedScenario?.scenario_family
      ? `${selectedScenario.scenario_family} / ${regionDisplayCode(selectedRegion)}`
      : (selectedScenarioId ? formatDisplayId(selectedScenarioId, 'scenario') : (summary.scenario_count ? `${summary.scenario_count} scenarios` : '')),
  };
  const currentBusRows = (scenarioLoadMatches ? scenarioLoad?.bus_step_results || [] : [])
    .filter((row) => Number(row.step) === Number(currentStep));
  const currentLineRows = (scenarioLoadMatches ? scenarioLoad?.line_step_results || [] : [])
    .filter((row) => Number(row.step) === Number(currentStep));
  const currentTrafoRows = (scenarioLoadMatches ? scenarioLoad?.trafo_step_results || [] : [])
    .filter((row) => Number(row.step) === Number(currentStep));
  const currentMinVoltage = currentBusRows.reduce((minValue, row) => {
    const value = Number(row.vm_pu);
    return Number.isFinite(value) ? Math.min(minValue, value) : minValue;
  }, Number.POSITIVE_INFINITY);
  const currentMaxLineLoading = currentLineRows.reduce((maxValue, row) => {
    const value = Number(row.loading_percent);
    return Number.isFinite(value) ? Math.max(maxValue, value) : maxValue;
  }, 0);
  const currentMaxTrafoLoading = currentTrafoRows.reduce((maxValue, row) => {
    const value = Number(row.loading_percent);
    return Number.isFinite(value) ? Math.max(maxValue, value) : maxValue;
  }, 0);
  const currentActiveMw = coalesceFinite(
    selectedMetricStep?.injected_mw,
    finiteNumber(selectedScenarioStep?.active_power_kw) === null
      ? null
      : finiteNumber(selectedScenarioStep?.active_power_kw) / 1000,
    0,
  );
  const currentReactiveMvar = coalesceFinite(
    selectedMetricStep?.injected_mvar,
    finiteNumber(selectedScenarioStep?.reactive_power_kvar) === null
      ? null
      : finiteNumber(selectedScenarioStep?.reactive_power_kvar) / 1000,
    0,
  );
  const peakActiveMw = Math.max(
    ...selectedScenarioMetrics.map((row) => Number(row.injected_mw || 0)),
    ...selectedScenarioSeries.map((row) => Number(row.active_power_kw || 0) / 1000),
    0,
  );
  const panelIsFullscreen = panelMode === 'map';
  const mapCardClass = panelIsFullscreen
    ? 'fixed inset-4 z-[2400] flex flex-col rounded-3xl border border-[#424655]/40 bg-[#151a22] p-5 shadow-[0_28px_90px_rgba(0,0,0,0.7)]'
    : 'rounded-3xl border border-[#424655]/25 bg-[#151a22] p-5 shadow-[0_20px_60px_rgba(0,0,0,0.3)]';
  const mapCanvasClass = panelIsFullscreen
    ? 'relative mt-4 min-h-0 flex-1 overflow-hidden rounded-2xl border border-[#424655]/25 bg-[#080b10]'
    : 'relative mt-4 h-[620px] overflow-hidden rounded-2xl border border-[#424655]/25 bg-[#080b10]';

  return (
    <Layout healthState={healthState}>
      <div
        className={`final-twin-shell final-twin-theme-${theme}${videoMode ? ' final-twin-video-mode' : ''} flex flex-col gap-6 pb-28 text-[#dfe2eb]`}
        style={finalTwinThemeVars(theme)}
      >
        <section className="rounded-3xl border border-[#424655]/20 bg-gradient-to-br from-[#151a22] via-[#151a22] to-[#10141a] p-6 shadow-[0_20px_60px_rgba(0,0,0,0.28)]">
          <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
            <div className="max-w-5xl">
              <div className="text-[10px] font-black uppercase tracking-[0.24em] text-[#bdf4ff]">{bundleInfo.label}</div>
              <h1 className="mt-2 text-2xl font-black leading-tight">{summary.title || 'UKPN/LPN representative operator grid'}</h1>
              <p className="mt-3 text-sm leading-relaxed text-[#c8d0e6]">
                Pick an EV/depot area, choose a scenario, and the dashboard loads only the visible or selected
                region chunk before fetching area details and scenario load traces on demand.
              </p>
              {!videoMode && (
                <p className="mt-2 text-[11px] leading-relaxed text-[#93a3bd]">
                  {summary.source_truth_caveat || selectedTopologyMetadata.source_truth_caveat}
                </p>
              )}
            </div>
            <div className="grid min-w-[360px] grid-cols-3 gap-2 text-xs xl:grid-cols-4">
              <Stat label="Regions" value={number(summary.region_count)} />
              <Stat label="Scenarios" value={number(summary.scenario_count)} />
              <Stat label="SAFE" value={number(summary.class_distribution?.SAFE)} />
              <Stat label="VIOLATION" value={number(summary.class_distribution?.VIOLATION)} />
              <Stat label="NEAR" value={number(summary.class_distribution?.NEAR)} />
              <Stat label="INFEASIBLE" value={number(summary.class_distribution?.INFEASIBLE)} />
              <Stat label="Cables" value={number(summary.cable_count)} />
              <Stat label="Nodes" value={number(summary.node_count || summary.totals?.topology_nodes)} />
            </div>
          </div>

          <RoleCommandBar
            roleMode={roleMode}
            onRoleModeChange={handleRoleModeChange}
            auth={auth}
          />

          <div className="mt-6 rounded-2xl border border-[#424655]/20 bg-[#111620]/75 p-4">
            <div className="mb-4 flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
              <div className="flex flex-wrap gap-2">
                {getVisibleFinalTwinBundles().map((bundle) => (
                  <SegmentedButton key={bundle.key} active={bundleKey === bundle.key} onClick={() => handleBundleChange(bundle.key)}>
                    {bundle.label}
                  </SegmentedButton>
                ))}
                {workspaceOptions.map(({ key, label }) => (
                  <SegmentedButton key={key} active={workspaceView === key} onClick={() => handleWorkspaceViewChange(key)}>
                    {label}
                  </SegmentedButton>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">
                  {roleConfig.label} view
                </span>
                <select
                  value={theme}
                  onChange={(event) => setTheme(event.target.value)}
                  className="rounded-xl border border-[#424655]/40 bg-[#30343d] px-3 py-2 text-xs font-semibold text-[#eaffff] outline-none"
                >
                  <option value="dark">Dark operator</option>
                  <option value="light">Light operator</option>
                  <option value="high-contrast">High contrast</option>
                  <option value="ev-provider-light">EV provider light</option>
                </select>
              </div>
            </div>
            <div className="grid gap-4 xl:grid-cols-[1.35fr_1.1fr_auto]">
              <div className="grid gap-3 md:grid-cols-2">
                <div className="flex flex-col gap-1">
                  <label className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Jump To EV / Depot Area</label>
                  <label className="flex min-h-9 items-center gap-2 rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 text-[11px] font-semibold text-[#eaffff]">
                    <Search size={14} aria-hidden="true" className="shrink-0 text-[#93a3bd]" />
                    <span className="sr-only">Search EV areas</span>
                    <input
                      value={regionSearch}
                      onChange={(event) => setRegionSearch(event.target.value)}
                      placeholder="Search area code..."
                      className="min-w-0 flex-1 bg-transparent py-1.5 outline-none placeholder:text-[#64748b]"
                    />
                    {regionSearch ? (
                      <button type="button" onClick={() => setRegionSearch('')} className="rounded p-1 text-[#93a3bd] hover:bg-[#424655]/30">
                        <X size={13} aria-hidden="true" />
                      </button>
                    ) : null}
                  </label>
                  <select
                    value={selectedRegionKey}
                    onChange={(event) => handleRegionChange(event.target.value)}
                    className="rounded-xl border border-[#424655]/40 bg-[#30343d] px-3 py-2 text-xs font-semibold text-[#eaffff] outline-none"
                  >
                    {!regionOptions.length ? <option value="">No EV areas match</option> : null}
                    {regionOptions.map((region) => (
                      <option key={region.region_key} value={region.region_key}>
                        {regionDisplayCode(region)} | EV {number(region.public_station_count)} | assets {number(region.asset_count)} | scenarios {number(region.scenario_count)}
                      </option>
                    ))}
                  </select>
                  <span className="text-[10px] font-bold text-[#93a3bd]">
                    {number(regionOptions.length)} EV areas match the applied scenario filters
                  </span>
                </div>
                <div className="flex flex-col gap-1">
                  <div className="flex min-w-0 items-center justify-between gap-2">
                    <label className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Scenario</label>
                    <ScenarioTruthChip truth={selectedScenarioTruth} coverage={scenarioCoverage} compact />
                  </div>
                  <select
                    value={selectedScenarioId}
                    onChange={(event) => handleScenarioChange(event.target.value)}
                    className="rounded-xl border border-[#424655]/40 bg-[#30343d] px-3 py-2 text-xs font-semibold text-[#eaffff] outline-none"
                  >
                    {!scenarioOptions.length ? <option value="">No scenarios match applied filters</option> : null}
                    {scenarioOptions.map((scenario) => (
                      <option key={scenario.scenario_id} value={scenario.scenario_id}>
                        {coverageForScenario(scenarioCoverageById, scenario) ? scenarioCoverageLabel(coverageForScenario(scenarioCoverageById, scenario)?.status) : scenarioTruthOptionLabel(scenario, { trainingBundle: bundleKey === 'empirical-balanced' })} | {scenario.scenario_family} | {scenario.overall_tier} | severity {stressDisplay(scenario)} | {thermalMultiple(scenario)}
                      </option>
                    ))}
                  </select>
                  <div className="flex flex-wrap items-center gap-2 text-[10px] font-bold text-[#a8b3cf]">
                    <span className="rounded-full border border-[#bdf4ff]/20 bg-[#bdf4ff]/8 px-2 py-1 text-[#bdf4ff]">
                      {number(scenarioOptions.length)} shown / {number(scenarioCandidateOptions.length)} local
                    </span>
                    {scenarioFilters.search && scenarioOptions.length === 0 ? (
                      <span className="rounded-full border border-[#64748b]/35 bg-[#64748b]/10 px-2 py-1 text-[#cbd5e1]">
                        No scenarios match “{scenarioFilters.search}”
                      </span>
                    ) : null}
                  </div>
                  <div className="grid gap-2 md:grid-cols-3 xl:grid-cols-6">
                    <label className="flex min-h-9 items-center gap-2 rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 text-[11px] font-semibold text-[#eaffff] md:col-span-3 xl:col-span-2">
                      <Search size={14} aria-hidden="true" className="shrink-0 text-[#93a3bd]" />
                      <span className="sr-only">Search scenarios</span>
                      <input
                        value={scenarioFilterDraft.search}
                        onChange={(event) => handleScenarioFilterChange('search', event.target.value)}
                        placeholder="Search ID, family, class..."
                        className="min-w-0 flex-1 bg-transparent py-1.5 outline-none placeholder:text-[#64748b]"
                      />
                      {scenarioFilterDraft.search ? (
                        <button
                          type="button"
                          onClick={() => handleScenarioFilterChange('search', '')}
                          className="rounded p-1 text-[#93a3bd] hover:bg-[#424655]/30 hover:text-[#eaffff]"
                          title="Clear scenario search"
                        >
                          <X size={13} aria-hidden="true" />
                        </button>
                      ) : null}
                    </label>
                    <select
                      aria-label="Scenario readiness filter"
                      value={scenarioFilterDraft.readiness}
                      onChange={(event) => handleScenarioFilterChange('readiness', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="dashboard_primary">PF chart-ready</option>
                      <option value="live_advisory_ready">Live advisory-ready</option>
                      <option value="opf_bridge_candidate">OPF bridge candidate</option>
                      {roleMode === 'admin' ? <option value="summary_research_only">Summary/research</option> : null}
                      {roleMode === 'admin' ? <option value="all_admin">All Admin</option> : null}
                    </select>
                    <select
                      aria-label="EV count filter"
                      value={scenarioFilterDraft.evBucket}
                      onChange={(event) => handleScenarioFilterChange('evBucket', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="all">EV count</option>
                      {EV_COUNT_BUCKETS.map((item) => <option key={item} value={item}>EV {item}</option>)}
                    </select>
                    <select
                      aria-label="Area average stress filter"
                      value={scenarioFilterDraft.areaStress}
                      onChange={(event) => handleScenarioFilterChange('areaStress', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="all">Area stress</option>
                      {SCENARIO_STRESS_BUCKETS.map((item) => <option key={item} value={item}>Area {item}</option>)}
                    </select>
                    <select
                      aria-label="Scenario stress filter"
                      value={scenarioFilterDraft.scenarioStress}
                      onChange={(event) => handleScenarioFilterChange('scenarioStress', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="all">Scenario stress</option>
                      {SCENARIO_STRESS_BUCKETS.map((item) => <option key={item} value={item}>Scenario {item}</option>)}
                    </select>
                    <select
                      aria-label="Scenario class filter"
                      value={scenarioFilterDraft.scenarioClass}
                      onChange={(event) => handleScenarioFilterChange('scenarioClass', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="all">Class</option>
                      <option value="SAFE">SAFE</option>
                      <option value="NEAR">NEAR</option>
                      <option value="VIOLATION">VIOLATION</option>
                    </select>
                    <select
                      aria-label="Scenario family filter"
                      value={scenarioFilterDraft.familyType}
                      onChange={(event) => handleScenarioFilterChange('familyType', event.target.value)}
                      className="rounded-lg border border-[#424655]/40 bg-[#20242d] px-2 py-1.5 text-[11px] font-semibold text-[#eaffff] outline-none"
                    >
                      <option value="all">Family</option>
                      <option value="production">Production</option>
                      <option value="boundary">Boundary</option>
                      <option value="rare_infeasible">Rare/infeasible</option>
                      <option value="active_learning">Active learning</option>
                      <option value="opf_control">OPF/control</option>
                      <option value="other">Other</option>
                    </select>
                    <button
                      type="button"
                      onClick={applyScenarioFilters}
                      className="min-h-9 rounded-lg border border-[#22c55e]/40 bg-[#22c55e]/10 px-3 text-[10px] font-black uppercase tracking-[0.12em] text-[#bbf7d0] hover:border-[#22c55e]/70"
                    >
                      Apply filters
                    </button>
                    <button
                      type="button"
                      onClick={resetScenarioFilters}
                      className="min-h-9 rounded-lg border border-[#64748b]/35 bg-[#64748b]/10 px-3 text-[10px] font-black uppercase tracking-[0.12em] text-[#cbd5e1] hover:border-[#94a3b8]/60"
                    >
                      Reset
                    </button>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-end gap-3">
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">View</span>
                  <div className="flex gap-2">
                    <SegmentedButton active={viewScope === 'scenario'} onClick={() => applyViewScope('scenario')}>Selected</SegmentedButton>
                    <SegmentedButton active={viewScope === 'evArea'} onClick={() => applyViewScope('evArea')}>EV Area</SegmentedButton>
                    <SegmentedButton active={viewScope === 'engineering'} onClick={() => applyViewScope('engineering')}>Engineering</SegmentedButton>
                  </div>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Basemap</span>
                  <div className="flex gap-2">
                    <SegmentedButton active={baseMap === 'roads'} onClick={() => setBaseMap('roads')}>Roads</SegmentedButton>
                    <SegmentedButton active={baseMap === 'dark'} onClick={() => setBaseMap('dark')}>Dark</SegmentedButton>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-end gap-3">
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Geometry</span>
                  <SegmentedButton
                    active={layers.syntheticCables}
                    onClick={() => setLayers((current) => ({ ...current, syntheticCables: !current.syntheticCables }))}
                  >
                    {layers.syntheticCables ? 'Lines On' : 'Lines Off'}
                  </SegmentedButton>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Layout</span>
                  <SegmentedButton active={!panelIsFullscreen} onClick={() => setPanelMode('full')}>Balanced</SegmentedButton>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Screen</span>
                  <SegmentedButton active={panelIsFullscreen} onClick={() => setPanelMode(panelIsFullscreen ? 'full' : 'map')}>
                    {panelIsFullscreen ? 'Exit Full' : 'Full Screen'}
                  </SegmentedButton>
                </div>
              </div>
            </div>
          </div>
          <BundleTruthNotice
            bundleKey={bundleKey}
            bundleInfo={bundleInfo}
            summary={summary}
            scenarioLoadStatus={scenarioLoadStatus}
            scenarioLoad={scenarioLoad}
            scenarioLoadMatches={scenarioLoadMatches}
            scenarioLoadError={scenarioLoadError}
            scenarioResolutionNotice={scenarioResolutionNotice}
            advisoryResult={advisoryResult}
            demoPreset={demoPreset}
            activeDemoPreset={activeDemoPreset}
            videoMode={videoMode}
          />
        </section>

        <RoleInsightStrip
          roleMode={roleMode}
          summary={summary}
          selectedRegion={selectedRegion}
          selectedScenario={selectedScenario}
          metricStep={selectedMetricStep}
          currentStep={currentStep}
          currentActiveMw={currentActiveMw}
          currentReactiveMvar={currentReactiveMvar}
          opfStatus={opfStatus}
          scenarioLoadStatus={scenarioLoadStatus}
          scenarioChartSourceKind={scenarioChartSourceKind}
          formatNumber={number}
          tierLabel={tierLabel}
          tierAccent={tierAccent}
          compactLabel={compactLabel}
          videoMode={videoMode}
        />
        <StakeholderProofCards roleMode={roleMode} />

        {workspaceView === 'overview' && (
          <>
            <OperatorOverviewPanel
              summary={summary}
              selectedScenario={selectedScenario}
              selectedRegion={selectedRegion}
              metricStep={selectedMetricStep}
              currentStep={currentStep}
              sourceKind={scenarioChartSourceKind}
            />
            {roleMode === 'admin' && (
              <AdminCommandCenterPanel
                summary={summary}
                selectedRegion={selectedRegion}
                selectedScenario={selectedScenario}
                bundleInfo={bundleInfo}
                opfStatus={opfStatus}
                areaDetailStatus={areaDetailStatus}
                scenarioLoadStatus={scenarioLoadStatus}
                demoPreset={demoPreset}
                videoMode={videoMode}
              />
            )}
          </>
        )}

        {workspaceView === 'ev' && hasPermission('read:ev') && (
          <EvOperationsPanel
            areaDetail={areaDetail}
            scenarioLoad={scenarioLoad}
            selectedAsset={selectedAsset}
            selectedScenario={selectedScenario}
            currentStep={currentStep}
            assets={selectedRegionPayload?.assets || []}
            loads={selectedRegionPayload?.loads || null}
            onSelectAsset={setSelectedAsset}
            recommendation={evsideRecommendation}
            recommendationRequest={evsideRecommendationRequest}
            recommendationStatus={evsideRecommendationStatus}
            recommendationError={evsideRecommendationError}
            roleMode={roleMode}
            onRefreshRecommendation={refreshEvsideRecommendation}
            onSelectRecommendedStation={selectEvsideRecommendedStation}
          />
        )}

        {workspaceView === 'full_cycle' && hasPermission('read:ev') && (
          <FullCycleDemoPanel
            selectedRegionKey={selectedRegionKey}
            selectedScenarioId={selectedScenarioId}
            selectedScenario={selectedScenario}
            selectedStationAsset={selectedStationAsset}
            candidateStations={(selectedRegionPayload?.assets || []).filter((asset) => isPublicEvStation(asset))}
            advisoryProposalMapping={selectedDetail?.advisoryProposalMapping}
            advisoryResult={advisoryResult}
            fallbackJob={fallbackJob}
            fallbackJobError={fallbackJobError}
            opfStatus={opfStatus}
            opfOverlay={opfOverlay}
            opfOverlayStatus={opfOverlayStatus}
            evsideRecommendation={evsideRecommendation}
            evsideRecommendationRequest={evsideRecommendationRequest}
            evsideRecommendationStatus={evsideRecommendationStatus}
            evsideRecommendationError={evsideRecommendationError}
            scenarioMetrics={selectedScenarioMetrics}
            scenarioGlobal={selectedScenarioGlobal}
            currentStep={currentStep}
            roleMode={roleMode}
            onRefreshRecommendation={refreshEvsideRecommendation}
            onSelectRecommendedStation={selectEvsideRecommendedStation}
            onEvaluateEvCompanySchedule={runEvCompanySchedule}
          />
        )}

        {workspaceView === 'simulation' && hasPermission('simulate') && (
          <WhatIfSimulationPanel
            selectedRegionKey={selectedRegionKey}
            selectedScenarioId={selectedScenarioId}
            selectedAsset={selectedAsset}
            currentStep={currentStep}
            auth={auth}
            opfStatus={opfStatus}
          />
        )}

        {workspaceView === 'qa' && roleMode === 'admin' && hasPermission('read:qa') && (
          <AreaDataCatalog areaDetail={areaDetail} />
        )}

        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
          <section className={mapCardClass}>
            <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
              <div>
                <h2 className="text-sm font-black uppercase tracking-[0.18em] text-[#bdf4ff]">Distribution Topology</h2>
                <p className="mt-1 text-xs text-[#c8d0e6]">
                  {selectedRegion ? regionDisplayCode(selectedRegion) : 'No region selected'} | {selectedScenario?.scenario_family || 'scenario'} | {selectedTopologyMetadata.topology_source || 'topology'}
                  {selectedTopologyMetadata.topology_candidate_id ? ` | candidate ${selectedTopologyMetadata.topology_candidate_id}` : ''}
                  {selectedTopologyMetadata.candidate_type ? ` | ${selectedTopologyMetadata.candidate_type}` : ''}
                </p>
                <p className="mt-2 max-w-3xl text-[11px] leading-relaxed text-[#93a3bd]">
                  Selected mode loads one solved scenario region. EV Area and Engineering mode lazy-load additional
                  visible chunks, so the browser does not fetch the full 2,060-region grid at startup.
                </p>
              </div>
              <div className="grid min-w-[260px] grid-cols-2 gap-3">
                <Stat label="Injected P" value={`${currentActiveMw.toFixed(3)} MW`} />
                <Stat label="Injected Q" value={`${currentReactiveMvar.toFixed(3)} Mvar`} />
              </div>
            </div>

            <div className={mapCanvasClass}>
              {panelIsFullscreen && (
                <button
                  onClick={() => setPanelMode('full')}
                  className="absolute right-4 top-4 z-[1000] rounded-xl border border-[#bdf4ff]/40 bg-[#111620]/95 px-4 py-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#bdf4ff]"
                >
                  Restore dashboard
                </button>
              )}
              <div className="absolute left-4 top-4 z-[1000] max-w-[290px] rounded-2xl border border-[#424655]/30 bg-[#0d1117]/92 p-4 text-xs shadow-[0_18px_40px_rgba(0,0,0,0.45)]">
                <div className="font-black text-[#dffbff]">{selectedRegion ? regionDisplayCode(selectedRegion) : 'Selected region'}</div>
                <div className="mt-2 text-[#c8d0e6]">{number(selectedRegion?.node_count)} buses, {number(selectedRegion?.cable_count)} cables, {number(selectedRegion?.asset_count)} assets</div>
                <div className="mt-2 text-[#93a3bd]">{loadStatusText(regionIndex, loadedRegions)} | area detail {areaDetailStatus || 'idle'}</div>
              </div>
              <div className="absolute bottom-4 right-4 z-[1000] max-w-[320px] rounded-2xl border border-[#424655]/30 bg-[#0d1117]/92 p-4 text-xs shadow-[0_18px_40px_rgba(0,0,0,0.45)]">
                <div className="mb-3 text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Map Legend</div>
                <div className="grid grid-cols-1 gap-2 text-[#c8d0e6]">
                  <Legend color={COLORS.cables} shape="line" label="Synthetic feeder edge" />
                  <Legend color={COLORS.serviceCable} shape="dashed" label="Service/PCC connection" />
                  <Legend color={COLORS.transformer} shape="diamond" label="Transformer terminal/link" />
                  <Legend color={COLORS.depot} shape="square" label="Depot / Optimise Prime site" />
                  <Legend color={COLORS.public} shape="circle" label="Public EV station" />
                  <Legend color={COLORS.load} shape="circle" label="Current scenario load" />
                </div>
              </div>
              <div className="absolute bottom-0 left-1/2 z-[1000] w-[720px] max-w-[calc(100%-32px)] -translate-x-1/2">
                <TimeSlider
                  currentStep={currentStep}
                  totalSteps={48}
                  stepMinutes={30}
                  onChange={handleStepChange}
                  isPlaying={isPlaying}
                  onPlayPause={() => setIsPlaying((value) => !value)}
                />
              </div>

              <MapContainer center={center} zoom={8} className="h-full w-full" preferCanvas>
          <TileLayer url={TILE_LAYERS[baseMap].url} attribution={TILE_LAYERS[baseMap].attribution} />
          <FlyToSelectedRegion region={selectedRegion} />
          <BoundsWatcher
            regionIndex={regionIndex}
            selectedRegionKey={selectedRegionKey}
            onVisibleRegions={setVisibleRegionKeys}
            onZoomChange={setMapZoom}
          />

          {layers.regionFootprints && regionIndex
            .filter((region) => (
              region.region_key === selectedRegionKey
              || Number(region.public_station_count || 0) > 0
            ))
            .map((region) => {
            const lat = Number(region.latitude);
            const lon = Number(region.longitude);
            if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
            return (
              <CircleMarker
                key={region.region_key}
                center={[lat, lon]}
                radius={Math.min(9, 2.8 + Math.sqrt(Number(region.cable_count || 0)) / 5)}
                pathOptions={{
                  color: selectedRegionKey === region.region_key ? '#bdf4ff' : tierColor(region.label_class === 'violation_prone' ? 'violation' : region.label_class === 'stress_prone' ? 'near' : 'safe'),
                  fillColor: selectedRegionKey === region.region_key ? '#bdf4ff' : '#151a22',
                  fillOpacity: selectedRegionKey === region.region_key ? 0.38 : 0.12,
                  weight: selectedRegionKey === region.region_key ? 2 : 0.8,
                }}
                eventHandlers={{ click: () => {
                  handleRegionChange(region.region_key);
                  setSelectedAsset({ area: region });
                } }}
              >
                <Tooltip>{regionDisplayCode(region)}</Tooltip>
                <Popup>
                  <strong>{regionDisplayCode(region)}</strong><br />
                  {number(region.node_count)} buses<br />
                  {number(region.cable_count)} synthetic cables<br />
                  {number(region.asset_count)} assets
                </Popup>
              </CircleMarker>
            );
          })}

          {activeChunks.map(({ key, payload }) => {
            const nodesById = new Map(payload.nodes.map((node) => [String(node.synthetic_bus_id), node]));
            const loads = assetLoadMaps(payload.loads);
            const scenarioStep = key === selectedRegionKey
              ? scenarioStepMaps(scenarioLoad, currentStep)
              : emptyStepMaps();
            return (
            <React.Fragment key={key}>
              {layers.syntheticCables && payload.cables.map((edge) => {
                const positions = routeGeometry(edge);
                if (positions.length < 2) return null;
                const isService = String(edge.edge_class || edge.cable_role || '').includes('service');
                const isElectrical = String(edge.route_truth_status || '').includes('electrical_topology_edge');
                const lineResult = scenarioStep.lineResults.get(String(edge.synthetic_cable_id));
                return (
                  <Polyline
                    key={edge.synthetic_cable_id}
                    positions={positions}
                    eventHandlers={{ click: () => setSelectedAsset({ edge }) }}
                    pathOptions={{
                      color: isService ? COLORS.serviceCable : isElectrical || String(edge.route_truth_status || '').includes('street_constrained') ? COLORS.cables : COLORS.fallbackCable,
                      weight: isService ? 0.85 : 1.75,
                      opacity: isService ? 0.45 : 0.72,
                      dashArray: isService ? '4 6' : undefined,
                    }}
                  >
                    <Popup>
                      <strong>{isService ? 'Synthetic service/PCC connection' : 'Compressed electrical feeder candidate'}</strong><br />
                      {edge.uk_cable_class}<br />
                      {number(edge.route_length_km, 3)} km<br />
                      {edge.cable_role}<br />
                      {edge.route_truth_status}<br />
                      {edge.routing_source}<br />
                      Loading: {number(lineResult?.loading_percent, 1)}%<br />
                      P/Q from: {number(lineResult?.p_from_mw, 3)} MW / {number(lineResult?.q_from_mvar, 3)} Mvar<br />
                      Click the line for full operator details.
                    </Popup>
                  </Polyline>
                );
              })}

              {layers.buses && payload.nodes.map((node) => {
                const presentation = nodePresentation(node);
                const busStepLoad = scenarioStep.busTotals.get(String(node.synthetic_bus_id));
                const busResult = scenarioStep.busResults.get(String(node.synthetic_bus_id));
                return (
                <MapGlyph
                  key={node.synthetic_bus_id}
                  center={[Number(node.latitude), Number(node.longitude)]}
                  color={presentation.color}
                  shape={presentation.shape}
                  size={presentation.size}
                  zoom={mapZoom}
                  fillOpacity={presentation.shape === 'circle' ? 0.42 : 0.35}
                  weight={presentation.shape === 'circle' ? 1 : 1.35}
                  eventHandlers={{ click: () => setSelectedAsset({ bus: node }) }}
                >
                  <Tooltip>{presentation.label}: {node.bus_kind}</Tooltip>
                  <Popup>
                    <strong>{presentation.label}</strong><br />
                    {node.synthetic_bus_id}<br />
                    {node.bus_kind}<br />
                    {number(node.nominal_voltage_kv, 2)} kV<br />
                    Step P/Q: {number(busStepLoad?.active_power_kw, 1)} kW / {number(busStepLoad?.reactive_power_kvar, 1)} kvar<br />
                    Solved V: {number(busResult?.vm_pu, 4)} p.u.<br />
                    Solved load: {number(busResult?.p_load_mw, 4)} MW / {number(busResult?.q_load_mvar, 4)} Mvar<br />
                    Confidence: {number(node.confidence, 2)}
                  </Popup>
                </MapGlyph>
                );
              })}

              {layers.transformers && payload.transformers.map((transformer) => {
                const node = nodesById.get(String(transformer.hv_synthetic_bus_id)) || nodesById.get(String(transformer.lv_synthetic_bus_id));
                if (!node) return null;
                return (
                  <MapGlyph
                    key={transformer.synthetic_transformer_link_id}
                    center={[Number(node.latitude), Number(node.longitude)]}
                    color={COLORS.transformer}
                    shape="diamond"
                    size={14}
                    zoom={mapZoom}
                    fillOpacity={0.18}
                    weight={2}
                    eventHandlers={{ click: () => setSelectedAsset({ transformer }) }}
                  >
                    <Popup>
                      <strong>Transformer link</strong><br />
                      {transformer.synthetic_transformer_link_id}<br />
                      HV: {number(transformer.rated_hv_kv, 2)} kV<br />
                      LV: {number(transformer.rated_lv_kv, 2)} kV<br />
                      Rating: {number(transformer.rated_power_mva, 2)} MVA
                    </Popup>
                  </MapGlyph>
                );
              })}

              {layers.depots && payload.assets.filter((asset) => asset.asset_type === 'depot').map((asset) => {
                const assetKeys = [asset.asset_id, asset.synthetic_bus_id, asset.simbench_node_id, asset.asset_pcc_synthetic_bus_id];
                const load = firstById(loads.totals, assetKeys);
                const componentKey = assetKeys.map((key) => String(key || '')).find((key) => loads.components.has(key));
                const components = componentKey ? loads.components.get(componentKey) || [] : [];
                const stepLoad = firstById(scenarioStep.assetTotals, assetKeys) || firstById(scenarioStep.nodeTotals, assetKeys);
                const busResult = firstById(scenarioStep.busResults, assetBusIds(asset));
                return (
                <React.Fragment key={asset.synthetic_asset_placement_id}>
                  {layers.loads && stepLoad && (
                    <CircleMarker
                      center={[Number(asset.latitude), Number(asset.longitude)]}
                      radius={loadBubbleRadius(stepLoad, mapZoom, asset.asset_type)}
                      pathOptions={{ color: COLORS.loadHalo, fillColor: COLORS.load, fillOpacity: 0.18, weight: 1.6 }}
                      eventHandlers={{ click: () => setSelectedAsset({ asset, load, components }) }}
                    />
                  )}
                  <MapGlyph
                    center={[Number(asset.latitude), Number(asset.longitude)]}
                    color={COLORS.depot}
                    shape="square"
                    size={16}
                    zoom={mapZoom}
                    fillOpacity={0.62}
                    weight={2.2}
                    eventHandlers={{ click: () => setSelectedAsset({ asset, load, components }) }}
                  >
                    <Popup>
                      <strong>Depot PCC</strong><br />
                      {asset.asset_id}<br />
                      Step P/Q: {number(stepLoad?.active_power_kw, 1)} kW / {number(stepLoad?.reactive_power_kvar, 1)} kvar<br />
                      Bus V: {number(busResult?.vm_pu, 4)} p.u.<br />
                      Scenario-global transformer max: {number(scenarioStep.maxTrafo?.loading_percent, 1)}%<br />
                      Peak load: {number(load?.peak_kw, 1)} kW<br />
                      Mean load: {number(load?.mean_kw, 1)} kW<br />
                      Bus: {asset.synthetic_bus_id}<br />
                      {asset.placement_truth_status}<br />
                      Assigned: {number(asset.assigned_kw, 1)} kW
                    </Popup>
                  </MapGlyph>
                </React.Fragment>
                );
              })}

              {layers.publicStations && payload.assets.filter((asset) => asset.asset_type === 'public_ev_station' || asset.asset_type === 'service_terminal').map((asset) => {
                const assetKeys = [asset.asset_id, asset.synthetic_bus_id, asset.simbench_node_id, asset.asset_pcc_synthetic_bus_id];
                const load = firstById(loads.totals, assetKeys);
                const componentKey = assetKeys.map((key) => String(key || '')).find((key) => loads.components.has(key));
                const components = componentKey ? loads.components.get(componentKey) || [] : [];
                const stepLoad = firstById(scenarioStep.assetTotals, assetKeys) || firstById(scenarioStep.nodeTotals, assetKeys);
                const busResult = firstById(scenarioStep.busResults, assetBusIds(asset));
                const assetLabel = assetDisplayName(asset);
                return (
                <React.Fragment key={asset.synthetic_asset_placement_id}>
                  {layers.loads && stepLoad && (
                    <CircleMarker
                      center={[Number(asset.latitude), Number(asset.longitude)]}
                      radius={loadBubbleRadius(stepLoad, mapZoom, asset.asset_type)}
                      pathOptions={{ color: COLORS.loadHalo, fillColor: COLORS.load, fillOpacity: 0.14, weight: 1 }}
                      eventHandlers={{ click: () => setSelectedAsset({ asset, load, components }) }}
                    />
                  )}
                  <MapGlyph
                    center={[Number(asset.latitude), Number(asset.longitude)]}
                    color={COLORS.public}
                    shape="circle"
                    size={3.2}
                    zoom={mapZoom}
                    fillOpacity={0.48}
                    weight={0.9}
                    pulse={Number(stepLoad?.active_power_kw || load?.peak_kw || 0) > 0}
                    eventHandlers={{ click: () => setSelectedAsset({ asset, load, components }) }}
                  >
                    <Tooltip>{assetLabel} - {number(stepLoad?.active_power_kw, 1)} kW now - {number(load?.peak_kw, 1)} kW peak</Tooltip>
                    <Popup>
                      <div className="min-w-[220px] text-xs leading-relaxed">
                        <strong>{assetLabel}</strong>
                        <PopupLine label="Station" value={firstDisplayValue(asset.station_id, asset.asset_id)} />
                        <PopupLine label="Assigned capacity" value={valueWithUnit(asset.assigned_kw, 1, 'kW')} />
                        <PopupLine label="EV capacity" value={valueWithUnit(asset.p_ev_capacity_kw, 1, 'kW')} />
                        <PopupLine label="Base model" value={publicStationBaseLoadLabel(asset)} />
                        <PopupLine label="PCC bus" value={asset.asset_pcc_synthetic_bus_id || asset.synthetic_bus_id} />
                        <PopupLine label="Placement truth" value={asset.placement_truth_status} />
                        {scenarioLoadStatus === 'loaded' ? (
                          <>
                            <PopupLine label="Step P" value={valueWithUnit(stepLoad?.active_power_kw, 1, 'kW')} />
                            <PopupLine label="Bus V" value={valueWithUnit(busResult?.vm_pu, 4, 'p.u.')} />
                          </>
                        ) : (
                          <div className="mt-2 rounded-md bg-amber-100 px-2 py-1 text-[11px] text-amber-900">
                            Live PF readings need the support API.
                          </div>
                        )}
                        <div className="mt-2 text-[11px] text-slate-600">Click marker to open station inspector.</div>
                      </div>
                    </Popup>
                  </MapGlyph>
                </React.Fragment>
                );
              })}
            </React.Fragment>
            );
          })}
              </MapContainer>
            </div>
          </section>

          {!panelIsFullscreen && (
            <aside className="flex flex-col gap-4">
              {!videoMode && selectedScenarioQa.level === 'hard_outlier' && (
                <section className="rounded-3xl border border-[#ef4444]/35 bg-[#ef4444]/10 p-5 text-xs leading-relaxed text-[#ffd6d6]">
                  <div className="font-black uppercase tracking-[0.16em] text-[#fecaca]">Data QA outlier</div>
                  <p className="mt-2">
                    This selected scenario contains values that are too extreme to present as a credible operator state.
                    Treat it as a generator QA failure candidate until the public-EV attachment and cable-rating logic is audited.
                  </p>
                  <ul className="mt-3 list-disc pl-4">
                    {selectedScenarioQa.reasons.map((reason) => <li key={reason}>{reason}</li>)}
                  </ul>
                </section>
              )}
                <StatCard
                  label="Severity"
                  value={stressDisplay(selectedScenario)}
                  sublabel={roleMode === 'admin' ? `${thermalMultiple(selectedScenario)} | ${rawStressLabel(selectedScenario)}` : thermalMultiple(selectedScenario)}
                  accent={tierAccent(selectedScenario?.overall_tier)}
                />
              <StatCard
                label="Voltage Margin"
                value={`${number(selectedMetricStep?.min_v_pu ?? (Number.isFinite(currentMinVoltage) ? currentMinVoltage : selectedScenario?.v_min_pu), 4)} p.u.`}
                sublabel="Worst minimum voltage at current step"
                accent="#bdf4ff"
                sourceKind={scenarioChartSourceKind}
              />
              <StatCard
                label="Scenario-global Loading"
                value={`${number(selectedMetricStep?.max_loading_percent ?? Math.max(currentMaxLineLoading, currentMaxTrafoLoading, selectedScenario?.max_loading_percent || 0), 1)}%`}
                sublabel="Highest solved cable or transformer loading in the whole selected scenario"
                accent="#f59e0b"
                sourceKind={scenarioChartSourceKind}
              />
              <StatCard
                label="Load Injection"
                value={`${currentActiveMw.toFixed(3)} MW`}
                sublabel={`Reactive ${currentReactiveMvar.toFixed(3)} Mvar at step ${Number(currentStep) + 1}`}
                accent="#60a5fa"
                sourceKind={scenarioChartSourceKind}
              />
              <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-5">
                <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Scenario-global Timeline</div>
                {scenarioLoadStatus === 'unavailable' && (
                  <div className="mt-3 rounded-2xl border border-[#f59e0b]/35 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#ffe8bd]">
                    {scenarioChartEmptyReason}
                  </div>
                )}
                <ScenarioCharts metrics={selectedScenarioMetrics} activeStep={currentStep} scopeLabel="Scenario-global" sourceKind={scenarioChartSourceKind} emptyReason={scenarioChartEmptyReason} />
                <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
                  <Stat label="Tier" value={tierLabel(selectedScenario?.overall_tier)} />
                  <Stat label="Chunk" value={scenarioLoadStatus || 'ready'} />
                  <Stat label="Buses" value={number(currentBusRows.length)} />
                  <Stat label="Lines" value={number(currentLineRows.length)} />
                </div>
              </section>
              <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-5">
                <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#7f8aa3]">Layer Presets</div>
                <div className="mt-3 flex flex-wrap gap-2">
                  <SegmentedButton onClick={() => setLayers(LAYER_PRESETS.planning)}>Planning</SegmentedButton>
                  <SegmentedButton onClick={() => setLayers(LAYER_PRESETS.demand)}>Demand</SegmentedButton>
                  <SegmentedButton onClick={() => setLayers(LAYER_PRESETS.electrical)}>Electrical</SegmentedButton>
                </div>
                <div className="mt-4 flex flex-wrap gap-2">
                  {Object.entries({
                    regionFootprints: 'Regions',
                    buses: 'Buses',
                    transformers: 'Transformers',
                    depots: 'Depots',
                    publicStations: 'Public EV',
                    loads: 'Loads',
                    validation: 'Validation',
                    gnn: 'GNN',
                  }).map(([key, label]) => (
                    <Toggle key={key} active={layers[key]} onClick={() => setLayers((current) => ({ ...current, [key]: !current[key] }))}>
                      {label}
                    </Toggle>
                  ))}
                </div>
              </section>
              {!videoMode && <section className="rounded-3xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-5 text-xs leading-relaxed text-[#ffe8bd]">
                <div className="font-black uppercase tracking-[0.16em]">Truth boundary</div>
                <p className="mt-2">
                  {selectedTopologyMetadata.source_truth_caveat}
                  {' '}Route status: {selectedTopologyMetadata.route_truth_status || 'n/a'}.
                  {' '}Electrical status: {selectedTopologyMetadata.electrical_truth_status || 'n/a'}.
                </p>
              </section>}
            </aside>
          )}

          <AssetDetailPanel
            selection={selectedDetail}
            onClose={() => setSelectedAsset(null)}
            canReadRaw={roleCanSeeRaw(roleMode) && hasPermission('read:raw')}
            roleMode={roleMode}
            opfStatus={opfStatus}
            opfEvidence={opfEvidence}
            opfOverlay={opfOverlay}
            opfOverlayStatus={opfOverlayStatus}
            opfOverlayError={opfOverlayError}
            fallbackJob={fallbackJob}
            fallbackJobError={fallbackJobError}
            initialDetailTab={requestedDetailTab}
            demoLabel={demoPresetDisplayLabel(demoPreset, activeDemoPreset)}
            advisoryLastKind={advisoryLastKind}
            onEvaluateAdvisory={runStationAdvisoryFixture}
            onEvaluateLiveAdvisory={runSelectedStationAdvisoryProposal}
            onEvaluateEvCompanySchedule={runEvCompanySchedule}
            onCancelFallback={cancelSelectedFallback}
          />
        </div>

        {!panelIsFullscreen && (
          <>
            <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-6">
              <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                <div>
                  <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#aab2c8]">Proposal Queue</div>
                  {!videoMode && <p className="mt-2 text-xs text-[#c8d0e6]">
                    Region-local scenario switcher. This list does not load scenario time-series chunks until a
                    scenario is selected.
                  </p>}
                </div>
                <div className="rounded-xl border border-[#424655]/30 bg-[#30343d] px-3 py-2 text-[10px] uppercase tracking-[0.16em] text-[#93a3bd]">
                  {number(scenarioOptions.length)} local scenario options
                </div>
              </div>
              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[850px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#424655]/25 text-[10px] uppercase tracking-[0.18em] text-[#aab2c8]">
                      <th className="py-3 pr-4">Region</th>
                      <th className="py-3 pr-4">Scenario</th>
                      <th className="py-3 pr-4">Severity</th>
                      <th className="py-3 pr-4">Min Voltage</th>
                      <th className="py-3 pr-4">Loading</th>
                      <th className="py-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {scenarioOptions.slice(0, 8).map((scenario) => (
                      <tr
                        key={scenario.scenario_id}
                        className={`cursor-pointer border-b border-[#424655]/15 hover:bg-[#30343d]/60 ${scenario.scenario_id === selectedScenarioId ? 'bg-[#bdf4ff]/8' : ''}`}
                        onClick={() => handleScenarioChange(scenario.scenario_id)}
                      >
                        <td className="py-4 pr-4 font-bold text-[#bdf4ff]">{scenario.ukpn_region_id}</td>
                        <td className="py-4 pr-4 font-mono text-[#dfe2eb]">{scenario.scenario_family}</td>
                        <td className="py-4 pr-4 font-mono" title={roleMode === 'admin' ? rawStressLabel(scenario) : undefined}>
                          {stressDisplay(scenario)}
                        </td>
                        <td className="py-4 pr-4 font-mono">{number(scenario.v_min_pu, 4)} p.u.</td>
                        <td className="py-4 pr-4 font-mono">{number(scenario.max_loading_percent, 1)}%</td>
                        <td className="py-4 text-right">
                          <span className="rounded-full px-3 py-1 text-[10px] font-black uppercase tracking-[0.16em]" style={{ color: tierAccent(scenario.overall_tier), backgroundColor: `${tierAccent(scenario.overall_tier)}22` }}>
                            {tierLabel(scenario.overall_tier)}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {!videoMode && roleMode === 'admin' && hasPermission('read:qa') && <AreaDataCatalog areaDetail={areaDetail} />}

            <div className="grid gap-6 xl:grid-cols-3">
              <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-6">
                <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#aab2c8]">Load Injection</div>
                <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                  <Stat label="Active" value={`${currentActiveMw.toFixed(3)} MW`} />
                  <Stat label="Reactive" value={`${currentReactiveMvar.toFixed(3)} Mvar`} />
                  <Stat label="Peak" value={`${number(peakActiveMw, 3)} MW`} />
                  <Stat label="Step" value={String(Number(currentStep) + 1)} />
                </div>
              </section>

              <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-6">
                <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#aab2c8]">Vehicle / Public EV Activity</div>
                <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                  <Stat label="Assets" value={number(selectedRegion?.asset_count)} />
                  <Stat label="Stations" value={number(selectedRegion?.public_station_count)} />
                  <Stat label="Current P" value={`${number(currentActiveMw * 1000, 1)} kW`} />
                  <Stat label="Chunk" value={scenarioLoadStatus || 'ready'} />
                </div>
                <p className="mt-4 text-xs leading-relaxed text-[#c8d0e6]">
                  Public EV load is generated from the station inventory and proxy EV profile shapes,
                  then injected through the selected topology candidate PCC/load buses.
                </p>
              </section>

              <section className="rounded-3xl border border-[#424655]/25 bg-[#151a22] p-6">
                <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#aab2c8]">Recent Activity Feed</div>
                <div className="mt-4 space-y-4 text-xs text-[#c8d0e6]">
                  <div><span className="font-bold text-[#bdf4ff]">{selectedTopologyMetadata.topology_source || 'Topology'}</span> selected for {selectedRegion ? regionDisplayCode(selectedRegion) : 'region'}.</div>
                  <div><span className="font-bold text-[#bdf4ff]">Phase 4</span> scenario chunk {scenarioLoadStatus || 'ready'} for {selectedScenario?.scenario_family || 'scenario'}.</div>
                  <div><span className="font-bold text-[#bdf4ff]">Phase 5</span> readiness: {summary.readiness_tier || 'unknown'}.</div>
                </div>
              </section>
            </div>
          </>
        )}
      </div>
    </Layout>
  );
}

function Stat({ label, value }) {
  return (
    <SpotlightCard accent="#60a5fa" className="rounded-2xl border border-[#424655]/25 bg-[#151a22] p-3">
      <div title={String(label)} className="min-w-0 break-words text-[9px] uppercase tracking-[0.08em] text-[#7f8aa3]">{compactLabel(label, 20)}</div>
      <div className="mt-1 min-w-0 break-words text-lg font-black text-[#dffbff]">{value}</div>
    </SpotlightCard>
  );
}

function StatCard({ label, value, sublabel, accent = '#bdf4ff', sourceKind }) {
  return (
    <SpotlightCard accent={accent} className="min-w-0 rounded-3xl border border-[#424655]/25 bg-[#30343d] p-4 shadow-[0_14px_34px_rgba(0,0,0,0.2)] sm:p-5">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
        <div className="text-[10px] font-black uppercase leading-tight tracking-[0.18em] text-[#aab2c8]">{label}</div>
        {sourceKind && <DataSourceChip kind={sourceKind} />}
      </div>
      <div className="mt-3 min-w-0 break-words text-2xl font-black leading-tight md:text-3xl" style={{ color: accent }}>{value}</div>
      <div className="mt-2 text-xs leading-relaxed text-[#c8d0e6]">{sublabel}</div>
    </SpotlightCard>
  );
}

function Legend({ color, label, shape = 'circle' }) {
  const glyphClass = 'inline-flex h-4 w-4 shrink-0 items-center justify-center';
  let glyph = <span className="h-3 w-3 rounded-full" style={{ backgroundColor: color }} />;
  if (shape === 'square') glyph = <span className={`${glyphClass} border`} style={{ borderColor: color, backgroundColor: `${color}55` }} />;
  if (shape === 'diamond') glyph = <span className={`${glyphClass} rotate-45 border`} style={{ borderColor: color, backgroundColor: `${color}44` }} />;
  if (shape === 'triangle') glyph = <span style={{ width: 0, height: 0, borderLeft: '7px solid transparent', borderRight: '7px solid transparent', borderBottom: `13px solid ${color}` }} />;
  if (shape === 'hex') glyph = <span className="h-3 w-4" style={{ clipPath: 'polygon(25% 0, 75% 0, 100% 50%, 75% 100%, 25% 100%, 0 50%)', backgroundColor: color }} />;
  if (shape === 'line') glyph = <span className="h-[3px] w-5 rounded-full" style={{ backgroundColor: color }} />;
  if (shape === 'dashed') glyph = <span className="h-[3px] w-5 rounded-full border-t-2 border-dashed" style={{ borderColor: color }} />;
  return (
    <div className="flex items-center gap-2">
      {glyph}
      <span>{label}</span>
    </div>
  );
}

function finalTwinThemeVars(theme) {
  if (theme === 'light' || theme === 'ev-provider-light') {
    return {
      background: '#f5f7fb',
      color: '#132033',
      '--ft-card': '#ffffff',
      '--ft-muted-card': '#eef3fb',
      '--ft-border': 'rgba(52, 65, 88, 0.18)',
      '--ft-text': '#132033',
      '--ft-muted': '#516072',
    };
  }
  if (theme === 'high-contrast') {
    return {
      background: '#000000',
      color: '#ffffff',
      '--ft-card': '#050505',
      '--ft-muted-card': '#0f172a',
      '--ft-border': 'rgba(255,255,255,0.45)',
      '--ft-text': '#ffffff',
      '--ft-muted': '#dbeafe',
    };
  }
  return {
    background: '#0b111a',
    color: '#dfe2eb',
    '--ft-card': '#151a22',
    '--ft-muted-card': '#111620',
    '--ft-border': 'rgba(66,70,85,0.35)',
    '--ft-text': '#dfe2eb',
    '--ft-muted': '#93a3bd',
  };
}
