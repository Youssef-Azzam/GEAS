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

