import React, { useEffect, useMemo, useState } from 'react';
import { CircleMarker, MapContainer, Polyline, Popup, TileLayer, Tooltip } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';

import Layout from '../Layout/Layout';
import { loadPhaseFrontendPayload } from '../../data/loadPhaseFrontends';

const AREA_COLORS = {
  EPN: '#34d399',
  LPN: '#f59e0b',
  SPN: '#60a5fa',
  unknown: '#94a3b8',
};

const COMPLETION_COLORS = {
  single_network: '#60a5fa',
  multi_network_composition: '#f97316',
  unplaced_review: '#ef4444',
  unknown: '#94a3b8',
};

const TIER_COLORS = {
  safe: '#22c55e',
  near: '#eab308',
  violation: '#ef4444',
  infeasible: '#9333ea',
  unknown: '#94a3b8',
};

const PHASE_COPY = {
  phase2: {
    navKey: 'phase2',
    routeLabel: 'Phase 2',
    eyebrow: 'Observed UKPN Graph',
    heading: 'Phase 2 UKPN Observed Graph Explorer',
    description:
      'This view shows the observed UKPN backbone produced by Phase 2: unresolved regions, public EV anchors, depot anchors, high-level UKPN nodes, sampled secondary network context, and depot attachment lines.',
    badge: 'Graph-first observed backbone',
  },
  phase3: {
    navKey: 'phase3',
    routeLabel: 'Phase 3',
    eyebrow: 'Bridge Completion',
    heading: 'Phase 3 Bridge and Regional Completion Explorer',
    description:
      'This view shows the bridge alphabet produced by Phase 3: completed UKPN regions, SimBench completion choices, depot bridges, public station bridges, review flags, and placement summary signals.',
    badge: 'Explicit scored bridge layer',
  },
  phase35: {
    navKey: 'phase35',
    routeLabel: 'Phase 3.5',
    eyebrow: 'Representative Feeder Topology',
    heading: 'Phase 3.5 Materialized Feeder Topology Explorer',
    description:
      'This view shows the Phase 3.5 handoff layer: materialized representative feeder buses, feeder line edges, transformer context, and asset-to-materialized-bus placements. These edges are surrogate topology from selected SimBench completions, not observed UKPN underground cable routes.',
    badge: 'Surrogate feeder topology handoff',
  },
  phase4: {
    navKey: 'phase4',
    routeLabel: 'Phase 4',
    eyebrow: 'Scenario Solver',
    heading: 'Phase 4 Scenario and Solver Explorer',
    description:
      'This view shows the compact dashboard-facing surface produced from Phase 4: scenario families, Dundee-informed public EV behaviour, region-level stress, repair outcomes, and sampled public-station demand anchors. It intentionally does not export the full nodal solver internals to the browser, and its straight anchor lines are not physical grid wires.',
    badge: 'Executable scenario and AC power-flow layer',
  },
};

const TILE_LAYER = {
  url: 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
  attribution:
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
};

function number(value, digits = 0) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return 'n/a';
  return parsed.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function shortId(value) {
  if (!value) return 'n/a';
  const text = String(value);
  return text.length > 34 ? `${text.slice(0, 31)}...` : text;
}

function sizeBy(value, min = 5, max = 20) {
  const parsed = Math.max(Number(value) || 0, 0);
  if (parsed <= 0) return min;
  return Math.min(max, min + Math.pow(parsed, 0.32));
}

function StatCard({ label, value, detail, accent = '#bdf4ff' }) {
  return (
    <div className="rounded-2xl border border-[#424655]/20 bg-[#151a22] p-4 shadow-[0_16px_32px_rgba(0,0,0,0.18)]">
      <div className="text-[10px] uppercase tracking-[0.2em] text-[#7f8aa3]">{label}</div>
      <div className="mt-3 text-2xl font-extrabold" style={{ color: accent }}>
        {value}
      </div>
      <div className="mt-2 text-xs leading-relaxed text-[#aab2c8]">{detail}</div>
    </div>
  );
}

function ToggleButton({ active, children, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-xl border px-3 py-2 text-[10px] font-bold uppercase tracking-[0.16em] transition-all ${
        active
          ? 'border-[#bdf4ff]/50 bg-[#bdf4ff]/12 text-[#dffbff]'
          : 'border-[#424655]/25 bg-[#151a22] text-[#7f8aa3] hover:text-[#dfe2eb]'
      }`}
    >
      {children}
    </button>
  );
}

function PopupTable({ rows }) {
  return (
    <div style={{ width: 280, maxWidth: '72vw', maxHeight: '45vh', overflow: 'auto', fontSize: 12 }}>
      {rows.map(([label, value]) => (
        <div key={label} style={{ display: 'grid', gridTemplateColumns: '105px 1fr', gap: 8, marginBottom: 5 }}>
          <strong>{label}</strong>
          <span style={{ overflowWrap: 'anywhere' }}>{value ?? 'n/a'}</span>
        </div>
      ))}
    </div>
  );
}

function LegendKey({ color, label, detail, dashed = false }) {
  return (
    <div className="flex min-w-0 items-center gap-2 rounded-xl border border-[#424655]/20 bg-[#0f172a]/70 px-3 py-2">
      <span
        className="h-3 w-6 flex-none rounded-full"
        style={{
          background: dashed ? 'transparent' : color,
          border: dashed ? `2px dashed ${color}` : `1px solid ${color}`,
        }}
      />
      <span className="min-w-0">
        <span className="block text-[11px] font-bold text-[#dfe2eb]">{label}</span>
        {detail && <span className="block text-[10px] leading-snug text-[#7f8aa3]">{detail}</span>}
      </span>
    </div>
  );
}

function PhaseVisualLegend({ phaseKey }) {
  if (phaseKey === 'phase4') {
    return (
      <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-5">
        <LegendKey color={TIER_COLORS.safe} label="Safe region" detail="Solved scenario region, no near/violation tier." />
        <LegendKey color={TIER_COLORS.near} label="Near limit" detail="Voltage or loading is close to a limit." />
        <LegendKey color={TIER_COLORS.violation} label="Violation" detail="At least one scenario breaches voltage/loading limits." />
        <LegendKey color="#7c3aed" label="Public station" detail="Sampled station anchor; size follows kW proxy." />
        <LegendKey color="#38bdf8" label="Assignment overlay" detail="Straight station-to-region demand assignment. Not a physical feeder or cable." dashed />
      </div>
    );
  }
  if (phaseKey === 'phase35') {
    return (
      <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-5">
        <LegendKey color="#38bdf8" label="Surrogate feeder edge" detail="Materialized SimBench line edge. Not an observed UKPN cable." />
        <LegendKey color="#5eead4" label="Materialized bus" detail="Representative bus copied into a UKPN region." />
        <LegendKey color="#f97316" label="Asset placement" detail="Depot/public EV asset mapped to a materialized bus." />
        <LegendKey color="#eab308" label="Review region" detail="Voltage or placement review remains visible." />
        <LegendKey color="#94a3b8" label="Region anchor" detail="UKPN observed region centroid used for display embedding." />
      </div>
    );
  }
  if (phaseKey === 'phase3') {
    return (
      <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
        <LegendKey color={COMPLETION_COLORS.single_network} label="Single completion" detail="One SimBench network selected." />
        <LegendKey color={COMPLETION_COLORS.multi_network_composition} label="Composition" detail="Multiple surrogate slots required." />
        <LegendKey color="#dc2626" label="Depot bridge" detail="Working-truth depot bridge." />
        <LegendKey color="#7c3aed" label="Public bridge" detail="Sampled public station bridge." />
      </div>
    );
  }
  return (
    <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
      <LegendKey color={AREA_COLORS.EPN} label="EPN region" detail="Eastern licence-area context." />
      <LegendKey color={AREA_COLORS.LPN} label="LPN region" detail="London licence-area context." />
      <LegendKey color={AREA_COLORS.SPN} label="SPN region" detail="Southern licence-area context." />
      <LegendKey color="#dc2626" label="Depot anchor" detail="Optimise Prime depot attachment." />
    </div>
  );
}

function Phase2Layers({ payload, visible }) {
  const layers = payload?.layers || {};
  return (
    <>
      {visible.regions &&
        (layers.regions || []).map((region) => (
          <CircleMarker
            key={region.ukpn_region_id}
            center={[region.mean_latitude, region.mean_longitude]}
            radius={sizeBy(region.member_node_count, 5, 22)}
            pathOptions={{
              color: AREA_COLORS[region.licence_area] || AREA_COLORS.unknown,
              fillColor: AREA_COLORS[region.licence_area] || AREA_COLORS.unknown,
              fillOpacity: 0.34,
              weight: 1,
            }}
          >
            <Tooltip>{region.boundary_display_name || region.ukpn_region_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Region', shortId(region.ukpn_region_id)],
                  ['Boundary', region.boundary_display_name],
                  ['Area', region.licence_area],
                  ['Members', number(region.member_node_count)],
                  ['Secondary', `${number(region.secondary_site_count)} sites / ${number(region.secondary_transformer_count)} transformers`],
                  ['Depots', number(region.depot_count)],
                  ['Public EV', number(region.public_station_count)],
                  ['Reason', region.unresolved_reason],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.publicStations &&
        (layers.public_stations_sample || []).map((station) => (
          <CircleMarker
            key={station.node_id}
            center={[station.latitude, station.longitude]}
            radius={3.5}
            pathOptions={{ color: '#a78bfa', fillColor: '#7c3aed', fillOpacity: 0.5, weight: 0.8 }}
          >
            <Tooltip>{station.display_name || station.node_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Station', station.display_name],
                  ['Node', shortId(station.node_id)],
                  ['Area', station.licence_area],
                  ['Source', station.source_family],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.secondaryNodes &&
        (layers.secondary_nodes_sample || []).map((node) => (
          <CircleMarker
            key={node.node_id}
            center={[node.latitude, node.longitude]}
            radius={3}
            pathOptions={{ color: '#94a3b8', fillColor: '#64748b', fillOpacity: 0.34, weight: 0.6 }}
          >
            <Tooltip>{node.display_name || node.node_id}</Tooltip>
          </CircleMarker>
        ))}

      {visible.highLevelNodes &&
        (layers.high_level_nodes || []).map((node) => (
          <CircleMarker
            key={node.node_id}
            center={[node.latitude, node.longitude]}
            radius={5}
            pathOptions={{ color: '#5eead4', fillColor: '#0f766e', fillOpacity: 0.78, weight: 1 }}
          >
            <Tooltip>{node.display_name || node.node_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Node', shortId(node.node_id)],
                  ['Type', node.node_type],
                  ['Name', node.display_name],
                  ['Area', node.licence_area],
                  ['Capacity', `${number(node.capacity_kva)} kVA`],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.depots &&
        (layers.depots || []).map((depot) => (
          <CircleMarker
            key={depot.node_id}
            center={[depot.latitude, depot.longitude]}
            radius={10}
            pathOptions={{ color: '#fecaca', fillColor: '#dc2626', fillOpacity: 0.96, weight: 2 }}
          >
            <Tooltip>{depot.display_name || depot.node_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Depot', depot.display_name],
                  ['Node', shortId(depot.node_id)],
                  ['Area', depot.licence_area],
                  ['Source', depot.source_family],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.depotLines &&
        (layers.depot_attachment_lines || []).map((line, index) => (
          <Polyline
            key={`${line.from_node_id}-${line.to_node_id}-${index}`}
            positions={[
              [line.from_latitude, line.from_longitude],
              [line.to_latitude, line.to_longitude],
            ]}
            pathOptions={{ color: '#ef4444', weight: 2.8, opacity: 0.82 }}
          >
            <Popup>
              <PopupTable
                rows={[
                  ['From', line.from_display_name || shortId(line.from_node_id)],
                  ['To', line.to_display_name || shortId(line.to_node_id)],
                  ['Confidence', number(line.confidence, 3)],
                  ['Distance', `${number(line.distance_km, 3)} km`],
                  ['Method', line.relation_method],
                ]}
              />
            </Popup>
          </Polyline>
        ))}
    </>
  );
}

function Phase3Layers({ payload, visible }) {
  const layers = payload?.layers || {};
  return (
    <>
      {visible.completedRegions &&
        (layers.completed_regions || []).map((region) => {
          const color = COMPLETION_COLORS[region.completion_mode] || COMPLETION_COLORS.unknown;
          return (
            <CircleMarker
              key={region.ukpn_region_id}
              center={[region.mean_latitude, region.mean_longitude]}
              radius={sizeBy(region.region_required_capacity_kva, 6, 24)}
              pathOptions={{
                color,
                fillColor: color,
                fillOpacity: 0.36,
                weight: region.review_required ? 2.4 : 1,
                dashArray: region.review_required ? '4 5' : undefined,
              }}
            >
              <Tooltip>{region.boundary_display_name || region.ukpn_region_id}</Tooltip>
              <Popup>
                <PopupTable
                  rows={[
                    ['Region', shortId(region.ukpn_region_id)],
                    ['Boundary', region.boundary_display_name],
                    ['Area', region.licence_area],
                    ['SimBench', region.simbench_network_id],
                    ['Mode', region.completion_mode],
                    ['Composition', number(region.composition_count)],
                    ['Confidence', number(region.confidence, 3)],
                    ['Score', number(region.selection_score, 3)],
                    ['Required', `${number(region.region_required_capacity_kva)} kVA`],
                    ['EV pressure', `${number(region.ev_pressure_kw, 1)} kW`],
                    ['Review', region.review_required ? region.review_reason || 'required' : 'no'],
                  ]}
                />
              </Popup>
            </CircleMarker>
          );
        })}

      {visible.publicStationBridges &&
        (layers.public_station_bridges_sample || []).map((station) => (
          <CircleMarker
            key={station.public_station_id}
            center={[station.public_latitude, station.public_longitude]}
            radius={station.review_required ? 6 : 3.8}
            pathOptions={{
              color: station.review_required ? '#fb923c' : '#a78bfa',
              fillColor: station.review_required ? '#f97316' : '#7c3aed',
              fillOpacity: station.review_required ? 0.85 : 0.48,
              weight: station.review_required ? 1.4 : 0.7,
            }}
          >
            <Tooltip>{station.public_station_name || station.public_station_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Station', station.public_station_name],
                  ['ID', station.public_station_id],
                  ['Region', shortId(station.ukpn_region_id)],
                  ['UKPN', station.ukpn_native_id],
                  ['Type', station.ukpn_node_type],
                  ['Confidence', number(station.confidence, 3)],
                  ['EV kW', number(station.estimated_public_ev_kw, 1)],
                  ['Review', station.review_required ? station.review_reason || 'required' : 'no'],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.depotBridges &&
        (layers.depot_bridges || []).map((depot) => (
          <CircleMarker
            key={depot.depot_id}
            center={[depot.depot_latitude, depot.depot_longitude]}
            radius={11}
            pathOptions={{ color: '#fecaca', fillColor: '#dc2626', fillOpacity: 0.96, weight: 2.2 }}
          >
            <Tooltip>{depot.depot_name}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Depot', depot.depot_name],
                  ['Region', shortId(depot.ukpn_region_id)],
                  ['UKPN', depot.ukpn_native_id],
                  ['Type', depot.ukpn_node_type],
                  ['Confidence', number(depot.confidence, 3)],
                  ['Depot kW', number(depot.estimated_depot_kw, 1)],
                  ['Review', depot.review_required ? depot.review_reason || 'required' : 'no'],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.depotLines &&
        (layers.depot_bridges || []).map((depot) => (
          <Polyline
            key={`${depot.depot_id}-line`}
            positions={[
              [depot.depot_latitude, depot.depot_longitude],
              [depot.ukpn_latitude, depot.ukpn_longitude],
            ]}
            pathOptions={{ color: '#ef4444', weight: 2.8, opacity: 0.8 }}
          />
        ))}
    </>
  );
}

function Phase4Layers({ payload, visible }) {
  const layers = payload?.layers || {};
  return (
    <>
      {visible.stationRegionLines &&
        (layers.public_station_region_lines || []).map((line, index) => (
          <Polyline
            key={`${line.public_station_id}-${line.ukpn_region_id}-${index}`}
            positions={[
              [line.public_latitude, line.public_longitude],
              [line.region_latitude, line.region_longitude],
            ]}
            pathOptions={{
              color: TIER_COLORS[line.region_overall_tier] || '#38bdf8',
              weight: 1.1,
              opacity: 0.28,
              dashArray: '4 8',
            }}
          >
            <Popup>
              <PopupTable
                rows={[
                  ['Station', line.public_station_name],
                  ['Region', shortId(line.ukpn_region_id)],
                  ['Region tier', line.region_overall_tier],
                  ['Region stress', number(line.region_stress_max, 2)],
                  ['EV kW proxy', number(line.estimated_public_ev_kw, 1)],
                  ['Confidence', number(line.confidence, 3)],
                  ['Important', 'Assignment overlay only; not a physical grid wire'],
                ]}
              />
            </Popup>
          </Polyline>
        ))}

      {visible.scenarioRegions &&
        (layers.scenario_regions || []).map((region) => {
          const color = TIER_COLORS[region.overall_tier] || TIER_COLORS.unknown;
          return (
            <CircleMarker
              key={region.ukpn_region_id}
              center={[region.mean_latitude, region.mean_longitude]}
              radius={sizeBy(region.stress_max, 7, 28)}
              pathOptions={{
                color,
                fillColor: color,
                fillOpacity: 0.38,
                weight: region.overall_tier === 'violation' || region.overall_tier === 'infeasible' ? 2.4 : 1.2,
              }}
            >
              <Tooltip>{region.boundary_display_name || region.ukpn_region_id}</Tooltip>
              <Popup>
                <PopupTable
                  rows={[
                    ['Region', shortId(region.ukpn_region_id)],
                    ['Boundary', region.boundary_display_name],
                    ['Area', region.licence_area],
                    ['Tier', region.overall_tier],
                    ['Scenarios', number(region.scenario_count)],
                    ['Stress', number(region.stress_max, 2)],
                    ['V min', number(region.v_min_pu, 4)],
                    ['Max loading', `${number(region.max_loading_percent, 1)}%`],
                    ['Public stations', number(region.phase3_public_station_count)],
                    ['EV pressure', `${number(region.ev_pressure_kw, 1)} kW`],
                  ]}
                />
              </Popup>
            </CircleMarker>
          );
        })}

      {visible.publicStations &&
        (layers.public_station_sample || []).map((station) => (
          <CircleMarker
            key={station.public_station_id}
            center={[station.public_latitude, station.public_longitude]}
            radius={sizeBy(station.estimated_public_ev_kw, 3, 10)}
            pathOptions={{
              color: station.review_required ? '#fb923c' : '#a78bfa',
              fillColor: station.review_required ? '#f97316' : '#7c3aed',
              fillOpacity: 0.46,
              weight: station.review_required ? 1.4 : 0.7,
            }}
          >
            <Tooltip>{station.public_station_name || station.public_station_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Station', station.public_station_name],
                  ['Region', shortId(station.ukpn_region_id)],
                  ['EV kW proxy', number(station.estimated_public_ev_kw, 1)],
                  ['Confidence', number(station.confidence, 3)],
                  ['Review', station.review_required ? 'yes' : 'no'],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}
    </>
  );
}

function Phase35Layers({ payload, visible }) {
  const layers = payload?.layers || {};
  return (
    <>
      {visible.feederLines &&
        (layers.materialized_lines_sample || []).map((line) => (
          <Polyline
            key={line.materialized_line_id}
            positions={[
              [line.from_display_latitude, line.from_display_longitude],
              [line.to_display_latitude, line.to_display_longitude],
            ]}
            pathOptions={{
              color: '#38bdf8',
              weight: 0.9,
              opacity: 0.26,
            }}
          >
            <Popup>
              <PopupTable
                rows={[
                  ['Line', shortId(line.simbench_line_id)],
                  ['Region', shortId(line.ukpn_region_id)],
                  ['Network', line.simbench_network_id],
                  ['Type', line.line_type_id],
                  ['Electrical length', `${number(line.electrical_length_km, 3)} km`],
                  ['Display length', `${number(line.display_length_km, 3)} km`],
                  ['Important', 'Representative surrogate edge; not an observed UKPN underground cable route'],
                ]}
              />
            </Popup>
          </Polyline>
        ))}

      {visible.regions &&
        (layers.topology_regions || []).map((region) => {
          const review = region.uk_voltage_compatibility_status !== 'compatible';
          const color = review ? '#eab308' : '#94a3b8';
          return (
            <CircleMarker
              key={region.ukpn_region_id}
              center={[region.target_latitude, region.target_longitude]}
              radius={sizeBy(region.materialized_node_count_expected, 6, 24)}
              pathOptions={{ color, fillColor: color, fillOpacity: 0.24, weight: review ? 2 : 1 }}
            >
              <Tooltip>{region.boundary_display_name || region.ukpn_region_id}</Tooltip>
              <Popup>
                <PopupTable
                  rows={[
                    ['Region', shortId(region.ukpn_region_id)],
                    ['Boundary', region.boundary_display_name],
                    ['Area', region.licence_area],
                    ['UK voltage', region.region_voltage_class],
                    ['Candidate voltage', region.candidate_voltage_class],
                    ['Review', region.uk_voltage_compatibility_status],
                    ['SimBench', region.simbench_network_id],
                    ['Nodes', number(region.materialized_node_count_expected)],
                    ['Lines', number(region.materialized_line_count_expected)],
                    ['Truth', region.truth_status],
                  ]}
                />
              </Popup>
            </CircleMarker>
          );
        })}

      {visible.nodes &&
        (layers.materialized_nodes_sample || []).map((node) => (
          <CircleMarker
            key={node.materialized_node_id}
            center={[node.display_latitude, node.display_longitude]}
            radius={2.2}
            pathOptions={{ color: '#5eead4', fillColor: '#14b8a6', fillOpacity: 0.44, weight: 0.5 }}
          >
            <Tooltip>{node.simbench_node_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Bus', shortId(node.simbench_node_id)],
                  ['Region', shortId(node.ukpn_region_id)],
                  ['Network', node.simbench_network_id],
                  ['Type', node.node_type],
                  ['Nominal kV', number(node.nominal_voltage_kv, 3)],
                  ['Geometry', node.display_geometry_policy],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}

      {visible.assetPlacements &&
        (layers.asset_placements_sample || []).map((placement) => (
          <CircleMarker
            key={placement.materialized_placement_id}
            center={[placement.display_latitude, placement.display_longitude]}
            radius={placement.asset_type === 'depot' ? 7 : 3.5}
            pathOptions={{
              color: placement.review_required ? '#f97316' : placement.asset_type === 'depot' ? '#ef4444' : '#a78bfa',
              fillColor: placement.review_required ? '#fb923c' : placement.asset_type === 'depot' ? '#dc2626' : '#7c3aed',
              fillOpacity: 0.65,
              weight: placement.review_required ? 1.8 : 0.8,
            }}
          >
            <Tooltip>{placement.asset_type}: {placement.asset_id}</Tooltip>
            <Popup>
              <PopupTable
                rows={[
                  ['Asset', `${placement.asset_type} ${placement.asset_id}`],
                  ['Region', shortId(placement.ukpn_region_id)],
                  ['Bus', shortId(placement.simbench_node_id)],
                  ['Assigned kW', number(placement.assigned_kw, 1)],
                  ['Mode', placement.placement_mode],
                  ['Truth status', placement.placement_truth_status],
                  ['Review', placement.review_required ? 'yes' : 'no'],
                  ['Reason', placement.review_reason],
                ]}
              />
            </Popup>
          </CircleMarker>
        ))}
    </>
  );
}

function PhaseLegend({ phaseKey, payload, visible, setVisible }) {
  const sample = payload?.map?.sample_policy || {};
  if (phaseKey === 'phase2') {
    return (
      <div className="flex flex-wrap gap-2">
        <ToggleButton active={visible.regions} onClick={() => setVisible((v) => ({ ...v, regions: !v.regions }))}>Regions</ToggleButton>
        <ToggleButton active={visible.depots} onClick={() => setVisible((v) => ({ ...v, depots: !v.depots }))}>Depots</ToggleButton>
        <ToggleButton active={visible.depotLines} onClick={() => setVisible((v) => ({ ...v, depotLines: !v.depotLines }))}>Depot Lines</ToggleButton>
        <ToggleButton active={visible.highLevelNodes} onClick={() => setVisible((v) => ({ ...v, highLevelNodes: !v.highLevelNodes }))}>GSP/Grid/Primary</ToggleButton>
        <ToggleButton active={visible.secondaryNodes} onClick={() => setVisible((v) => ({ ...v, secondaryNodes: !v.secondaryNodes }))}>Secondary Sample</ToggleButton>
        <ToggleButton active={visible.publicStations} onClick={() => setVisible((v) => ({ ...v, publicStations: !v.publicStations }))}>Public EV Sample</ToggleButton>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Public EV sample: {number(sample.public_station_sample_rows)} / {number(sample.public_station_total_rows)}
        </span>
      </div>
    );
  }

  if (phaseKey === 'phase4') {
    return (
      <div className="flex flex-wrap gap-2">
        <ToggleButton active={visible.scenarioRegions} onClick={() => setVisible((v) => ({ ...v, scenarioRegions: !v.scenarioRegions }))}>Scenario Regions</ToggleButton>
        <ToggleButton active={visible.publicStations} onClick={() => setVisible((v) => ({ ...v, publicStations: !v.publicStations }))}>Public Station Sample</ToggleButton>
        <ToggleButton active={visible.stationRegionLines} onClick={() => setVisible((v) => ({ ...v, stationRegionLines: !v.stationRegionLines }))}>Assignment Overlay</ToggleButton>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Exported public sample: {number(sample.public_station_sample_rows)} / {number(sample.public_station_total_rows_in_scenario_regions)}
        </span>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Lines: {number(sample.public_station_region_line_rows)}
        </span>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Full nodal rows kept local: {number(sample.raw_nodal_injection_rows_not_exported)}
        </span>
      </div>
    );
  }

  if (phaseKey === 'phase35') {
    return (
      <div className="flex flex-wrap gap-2">
        <ToggleButton active={visible.regions} onClick={() => setVisible((v) => ({ ...v, regions: !v.regions }))}>Regions</ToggleButton>
        <ToggleButton active={visible.feederLines} onClick={() => setVisible((v) => ({ ...v, feederLines: !v.feederLines }))}>Feeder Lines</ToggleButton>
        <ToggleButton active={visible.nodes} onClick={() => setVisible((v) => ({ ...v, nodes: !v.nodes }))}>Bus Sample</ToggleButton>
        <ToggleButton active={visible.assetPlacements} onClick={() => setVisible((v) => ({ ...v, assetPlacements: !v.assetPlacements }))}>Asset Placements</ToggleButton>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Lines: {number(sample.materialized_line_sample_rows)} / {number(sample.materialized_line_total_rows)}
        </span>
        <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
          Buses: {number(sample.materialized_node_sample_rows)} / {number(sample.materialized_node_total_rows)}
        </span>
      </div>
    );
  }

  return (
    <div className="flex flex-wrap gap-2">
      <ToggleButton active={visible.completedRegions} onClick={() => setVisible((v) => ({ ...v, completedRegions: !v.completedRegions }))}>Completed Regions</ToggleButton>
      <ToggleButton active={visible.depotBridges} onClick={() => setVisible((v) => ({ ...v, depotBridges: !v.depotBridges }))}>Depot Bridges</ToggleButton>
      <ToggleButton active={visible.depotLines} onClick={() => setVisible((v) => ({ ...v, depotLines: !v.depotLines }))}>Depot Lines</ToggleButton>
      <ToggleButton active={visible.publicStationBridges} onClick={() => setVisible((v) => ({ ...v, publicStationBridges: !v.publicStationBridges }))}>Public Bridges</ToggleButton>
      <span className="px-3 py-2 text-[11px] text-[#7f8aa3]">
        Public bridge sample: {number(sample.public_station_bridge_sample_rows)} / {number(sample.public_station_bridge_total_rows)}
      </span>
    </div>
  );
}

function DashboardLinks() {
  return (
    <div className="flex flex-wrap gap-2">
      <a href="/" className="rounded-xl border border-[#424655]/30 bg-[#151a22] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-[#aab2c8] hover:text-[#dfe2eb]">
        Main Dashboard
      </a>
      <a href="/front-phase2" className="rounded-xl border border-[#424655]/30 bg-[#151a22] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-[#aab2c8] hover:text-[#dfe2eb]">
        Front Phase 2
      </a>
      <a href="/front-phase3" className="rounded-xl border border-[#424655]/30 bg-[#151a22] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-[#aab2c8] hover:text-[#dfe2eb]">
        Front Phase 3
      </a>
      <a href="/front-phase35" className="rounded-xl border border-[#424655]/30 bg-[#151a22] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-[#aab2c8] hover:text-[#dfe2eb]">
        Front Phase 3.5
      </a>
      <a href="/front-phase4" className="rounded-xl border border-[#424655]/30 bg-[#151a22] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-[#aab2c8] hover:text-[#dfe2eb]">
        Front Phase 4
      </a>
    </div>
  );
}

export default function PhaseFrontendExplorer({ phaseKey }) {
  const [payload, setPayload] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [visible, setVisible] = useState(() =>
    phaseKey === 'phase2'
      ? {
          regions: true,
          depots: true,
          depotLines: true,
          highLevelNodes: true,
          secondaryNodes: false,
          publicStations: true,
        }
      : phaseKey === 'phase4'
        ? {
            scenarioRegions: true,
            publicStations: true,
            stationRegionLines: false,
          }
      : phaseKey === 'phase35'
        ? {
            regions: true,
            feederLines: true,
            nodes: false,
            assetPlacements: true,
          }
      : {
          completedRegions: true,
          depotBridges: true,
          depotLines: true,
          publicStationBridges: true,
        }
  );

  useEffect(() => {
    let cancelled = false;
    async function loadPayload() {
      try {
        setLoading(true);
        setError(null);
        const nextPayload = await loadPhaseFrontendPayload(phaseKey);
        if (!cancelled) setPayload(nextPayload);
      } catch (err) {
        if (!cancelled) setError(err.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadPayload();
    return () => {
      cancelled = true;
    };
  }, [phaseKey]);

  const copy = PHASE_COPY[phaseKey] || PHASE_COPY.phase2;
  const healthState = useMemo(
    () => ({
      label: loading ? 'Loading' : error ? 'Needs Data' : 'Exploring',
      accent: error ? '#ef4444' : '#bdf4ff',
      depotName: copy.routeLabel,
      scenarioId: payload?.snapshots?.scenario_batch_id || payload?.snapshots?.topology_snapshot_id || payload?.snapshots?.bridge_snapshot_id || payload?.snapshots?.graph_snapshot_id || 'phase output',
      networkId: phaseKey === 'phase4' ? 'Scenario injections and AC PF' : phaseKey === 'phase35' ? 'Materialized surrogate feeders' : phaseKey === 'phase3' ? 'SimBench completion bridges' : 'UKPN observed graph',
      bundleLabel: 'Local phase frontend',
      bundleMode: 'v3',
    }),
    [copy.routeLabel, error, loading, payload, phaseKey]
  );

  const summary = payload?.summary || {};
  const tableCounts = summary.table_counts || {};
  const mapCenter = payload?.map?.center ? [payload.map.center.lat, payload.map.center.lon] : [51.5074, -0.1278];
  const generated = payload?.generated_at_utc ? new Date(payload.generated_at_utc).toLocaleString() : 'n/a';

  return (
    <Layout activeTab={phaseKey} healthState={healthState}>
      <div className="flex flex-col gap-6">
        <section className="min-w-0 rounded-3xl border border-[#424655]/20 bg-gradient-to-br from-[#151a22] via-[#111827] to-[#0a0e14] p-6 shadow-[0_24px_70px_rgba(0,0,0,0.32)]">
          <div className="flex flex-col gap-5 xl:flex-row xl:items-end xl:justify-between">
            <div>
              <div className="text-[10px] font-bold uppercase tracking-[0.24em] text-[#bdf4ff]">{copy.eyebrow}</div>
              <h1 className="mt-2 text-4xl font-black tracking-tight text-[#dfe2eb]">{copy.heading}</h1>
              <p className="mt-3 max-w-5xl text-sm leading-relaxed text-[#aab2c8]">{copy.description}</p>
              <p className="mt-2 max-w-5xl text-[11px] leading-relaxed text-[#7f8aa3]">
                Local visualization route only. Truth-bearing data is exported from rebuilt phase artefacts under implementation_root, then served as frozen JSON from dashboard/public/data/phase-frontends. The main production dashboard remains unchanged.
              </p>
            </div>
            <DashboardLinks />
          </div>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <span className="rounded-full border border-[#bdf4ff]/30 bg-[#bdf4ff]/10 px-3 py-1 text-[10px] font-bold uppercase tracking-[0.18em] text-[#dffbff]">
              {copy.badge}
            </span>
            <span className="rounded-full border border-[#424655]/25 bg-[#151a22] px-3 py-1 text-[10px] font-bold uppercase tracking-[0.18em] text-[#7f8aa3]">
              Generated {generated}
            </span>
          </div>
        </section>

        {loading && (
          <div className="loading-container rounded-3xl border border-[#424655]/20 bg-[#10141a] py-20">
            <div className="loading-spinner"></div>
            <p>Loading phase frontend payload...</p>
          </div>
        )}

        {error && (
          <div className="error-container rounded-3xl border border-[#424655]/20 bg-[#10141a] py-20">
            <h2>Failed to load phase frontend payload</h2>
            <p>{error}</p>
            <p>
              Run <code>npm run export:phase-frontends</code> inside the dashboard folder, or run <code>npm run dev</code> normally so the predev hook refreshes it.
            </p>
          </div>
        )}

        {!loading && !error && payload && (
          <>
            <section className="grid gap-4 xl:grid-cols-4">
              {phaseKey === 'phase2' ? (
                <>
                  <StatCard label="Graph Nodes" value={number(summary.node_count)} detail="All observed UKPN, depot, and public station nodes in the Phase 2 graph." />
                  <StatCard label="Graph Edges" value={number(summary.edge_count)} detail="Engineering, contextual, depot, and public station attachment edges." />
                  <StatCard label="Unresolved Regions" value={number(summary.unresolved_region_count)} detail="Region objects passed forward for SimBench completion." />
                  <StatCard label="QA" value={number(summary.qa_status_counts?.pass)} detail="Blocking graph QA checks passing in the Phase 2 report." accent="#86efac" />
                </>
              ) : phaseKey === 'phase4' ? (
                <>
                  <StatCard label="Scenarios" value={number(summary.scenario_count)} detail="Compact Phase 4 scenario cases exported from the rebuilt scenario manifest." />
                  <StatCard label="Solver Steps" value={number(summary.solver_step_rows)} detail="AC power-flow time-step results retained in local engineering storage." />
                  <StatCard label="Dundee Sessions" value={number(summary.dundee_sessions_used)} detail="Canonical Dundee sessions used to build the duration-aware public EV behaviour prior." />
                  <StatCard label="QA" value={number(summary.qa_status_counts?.pass)} detail="Blocking scenario/solver QA checks passing in the Phase 4 report." accent="#86efac" />
                </>
              ) : phaseKey === 'phase35' ? (
                <>
                  <StatCard label="Regions" value={number(summary.region_count)} detail="UKPN unresolved regions with materialized representative feeder topology." />
                  <StatCard label="Buses" value={number(summary.materialized_node_rows)} detail="Materialized representative feeder bus rows retained in local engineering storage." />
                  <StatCard label="Lines" value={number(summary.materialized_line_rows)} detail="Materialized surrogate feeder line edges. These are not observed UKPN cable routes." />
                  <StatCard label="Review Items" value={number(summary.review_queue_rows)} detail="Visible voltage/placement review records carried forward from the critique." accent="#facc15" />
                </>
              ) : (
                <>
                  <StatCard label="Depot Bridges" value={number(tableCounts.depot_to_ukpn_final)} detail="Working-truth baseline v1 depot-to-UKPN bridges." />
                  <StatCard label="Public Bridges" value={number(tableCounts.public_station_to_ukpn_final)} detail="Public station-to-UKPN bridges available for ambient demand." />
                  <StatCard label="Completed Regions" value={number(tableCounts.ukpn_region_to_simbench_final)} detail="UKPN regions with selected SimBench completion decisions." />
                  <StatCard label="Placements" value={number(tableCounts.asset_node_placements)} detail="Depot and public EV station node-placement rows for Phase 4." accent="#86efac" />
                </>
              )}
            </section>

            <section className="rounded-3xl border border-[#424655]/20 bg-[#151a22] p-5 shadow-[0_20px_56px_rgba(0,0,0,0.24)]">
              <div className="mb-4 flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
                <div>
                  <h2 className="text-xl font-extrabold text-[#dfe2eb]">Interactive Map</h2>
              <p className="mt-1 text-xs text-[#7f8aa3]">
                Toggle layers to keep the browser smooth. Samples are deterministic, so the map is stable across reloads.
              </p>
              {phaseKey === 'phase4' && (
                <p className="mt-2 max-w-4xl rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 px-3 py-2 text-xs leading-relaxed text-[#fde68a]">
                  Phase 4 map lines are demand-assignment overlays from stations to solved UKPN regions, not physical grid lines.
                  Physical/surrogate feeder topology lives in the UKPN graph and SimBench completion artefacts, and should be visualized as a separate topology layer.
                </p>
              )}
              {phaseKey === 'phase35' && (
                <p className="mt-2 max-w-4xl rounded-2xl border border-[#38bdf8]/25 bg-[#38bdf8]/10 px-3 py-2 text-xs leading-relaxed text-[#bdf4ff]">
                  Phase 3.5 lines are materialized representative SimBench feeder edges embedded for display. They are useful for seeing topology structure and Phase 4 handoff, but they are not observed UKPN underground cable routes.
                </p>
              )}
                </div>
                <PhaseLegend phaseKey={phaseKey} payload={payload} visible={visible} setVisible={setVisible} />
              </div>
              <div className="h-[72vh] min-h-[580px] overflow-hidden rounded-3xl border border-[#424655]/20 bg-[#0f172a]">
                <MapContainer center={mapCenter} zoom={8} scrollWheelZoom style={{ height: '100%', width: '100%' }}>
                  <TileLayer url={TILE_LAYER.url} attribution={TILE_LAYER.attribution} />
                  {phaseKey === 'phase2' ? (
                    <Phase2Layers payload={payload} visible={visible} />
                  ) : phaseKey === 'phase4' ? (
                    <Phase4Layers payload={payload} visible={visible} />
                  ) : phaseKey === 'phase35' ? (
                    <Phase35Layers payload={payload} visible={visible} />
                  ) : (
                    <Phase3Layers payload={payload} visible={visible} />
                  )}
                </MapContainer>
              </div>
              <div className="mt-4">
                <PhaseVisualLegend phaseKey={phaseKey} />
              </div>
            </section>

            {phaseKey === 'phase3' && (
              <section className="rounded-3xl border border-[#424655]/20 bg-[#151a22] p-5">
                <h2 className="text-xl font-extrabold text-[#dfe2eb]">Placement Mode Summary</h2>
                <div className="mt-4 overflow-auto rounded-2xl border border-[#424655]/20">
                  <table className="min-w-full text-left text-xs">
                    <thead className="bg-[#0f172a] text-[#7f8aa3]">
                      <tr>
                        <th className="px-4 py-3 uppercase tracking-[0.16em]">Asset Type</th>
                        <th className="px-4 py-3 uppercase tracking-[0.16em]">Placement Mode</th>
                        <th className="px-4 py-3 uppercase tracking-[0.16em]">Rows</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(payload.placement_counts || []).map((row) => (
                        <tr key={`${row.asset_type}-${row.placement_mode}`} className="border-t border-[#424655]/20 text-[#dfe2eb]">
                          <td className="px-4 py-3">{row.asset_type}</td>
                          <td className="px-4 py-3">{row.placement_mode}</td>
                          <td className="px-4 py-3">{number(row.count)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {phaseKey === 'phase4' && (
              <>
                <section className="grid gap-4 xl:grid-cols-2">
                  <div className="min-w-0 rounded-3xl border border-[#424655]/20 bg-[#151a22] p-5">
                    <h2 className="text-xl font-extrabold text-[#dfe2eb]">Scenario Families</h2>
                    <p className="mt-2 text-xs leading-relaxed text-[#7f8aa3]">
                      Each row is a compact scenario summary. The detailed nodal injections remain local under implementation_root to keep this route fast.
                    </p>
                    <div className="mt-4 max-h-[420px] overflow-auto rounded-2xl border border-[#424655]/20">
                      <table className="min-w-[760px] text-left text-xs">
                        <thead className="sticky top-0 bg-[#0f172a] text-[#7f8aa3]">
                          <tr>
                            <th className="px-4 py-3 uppercase tracking-[0.16em]">Scenario</th>
                            <th className="px-4 py-3 uppercase tracking-[0.16em]">Family</th>
                            <th className="px-4 py-3 uppercase tracking-[0.16em]">Tier</th>
                            <th className="px-4 py-3 uppercase tracking-[0.16em]">Stress</th>
                            <th className="px-4 py-3 uppercase tracking-[0.16em]">V min</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(payload.scenario_summaries || []).map((row) => (
                            <tr key={row.scenario_id} className="border-t border-[#424655]/20 text-[#dfe2eb]">
                              <td className="px-4 py-3">{shortId(row.scenario_id)}</td>
                              <td className="px-4 py-3">{row.scenario_family}</td>
                              <td className="px-4 py-3" style={{ color: TIER_COLORS[row.overall_tier] || TIER_COLORS.unknown }}>{row.overall_tier}</td>
                              <td className="px-4 py-3">{number(row.stress_max, 2)}</td>
                              <td className="px-4 py-3">{number(row.v_min_pu, 4)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="min-w-0 rounded-3xl border border-[#424655]/20 bg-[#151a22] p-5">
                    <h2 className="text-xl font-extrabold text-[#dfe2eb]">Dundee Behaviour Prior</h2>
                    <p className="mt-2 text-xs leading-relaxed text-[#7f8aa3]">
                      The public EV shape is duration-aware: Dundee session energy is spread across occupied 30-minute slots, then blended with occupancy. It is still a behavioural prior, not local UKPN telemetry.
                    </p>
                    <div className="mt-4 space-y-2">
                      {(payload.public_ev_behaviour_profile || []).slice(0, 48).map((row) => (
                        <div key={row.step} className="grid grid-cols-[48px_1fr_70px] items-center gap-3 text-xs text-[#aab2c8]">
                          <span>t{row.step}</span>
                          <div className="h-3 overflow-hidden rounded-full bg-[#0f172a]">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-[#60d4fb] to-[#22c55e]"
                              style={{ width: `${Math.max(3, Math.min(100, Number(row.public_ev_shape || 0) * 100))}%` }}
                            />
                          </div>
                          <span>{number(row.public_ev_shape, 3)}</span>
                        </div>
                      ))}
                    </div>
                    <div className="mt-4 grid gap-3 sm:grid-cols-2">
                      <StatCard label="Profile Source" value={shortId((payload.public_ev_behaviour_profile || [])[0]?.profile_source)} detail="How the public EV curve was produced." />
                      <StatCard label="Median Duration" value={`${number((payload.public_ev_behaviour_profile || [])[0]?.median_duration_hours, 2)} h`} detail="Dundee session duration signal used by the prior." />
                    </div>
                  </div>
                </section>

                <section className="rounded-3xl border border-[#424655]/20 bg-[#151a22] p-5">
                  <h2 className="text-xl font-extrabold text-[#dfe2eb]">Top Stress Cases</h2>
                  <div className="mt-4 overflow-auto rounded-2xl border border-[#424655]/20">
                    <table className="min-w-[720px] text-left text-xs">
                      <thead className="bg-[#0f172a] text-[#7f8aa3]">
                        <tr>
                          <th className="px-4 py-3 uppercase tracking-[0.16em]">Scenario</th>
                          <th className="px-4 py-3 uppercase tracking-[0.16em]">Family</th>
                          <th className="px-4 py-3 uppercase tracking-[0.16em]">Driver</th>
                          <th className="px-4 py-3 uppercase tracking-[0.16em]">Stress</th>
                          <th className="px-4 py-3 uppercase tracking-[0.16em]">Repair</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(payload.stress_top || []).map((row) => (
                          <tr key={row.scenario_id} className="border-t border-[#424655]/20 text-[#dfe2eb]">
                            <td className="px-4 py-3">{shortId(row.scenario_id)}</td>
                            <td className="px-4 py-3">{row.scenario_family}</td>
                            <td className="px-4 py-3">{row.stress_driver}</td>
                            <td className="px-4 py-3">{number(row.stress_max, 2)}</td>
                            <td className="px-4 py-3">{row.repair_status}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              </>
            )}
          </>
        )}
      </div>
    </Layout>
  );
}
