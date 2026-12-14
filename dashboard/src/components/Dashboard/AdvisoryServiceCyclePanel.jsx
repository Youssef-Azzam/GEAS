import React, { memo, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock3,
  FileJson,
  GitBranch,
  Loader2,
  MapPin,
  Play,
  RefreshCw,
  Route,
  ShieldCheck,
  Zap,
} from 'lucide-react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import {
  buildSelectedStationAdvisoryProposal,
  evaluateEvCompanySchedule,
} from '../../data/advisoryApi';
import advisoryReadyIndex from '../../data/finalTwinAdvisoryReadyIndex.generated.json';
import { requestEvsideFullCycleRecommendation } from '../../data/fullCycleDemoApi';
import {
  getFinalTwinBundleInfo,
  loadFinalTwinAdvisoryContextForBundle,
  loadFinalTwinRegion,
  loadFinalTwinRegionScenarioCoverage,
  loadFinalTwinScenarioLoadForBundle,
  loadFinalTwinStartup,
  loadFinalTwinStationTraceForBundle,
} from '../../data/loadFinalTwin';
import { buildFullCycleScheduleRequest } from '../../data/fullCycleDemoApi';
import { fallbackJobTerminal, loadFallbackJob } from '../../data/opfOverlayApi';
import { SCHEDULE_PRESETS } from '../../data/schedulePresets';
import {
  CHART_READY_REGION,
  CHART_READY_SCENARIO,
  CHART_READY_STATION,
} from '../FinalTwin/DemoPresetResolver';
import { formatDisplayId } from '../FinalTwin/fieldRegistry';

const BUNDLE_KEY = 'v3';
const TIME_INDEX = 36;
const GENERATED_READY_REGIONS = new Set((advisoryReadyIndex.regions || []).map((item) => String(item.region_key)));
const GENERATED_READY_SCENARIOS = new Set((advisoryReadyIndex.scenarios || []).map((item) => String(item.scenario_id)));
const OPF_CANDIDATE_MODES = {
  conservative: {
    key: 'conservative',
    label: 'Conservative schedule repair preview',
    preview_id: 'heuristic_conservative_preview_v1',
    stance: 'Retains more of the submitted schedule while reducing high-risk steps.',
    limitation: 'Deterministic browser preview; it is not a trained OPF checkpoint or an exact solver result.',
    reduction_floor: 0.78,
  },
  repair_learning: {
    key: 'repair_learning',
    label: 'Load-shifting schedule repair preview',
    preview_id: 'heuristic_load_shift_preview_v1',
    stance: 'Applies stronger reduction and shifts a bounded share into lower-risk steps.',
    limitation: 'Deterministic browser preview; it is not a trained OPF checkpoint or an exact solver result.',
    reduction_floor: 0.64,
  },
};

function number(value, digits = 1) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toLocaleString(undefined, { maximumFractionDigits: digits }) : 'n/a';
}

function finite(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function stationIdFor(asset) {
  return asset?.station_id || asset?.asset_id || asset?.id || null;
}

function nodeIdFor(asset, mapping) {
  return mapping?.proposal?.submitted_schedule?.[0]?.node_id
    || asset?.asset_pcc_synthetic_bus_id
    || asset?.electrical_node_id
    || asset?.synthetic_bus_id
    || null;
}

function isEvStation(asset) {
  const kind = String(asset?.asset_type || asset?.type || asset?.asset_kind || '').toLowerCase();
  return Boolean(
    stationIdFor(asset)
      && (
        asset?.station_id
        || kind.includes('ev')
        || kind.includes('charger')
        || finite(asset?.assigned_kw) > 0
        || finite(asset?.p_ev_capacity_kw) > 0
      ),
  );
}

function truthy(value) {
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return value !== 0;
  if (typeof value === 'string') return ['1', 'true', 'yes', 'y'].includes(value.toLowerCase());
  return false;
}

function isEvEquippedRegion(item) {
  return Number(item?.public_station_count ?? item?.ev_station_count ?? item?.asset_count ?? 0) > 0;
}

function isAdvisoryReadyScenarioRecord(record) {
  if (!record) return false;
  const supportOk = truthy(record.safe_to_load)
    || truthy(record.support_payload_available)
    || record.coverage_status === 'support_backed'
    || record.status === 'support_backed';
  const advisoryOk = truthy(record.live_advisory_ready)
    || truthy(record.advisory_context_available)
    || truthy(record.advisory_context?.safe_for_live_advisory);
  const evOk = Number(record.ev_station_count ?? record.public_station_count ?? 1) > 0;
  const hidden = truthy(record.hidden_from_default) || truthy(record.summary_research_only);
  return supportOk && advisoryOk && evOk && !hidden;
}

function readyScenarioIdSet(startup, coverage) {
  const readyIds = new Set();
  GENERATED_READY_SCENARIOS.forEach((scenarioId) => readyIds.add(scenarioId));
  (startup?.scenarioIndex || []).forEach((item) => {
    if (isAdvisoryReadyScenarioRecord(item)) readyIds.add(String(item.scenario_id));
  });
  (coverage?.records || []).forEach((item) => {
    if (isAdvisoryReadyScenarioRecord(item)) {
      readyIds.add(String(item.resolved_scenario_id || item.requested_scenario_id || item.scenario_id));
    }
  });
  return readyIds;
}

function regionHasReadyScenario(startup, regionKey) {
  if (GENERATED_READY_REGIONS.has(String(regionKey))) return true;
  return (startup?.scenarioIndex || []).some((item) => (
    item?.region_key === regionKey && isAdvisoryReadyScenarioRecord(item)
  ));
}

function labelScenario(scenario) {
  const family = scenario?.scenario_family || scenario?.family || scenario?.scenario_name || 'scenario';
  const tier = scenario?.overall_tier || scenario?.scenario_class || scenario?.status || 'unknown';
  const rating = scenario?.max_loading_percent ? `${number(scenario.max_loading_percent, 0)}%` : 'n/a';
  const readiness = scenario?.data_readiness || scenario?.coverage_status || scenario?.status || '';
  return `${family} | ${tier} | loading ${rating}${readiness ? ` | ${readiness}` : ''}`;
}

function stationDisplay(asset, fallbackId) {
  const id = stationIdFor(asset) || fallbackId;
  return formatDisplayId(id, 'station');
}

function scenarioDisplay(scenario, fallbackId) {
  const family = scenario?.scenario_family || scenario?.family || scenario?.scenario_name;
  return family ? family.replace(/_/g, ' ') : formatDisplayId(fallbackId, 'scenario');
}

function compactRequestId(value) {
  return formatDisplayId(value, 'scenario');
}

function makeStationScope(asset, scenarioLoad) {
  const stationKeys = [
    asset?.asset_id,
    asset?.station_id,
    asset?.synthetic_bus_id,
    asset?.asset_pcc_synthetic_bus_id,
    asset?.electrical_node_id,
  ].map((value) => String(value || '')).filter(Boolean);
  const sourceRows = [
    ...(scenarioLoad?.asset_step_loads || []),
    ...(scenarioLoad?.node_step_loads || []),
    ...(scenarioLoad?.raw_tables?.injection_timeseries || []),
  ];
  const rows = sourceRows
    .filter((row) => stationKeys.some((key) => [
      row.asset_id,
      row.station_id,
      row.simbench_node_id,
      row.synthetic_bus_id,
      row.node_id,
    ].map((value) => String(value || '')).includes(key)))
    .map((row) => ({
      step: Number(row.step ?? row.time_index),
      p_kw: finite(row.p_kw ?? row.ev_kw ?? row.active_power_kw) ?? 0,
      q_kvar: finite(row.q_kvar ?? row.reactive_power_kvar) ?? null,
      source: 'scenario_load',
    }))
    .filter((row) => Number.isInteger(row.step) && row.step >= 0 && row.step < 48);

  const byStep = new Map();
  rows.forEach((row) => {
    byStep.set(row.step, {
      step: row.step,
      p_kw: Math.max(0, row.p_kw || 0),
      q_kvar: row.q_kvar,
      source: row.source,
    });
  });
  const pKwSeries = Array.from({ length: 48 }, (_, step) => byStep.get(step) || { step, p_kw: 0, source: 'scenario_fill_zero' });
  return {
    active_in_selected_scenario: rows.length > 0,
    trace_scope: rows.length > 0 ? 'scenario_load_fallback' : 'missing',
    p_kw_series: pKwSeries,
    source_row_count: rows.length,
    current_p_kw: pKwSeries[TIME_INDEX]?.p_kw || 0,
  };
}

function scenarioRows(scenarioLoad) {
  const totals = scenarioLoad?.step_totals || [];
  const busRows = scenarioLoad?.bus_step_results || [];
  const lineRows = scenarioLoad?.line_step_results || [];
  const trafoRows = scenarioLoad?.trafo_step_results || [];
  return Array.from({ length: 48 }, (_, step) => {
    const total = totals.find((row) => Number(row.step) === step) || {};
    const buses = busRows.filter((row) => Number(row.step) === step).map((row) => finite(row.vm_pu)).filter((value) => value !== null);
    const lines = lineRows.filter((row) => Number(row.step) === step).map((row) => finite(row.loading_percent)).filter((value) => value !== null);
    const trafos = trafoRows.filter((row) => Number(row.step) === step).map((row) => finite(row.loading_percent)).filter((value) => value !== null);
    return {
      step,
      baseline_kw: finite(total.active_power_kw) ?? null,
      baseline_q_kvar: finite(total.reactive_power_kvar) ?? null,
      baseline_min_voltage: buses.length ? Math.min(...buses) : null,
      baseline_max_loading: Math.max(...lines, ...trafos, 0) || null,
    };
  });
}

function resultRows({ request, response, mapping, scenarioLoad }) {
  const baseline = scenarioRows(scenarioLoad);
  const requested = request?.schedule_kw || mapping?.proposal?.submitted_schedule?.map((row) => Number(row.ev_kw || 0)) || [];
  const original = mapping?.proposal?.submitted_schedule?.map((row) => Number(row.ev_kw || 0)) || [];
  const cap = response?.counter_offer?.recommended_max_ev_kw_by_time || [];
  const vMin = response?.predictions?.v_min_pu || [];
  const lineLoading = response?.predictions?.worst_edge_loading_percent || [];
  const trafoLoading = response?.predictions?.worst_trafo_loading_percent || [];
  const stress = response?.predictions?.stress_score || [];
  return Array.from({ length: 48 }, (_, step) => {
    const postLoading = Math.max(Number(lineLoading[step] || 0), Number(trafoLoading[step] || 0));
    return {
      ...baseline[step],
      step,
      original_kw: Number(original[step] || 0),
      requested_kw: Number(requested[step] || 0),
      recommended_kw: cap[step] === undefined ? null : Number(cap[step] || 0),
      predicted_v_min: vMin[step] === undefined ? null : Number(vMin[step]),
      predicted_loading: Number.isFinite(postLoading) && postLoading > 0 ? postLoading : null,
      predicted_stress: stress[step] === undefined ? null : Number(stress[step]) * 100,
    };
  });
}

function requestStats(request) {
  const schedule = request?.schedule_kw || [];
  const peak = schedule.length ? Math.max(...schedule.map(Number)) : null;
  const energy = schedule.reduce((total, value) => total + Number(value || 0) * 0.5, 0);
  return { peak, energy };
}

function counterOfferCapInfo(response, horizonLength) {
  const values = response?.counter_offer?.recommended_max_ev_kw_by_time || [];
  const status = String(response?.counter_offer?.counter_offer_status || response?.counter_offer?.status || '').toLowerCase();
  const reason = String(response?.counter_offer?.reason || response?.counter_offer?.rejection_reason || '').toLowerCase();
  const positiveSteps = values.filter((value) => Number(value) > 0).length;
  const zeroSteps = values.filter((value) => Number(value) === 0).length;
  const hasFullHorizon = values.length >= horizonLength;
  const horizonValues = values.slice(0, horizonLength);
  const validSteps = horizonValues.filter((value) => Number.isFinite(Number(value)) && Number(value) >= 0).length;
  const explicitlyUnavailable = ['unavailable', 'not_available', 'not needed', 'not_needed', 'missing', 'failed'].some((token) => status.includes(token) || reason.includes(token));
  const actionable = hasFullHorizon && validSteps === horizonLength && !explicitlyUnavailable;
  return {
    values: horizonValues,
    status: status || null,
    reason: reason || null,
    positiveSteps,
    zeroSteps,
    validSteps,
    hasFullHorizon,
    actionable,
  };
}

export function buildOpfCandidatePreview(mode, baseRows, response) {
  const candidate = OPF_CANDIDATE_MODES[mode];
  if (!candidate || !baseRows?.length || !baseRows.some((row) => Number(row.requested_kw) > 0)) return null;

  const requestedEnergy = baseRows.reduce((total, row) => total + Number(row.requested_kw || 0) * 0.5, 0);
  const counterOffer = counterOfferCapInfo(response, baseRows.length);
  const verdict = String(response?.verdict || '').toUpperCase();
  const hardGate = ['REJECT', 'CAUTIOUS'].includes(verdict)
    || Object.values(response?.gates || {}).some((gate) => ['fail', 'warn'].includes(String(gate?.status || '').toLowerCase()));

  let deferredPool = 0;
  const firstPass = baseRows.map((row, step) => {
    const requestedKw = Math.max(0, Number(row.requested_kw || 0));
    const modelCap = counterOffer.actionable ? Number(counterOffer.values[step]) : NaN;
    const predictedLoading = Number(row.predicted_loading || row.baseline_max_loading || 0);
    const predictedStress = Number(row.predicted_stress || 0);
    const loadingRisk = Math.max(0, (predictedLoading - 82) / 50);
    const stressRisk = Math.max(0, predictedStress / 100);
    const risk = Math.min(1, Math.max(loadingRisk, stressRisk, hardGate ? 0.25 : 0));
    const floor = candidate.reduction_floor;
    const scale = Math.max(floor, 1 - (mode === 'repair_learning' ? 0.34 : 0.22) * risk);
    const hasHardCap = Number.isFinite(modelCap) && modelCap >= 0;
    const capKw = hasHardCap ? modelCap : requestedKw;
    const candidateKw = Math.min(requestedKw * scale, capKw);
    const curtailedKw = Math.max(0, requestedKw - candidateKw);
    deferredPool += curtailedKw * 0.5;
    return {
      ...row,
      opf_candidate_kw: Number(candidateKw.toFixed(3)),
      opf_candidate_delta_kw: Number((candidateKw - requestedKw).toFixed(3)),
      opf_candidate_risk: Number(risk.toFixed(4)),
      opf_candidate_cap_kw: hasHardCap ? capKw : null,
    };
  });

  if (mode === 'repair_learning' && deferredPool > 0) {
    const lowRiskSteps = firstPass
      .map((row, index) => ({ index, risk: row.opf_candidate_risk, requested_kw: row.requested_kw }))
      .filter((row) => row.risk < 0.15)
      .sort((a, b) => a.risk - b.risk || a.requested_kw - b.requested_kw);
    let remainingKwh = deferredPool * 0.35;
    lowRiskSteps.forEach(({ index }) => {
      if (remainingKwh <= 0) return;
      const row = firstPass[index];
      const requestedKw = Number(row.requested_kw || 0);
      const scheduleLimitKw = Number.isFinite(row.opf_candidate_cap_kw)
        ? row.opf_candidate_cap_kw
        : requestedKw * 1.08;
      const headroomKw = Math.max(0, scheduleLimitKw - row.opf_candidate_kw);
      const addKw = Math.min(headroomKw, remainingKwh / 0.5);
      row.opf_candidate_kw = Number((row.opf_candidate_kw + addKw).toFixed(3));
      row.opf_candidate_delta_kw = Number((row.opf_candidate_kw - requestedKw).toFixed(3));
      remainingKwh -= addKw * 0.5;
    });
  }

  const candidateEnergy = firstPass.reduce((total, row) => total + Number(row.opf_candidate_kw || 0) * 0.5, 0);
  const requestedPeak = Math.max(...baseRows.map((row) => Number(row.requested_kw || 0)), 0);
  const candidatePeak = Math.max(...firstPass.map((row) => Number(row.opf_candidate_kw || 0)), 0);
  const curtailedEnergy = Math.max(0, requestedEnergy - candidateEnergy);

  return {
    ...candidate,
    evidence_kind: 'deterministic_schedule_repair_preview',
    schedule_kw: firstPass.map((row) => row.opf_candidate_kw),
    rows: firstPass,
    requested_energy_kwh: Number(requestedEnergy.toFixed(3)),
    candidate_energy_kwh: Number(candidateEnergy.toFixed(3)),
    curtailed_or_deferred_kwh: Number(curtailedEnergy.toFixed(3)),
    requested_peak_kw: Number(requestedPeak.toFixed(3)),
    candidate_peak_kw: Number(candidatePeak.toFixed(3)),
    peak_reduction_kw: Number(Math.max(0, requestedPeak - candidatePeak).toFixed(3)),
    served_fraction: requestedEnergy > 0 ? Number((candidateEnergy / requestedEnergy).toFixed(4)) : null,
    counter_offer_used_as_hard_cap: counterOffer.actionable,
    counter_offer_status: counterOffer.status,
    counter_offer_positive_steps: counterOffer.positiveSteps,
    counter_offer_zero_steps: counterOffer.zeroSteps,
    counter_offer_warning: counterOffer.actionable
      ? null
      : 'Counter-offer cap was unavailable or incomplete, so the preview did not use it as a hard schedule limit.',
    exact_fallback_required_before_approval: true,
    fallback_escalation_flag: hardGate || curtailedEnergy > 0,
    truth_boundary: 'This deterministic browser preview visualizes schedule-repair behavior. It is separate from trained OPF artifacts, exact AC-OPF, AC-PF validation, and operational approval.',
  };
}

const GATE_REASON_LABELS = {
  high_uncertainty: 'Prediction interval is wide',
  severe_ood: 'Submitted kW is outside registered support',
  ev_kw_above_training_support: 'Submitted kW is above training support',
  predicted_thermal_violation: 'Predicted loading exceeds thermal limit',
  predicted_voltage_violation: 'Predicted voltage risk',
  physics_gate_failed: 'Physics-risk gate failed',
  physics_fallback_queued: 'Exact fallback queued',
  physics_fallback_unavailable: 'Exact fallback unavailable',
};

function humanReason(reason) {
  return GATE_REASON_LABELS[reason] || String(reason || '').replace(/_/g, ' ');
}

function formatGateDetail(gate, gateName) {
  const reasons = gate?.reason_codes || [];
  const reasonText = reasons.length ? reasons.map(humanReason).join('; ') : 'Gate passed.';
  const details = gate?.details || {};
  if (gateName === 'ood' && (details.peak_ev_kw !== undefined || details.max_supported_ev_kw !== undefined)) {
    return `${reasonText} Peak ${number(details.peak_ev_kw, 1)} kW; support ${number(details.max_supported_ev_kw, 1)} kW.`;
  }
  if (gateName === 'uq' && (details.max_loading_upper_bound !== undefined || gate?.score !== undefined)) {
    return `${reasonText} Width ${number(gate.score, 3)}; loading upper ${number(details.max_loading_upper_bound, 1)}%.`;
  }
  if (gateName === 'physics') {
    return reasonText;
  }
  return reasonText || gate?.reason || 'Gate reported by advisory response.';
}

function gateDisplay(response, gateName, fallbackState) {
  const gate = response?.gates?.[gateName];
  if (gate) {
    return {
      status: gate.status || 'reported',
      detail: formatGateDetail(gate, gateName),
    };
  }
  if (!response) {
    return { status: 'pending', detail: 'Run advisory request first.' };
  }
  if (gateName === 'support') {
    const status = fallbackState && fallbackState !== 'not_attempted' ? fallbackState : 'not_reported';
    return {
      status,
      detail: fallbackState && fallbackState !== 'not_attempted'
        ? `Fallback route is ${fallbackState}; exact worker result is required for physics approval.`
        : 'Support gate was not emitted by this response variant.',
    };
  }
  return { status: 'not_reported', detail: 'Gate was not emitted by this response variant.' };
}

function StepBadge({ label, status, detail }) {
  const normalized = String(status || '').toLowerCase();
  const color = ['complete', 'pass', 'ok'].includes(normalized)
    ? '#2dd4bf'
    : ['running', 'queued', 'warn', 'cautious', 'optional'].includes(normalized)
      ? '#f59e0b'
      : ['failed', 'fail', 'reject', 'blocked'].includes(normalized)
        ? '#fb7185'
        : '#94a3b8';
  return (
    <div className="rounded-lg border bg-[#0f1720] p-3" style={{ borderColor: `${color}66` }}>
      <div className="text-[9px] font-black uppercase tracking-[0.16em]" style={{ color }}>{label}</div>
      <div className="mt-1 text-sm font-black text-[#f8fafc]">{status}</div>
      {detail ? <div className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">{detail}</div> : null}
    </div>
  );
}

function InfoCard({ icon, label, value, detail, fullValue, fullDetail, accent = '#38bdf8' }) {
  return (
    <div className="min-w-0 rounded-lg border border-[#374151]/50 bg-[#0f1720] p-4">
      <div className="flex items-center gap-2 text-[9px] font-black uppercase tracking-[0.16em] text-[#94a3b8]">
        {icon ? React.createElement(icon, { size: 14, style: { color: accent } }) : null}
        {label}
      </div>
      <div className="mt-2 truncate font-mono text-sm font-black text-[#f8fafc]" title={String(fullValue ?? value ?? 'n/a')}>
        {value ?? 'n/a'}
      </div>
      {detail ? (
        <div className="mt-1 truncate text-[11px] leading-relaxed text-[#94a3b8]" title={String(fullDetail ?? detail)}>
          {detail}
        </div>
      ) : null}
    </div>
  );
}

function EvsideRecommendationSummary({ evside }) {
  const response = evside?.response;
  if (!response) return null;
  const candidates = Array.isArray(response.candidates) ? response.candidates.slice(0, 3) : [];
  return (
    <div className="mt-3 rounded-lg border border-[#a78bfa]/30 bg-[#a78bfa]/10 p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="text-[10px] font-black uppercase tracking-[0.14em] text-[#ddd6fe]">EV-side recommendation</div>
        <div className="rounded-md border border-[#a78bfa]/35 bg-[#0f1720] px-2 py-1 text-[10px] font-black uppercase tracking-[0.12em] text-[#ddd6fe]">
          {response.mode || 'unknown'}
        </div>
      </div>
      <div className="mt-2 text-[11px] leading-relaxed text-[#c4b5fd]">
        {response.message || 'EV-side ranks stations; DigitalTwin evaluates grid risk separately.'}
      </div>
      {candidates.length ? (
        <div className="mt-3 grid gap-2">
          {candidates.map((candidate) => (
            <div key={`${candidate.rank}-${candidate.dashboard_station_id}`} className="rounded-md border border-[#475569]/45 bg-[#0f1720] p-2">
              <div className="flex items-center justify-between gap-2">
                <div className="font-mono text-xs font-black text-[#f8fafc]">
                  #{candidate.rank} {formatDisplayId(candidate.dashboard_station_id, 'station')}
                </div>
                <div className="text-[10px] font-bold text-[#cbd5e1]">
                  score {number(candidate.combined_score ?? candidate.rl_score, 3)}
                </div>
              </div>
              <div className="mt-1 text-[10px] leading-relaxed text-[#94a3b8]">
                action {candidate.evside_action_id || 'unmapped'} · {candidate.action_available ? 'available' : `masked: ${(candidate.mask_reasons || []).join(', ') || 'not available'}`}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="mt-3 rounded-md border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-2 text-[11px] text-[#fde68a]">
          No mapped live candidate was returned. This usually means the EV-side bridge is in portable/replay mode or the action crosswalk has no exact station mapping.
        </div>
      )}
    </div>
  );
}

function JsonDetails({ title, payload }) {
  return (
    <details className="rounded-lg border border-[#475569]/40 bg-[#0b1018] p-4">
      <summary className="cursor-pointer text-[10px] font-black uppercase tracking-[0.16em] text-[#cbd5e1]">{title}</summary>
      <pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-[#374151]/50 bg-[#05070d] p-3 font-mono text-[11px] leading-relaxed text-[#cbd5e1]">
        {payload ? JSON.stringify(payload, null, 2) : 'Not generated yet. Load context, build the JSON request, then run/rerun the advisory request.'}
      </pre>
    </details>
  );
}

function AdvisoryServiceCyclePanel({ canReadRaw = true }) {
  const [startup, setStartup] = useState(null);
  const [regionKey, setRegionKey] = useState(CHART_READY_REGION);
  const [scenarioId, setScenarioId] = useState(CHART_READY_SCENARIO);
  const [stationId, setStationId] = useState(CHART_READY_STATION);
  const [presetKey, setPresetKey] = useState('safe_like');
  const [region, setRegion] = useState(null);
  const [regionCoverage, setRegionCoverage] = useState(null);
  const [scenarioLoad, setScenarioLoad] = useState(null);
  const [advisoryContext, setAdvisoryContext] = useState(null);
  const [stationTrace, setStationTrace] = useState(null);
  const [mapping, setMapping] = useState(null);
  const [request, setRequest] = useState(null);
  const [response, setResponse] = useState(null);
  const [fallbackJob, setFallbackJob] = useState(null);
  const [evside, setEvside] = useState(null);
  const [opfCandidateMode, setOpfCandidateMode] = useState('');
  const [status, setStatus] = useState('idle');
  const [error, setError] = useState('');
  const [timings, setTimings] = useState({});

  useEffect(() => {
    let cancelled = false;
    loadFinalTwinStartup(BUNDLE_KEY)
      .then((loadedStartup) => {
        if (!cancelled) setStartup(loadedStartup);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const regionOptions = useMemo(() => (startup?.regionIndex || [])
    .filter((item) => item?.region_key && isEvEquippedRegion(item))
    .filter((item) => {
      const hasEmbeddedReadyScenario = regionHasReadyScenario(startup, item.region_key);
      const generatedReady = GENERATED_READY_REGIONS.has(String(item.region_key));
      return hasEmbeddedReadyScenario || generatedReady;
    }), [startup]);
  const scenarioOptions = useMemo(() => {
    const readyIds = readyScenarioIdSet(startup, regionCoverage);
    return (region?.scenarios || [])
      .filter((item) => item?.scenario_id)
      .filter((item) => {
        if (readyIds.size > 0) return readyIds.has(String(item.scenario_id));
        return isAdvisoryReadyScenarioRecord(item);
      });
  }, [region, regionCoverage, startup]);
  const stationOptions = useMemo(() => (region?.assets || [])
    .filter(isEvStation)
    .slice(0, 80), [region]);
  const selectedScenario = useMemo(() => scenarioOptions.find((item) => item.scenario_id === scenarioId) || null, [scenarioId, scenarioOptions]);
  const selectedStation = useMemo(() => stationOptions.find((item) => String(stationIdFor(item)) === String(stationId)) || null, [stationId, stationOptions]);
  const baseRows = useMemo(() => resultRows({ request, response, mapping, scenarioLoad }), [request, response, mapping, scenarioLoad]);
  const opfPreview = useMemo(() => buildOpfCandidatePreview(opfCandidateMode, baseRows, response), [opfCandidateMode, baseRows, response]);
  const rows = useMemo(() => baseRows.map((row, step) => ({
    ...row,
    opf_candidate_kw: opfPreview?.schedule_kw?.[step] ?? null,
  })), [baseRows, opfPreview]);
  const stats = requestStats(request);
  const bundleInfo = getFinalTwinBundleInfo(BUNDLE_KEY);
  const fallbackJobId = response?.fallback?.job_id || null;

  useEffect(() => {
    if (!fallbackJobId) {
      return undefined;
    }
    let cancelled = false;
    let pollCount = 0;
    const poll = async () => {
      try {
        const job = await loadFallbackJob(fallbackJobId);
        if (cancelled) return;
        setFallbackJob(job);
        pollCount += 1;
        if (fallbackJobTerminal(job) || pollCount >= 90) {
          cancelled = true;
        }
      } catch (pollError) {
        if (!cancelled) {
          setFallbackJob({
            job_id: fallbackJobId,
            state: 'unavailable',
            error: pollError?.message || String(pollError || 'fallback_poll_failed'),
          });
        }
        cancelled = true;
      }
    };
    poll();
    const interval = window.setInterval(() => {
      if (cancelled) {
        window.clearInterval(interval);
        return;
      }
      poll();
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [fallbackJobId]);

  async function loadContext(next = {}) {
    const targetRegion = next.regionKey || regionKey || CHART_READY_REGION;
    const targetScenario = next.scenarioId || scenarioId || CHART_READY_SCENARIO;
    const targetStation = next.stationId || stationId || CHART_READY_STATION;
    const started = performance.now();
    setStatus('loading_context');
    setError('');
    setRequest(null);
    setResponse(null);
    setFallbackJob(null);
    setOpfCandidateMode('');
    setMapping(null);
    setRegionCoverage(null);
    try {
      const loadedStartup = startup || await loadFinalTwinStartup(BUNDLE_KEY);
      const [regionResult, coverageResult] = await Promise.allSettled([
        loadFinalTwinRegion(targetRegion, BUNDLE_KEY),
        loadFinalTwinRegionScenarioCoverage(targetRegion, { bundleKey: BUNDLE_KEY }),
      ]);
      if (regionResult.status !== 'fulfilled') throw regionResult.reason;
      const loadedRegion = regionResult.value;
      const loadedCoverage = coverageResult.status === 'fulfilled' ? coverageResult.value : null;
      const readyIds = readyScenarioIdSet(loadedStartup, loadedCoverage);
      const readyLocalScenarios = (loadedRegion.scenarios || []).filter((item) => (
        item?.scenario_id && (readyIds.has(String(item.scenario_id)) || isAdvisoryReadyScenarioRecord(item))
      ));
      const station = (loadedRegion.assets || []).find((asset) => String(stationIdFor(asset)) === String(targetStation))
        || (loadedRegion.assets || []).find(isEvStation);
      const scenario = readyLocalScenarios.find((item) => item.scenario_id === targetScenario)
        || readyLocalScenarios[0];
      if (!station) throw new Error('No EV station/PCC could be resolved for this selected advisory-ready area.');
      if (!scenario) {
        throw new Error('No exact EV-equipped, support-backed, advisory-ready runtime sequence exists for this selected area. It is hidden from the request workflow.');
      }

      const resolvedStationId = String(stationIdFor(station));
      const resolvedScenarioId = scenario.scenario_id;
      const [load, context, traceResult] = await Promise.allSettled([
        loadFinalTwinScenarioLoadForBundle(targetRegion, resolvedScenarioId, BUNDLE_KEY),
        loadFinalTwinAdvisoryContextForBundle(targetRegion, resolvedScenarioId, { bundleKey: BUNDLE_KEY }),
        loadFinalTwinStationTraceForBundle(targetRegion, resolvedStationId, {
          bundleKey: BUNDLE_KEY,
          scenarioId: resolvedScenarioId,
          assetId: station.asset_id,
          syntheticBusId: station.synthetic_bus_id,
          pccBusId: station.asset_pcc_synthetic_bus_id,
        }),
      ]);
      if (load.status !== 'fulfilled') throw load.reason;
      const loadedScenarioLoad = load.value;
      const loadedContext = context.status === 'fulfilled' ? context.value : null;
      const loadedTrace = traceResult.status === 'fulfilled' ? traceResult.value : null;
      const selectedAssetScope = makeStationScope(station, loadedScenarioLoad);
      const nextMapping = buildSelectedStationAdvisoryProposal({
        asset: station,
        regionKey: targetRegion,
        scenarioId: resolvedScenarioId,
        timeIndex: TIME_INDEX,
        stationTraceResponse: loadedTrace,
        selectedAssetScope,
        scenarioLoad: loadedScenarioLoad,
        advisoryContext: loadedContext,
      });

      setStartup(loadedStartup);
      setRegion(loadedRegion);
      setRegionCoverage(loadedCoverage);
      setRegionKey(targetRegion);
      setScenarioId(resolvedScenarioId);
      setStationId(resolvedStationId);
      setScenarioLoad(loadedScenarioLoad);
      setAdvisoryContext(loadedContext);
      setStationTrace(loadedTrace || { mode: selectedAssetScope.trace_scope, time_series: selectedAssetScope.p_kw_series });
      setMapping(nextMapping);
      setTimings((previous) => ({ ...previous, context_ms: Math.round(performance.now() - started) }));
      setStatus(nextMapping?.safe_to_evaluate ? 'context_ready' : 'context_blocked');
      if (!nextMapping?.safe_to_evaluate) {
        setError(nextMapping?.message || 'Selected context is not ready for live advisory evaluation.');
      }
    } catch (loadError) {
      setError(loadError?.message || String(loadError || 'context_load_failed'));
      setStatus('failed');
    }
  }

  async function getEvsideRecommendation() {
    const started = performance.now();
    setStatus('evside_running');
    setError('');
    try {
      const result = await requestEvsideFullCycleRecommendation({
        selectedStation,
        stations: stationOptions,
        scenarioId,
        timeIndex: TIME_INDEX,
        advisoryResult: response,
      });
      setEvside(result);
      const recommendedId = result?.response?.selected_station_id || result?.response?.candidates?.[0]?.station_id || null;
      if (recommendedId && stationOptions.some((station) => String(stationIdFor(station)) === String(recommendedId))) {
        setStationId(String(recommendedId));
      }
      setTimings((previous) => ({ ...previous, evside_ms: Math.round(performance.now() - started) }));
      setStatus('evside_complete');
    } catch (evError) {
      setError(evError?.message || String(evError || 'evside_failed'));
      setStatus('failed');
    }
  }

  function buildRequestOnly() {
    try {
      if (!mapping?.safe_to_evaluate) throw new Error(mapping?.message || 'Load a valid station/scenario context first.');
      const built = buildFullCycleScheduleRequest(mapping, presetKey, {
        station: selectedStation,
        request_id: `advisory-service-${presetKey}-${Date.now()}`,
        metadata: {
          advisory_service_route: true,
          affected_region_key: regionKey,
          affected_station_id: stationId,
          affected_scenario_id: scenarioId,
          ui_truth_boundary: 'Request evaluation creates a new advisory result; it does not mutate the source grid dataset.',
        },
      });
      setRequest(built.request);
      setOpfCandidateMode('');
      setStatus('request_ready');
      return built.request;
    } catch (buildError) {
      setError(buildError?.message || String(buildError || 'request_build_failed'));
      setStatus('failed');
      return null;
    }
  }

  async function runRequestCycle() {
    const started = performance.now();
    setError('');
    setStatus('request_building');
    const builtRequest = buildRequestOnly();
    if (!builtRequest) return;
    setStatus('advisory_running');
    try {
      const advisory = await evaluateEvCompanySchedule(builtRequest);
      setResponse(advisory);
      if (!advisory?.fallback?.job_id) setFallbackJob(null);
      setOpfCandidateMode('');
      setTimings((previous) => ({
        ...previous,
        advisory_ms: Math.round(performance.now() - started),
        api_latency_ms: advisory?.latency_ms ?? null,
      }));
      setStatus('complete');
    } catch (runError) {
      setError(runError?.message || String(runError || 'advisory_request_failed'));
      setStatus('failed');
    }
  }

  const lifecycle = [
    ['Context', mapping?.safe_to_evaluate ? 'complete' : status === 'loading_context' ? 'running' : mapping ? 'failed' : 'pending', mapping?.status || 'station/scenario not loaded'],
    ['EV-side', evside ? 'complete' : status === 'evside_running' ? 'running' : 'optional', evside?.response?.mode || 'optional station ranking'],
    ['Request', request ? 'complete' : status === 'request_building' ? 'running' : 'pending', request?.request_id || '48-step JSON not built'],
    ['Advisory', response ? 'complete' : status === 'advisory_running' ? 'running' : error ? 'failed' : 'pending', response?.audit_id || response?.verdict || 'not submitted'],
  ];
  const sourceMode = stationTrace?.mode || mapping?.source_mode || 'scenario/support trace';
  const fallbackState = fallbackJob?.state || response?.fallback?.state || response?.fallback_status || response?.execution?.fallback_status || 'not_attempted';
  const modelSource = response?.execution?.model_source || response?.execution?.decision_source || response?.model_source || 'not_run';
  const promotionStatus = response?.execution?.promotion_status || response?.promotion_status || 'not_run';
  const displayedGates = ['uq', 'ood', 'support', 'physics'].map((gateName) => ({
    gateName,
    ...gateDisplay(response, gateName, fallbackState),
  }));
  const hasGateWarning = displayedGates.some((gate) => ['warn', 'fail', 'queued', 'unavailable'].includes(String(gate.status || '').toLowerCase()));
  const oodGate = response?.gates?.ood;
  const showOodSupportNote = Boolean(response && oodGate && ['warn', 'fail'].includes(String(oodGate.status || '').toLowerCase()));

  return (
    <section className="mb-5 rounded-lg border border-[#2dd4bf]/25 bg-[#0b1220] p-5">
      <div className="flex flex-col gap-4 xl:flex-row xl:items-start xl:justify-between">
        <div>
          <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#5eead4]">
            <Route size={15} />
            Grid-EV advisory workflow
          </div>
          <h1 className="mt-2 text-xl font-black text-[#f8fafc]">Grid-EV Advisory Control Center</h1>
          <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#94a3b8]">
            Submit a 48-step EV charging schedule, run the provisional PF surrogate with UQ/OOD/physics gates,
            preview deterministic schedule repairs, and escalate to exact fallback only when a validated solver path is required.
          </p>
        </div>
        <div className="rounded-lg border border-[#475569]/45 bg-[#0f1720] p-3 text-right text-xs text-[#cbd5e1]">
          <div className="font-black uppercase tracking-[0.14em] text-[#94a3b8]">Bundle</div>
          <div className="mt-1 font-mono">{bundleInfo.label}</div>
        </div>
      </div>

      <div className="mt-5 grid gap-3 md:grid-cols-4">
        {lifecycle.map(([label, stepStatus, detail]) => <StepBadge key={label} label={label} status={stepStatus} detail={detail} />)}
      </div>

      {error ? (
        <div className="mt-4 rounded-lg border border-[#fb7185]/35 bg-[#fb7185]/10 p-3 text-xs font-bold text-[#fecdd3]">
          {error}
        </div>
      ) : null}

      <div className="mt-5 grid gap-4 xl:grid-cols-[360px_minmax(0,1fr)]">
        <aside className="space-y-4">
          <section className="rounded-lg border border-[#374151]/50 bg-[#111827] p-4">
            <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#9ca3af]">
              <MapPin size={15} />
              Target grid context
            </div>
            <div className="mt-4 space-y-3">
              <label className="block text-[10px] font-black uppercase tracking-[0.12em] text-[#94a3b8]">
                Area (EV + advisory-ready only)
                <select
                  value={regionKey}
                  onFocus={() => { if (!startup) loadFinalTwinStartup(BUNDLE_KEY).then(setStartup).catch(() => {}); }}
                  onChange={(event) => setRegionKey(event.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#374151]/70 bg-[#0f1720] px-3 py-2 text-xs text-[#f8fafc]"
                >
                  <option value={regionKey}>{formatDisplayId(regionKey, 'area')}</option>
                  {regionOptions.map((regionOption) => (
                    <option key={regionOption.region_key} value={regionOption.region_key}>
                      {formatDisplayId(regionOption.region_key, 'area')} | {regionOption.scenario_count || regionOption.area_advisory_ready_count || 1} ready
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                onClick={() => loadContext({ regionKey })}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#60a5fa]/40 bg-[#60a5fa]/10 px-3 py-2 text-xs font-black uppercase tracking-[0.12em] text-[#dbeafe]"
              >
                <RefreshCw size={14} />
                Load selected area
              </button>
              <label className="block text-[10px] font-black uppercase tracking-[0.12em] text-[#94a3b8]">
                Scenario (exact runtime mapping only)
                <select
                  value={scenarioId}
                  onChange={(event) => setScenarioId(event.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#374151]/70 bg-[#0f1720] px-3 py-2 text-xs text-[#f8fafc]"
                >
                  <option value={scenarioId}>{selectedScenario ? labelScenario(selectedScenario) : scenarioId}</option>
                  {scenarioOptions.map((scenario) => (
                    <option key={scenario.scenario_id} value={scenario.scenario_id}>{labelScenario(scenario)}</option>
                  ))}
                </select>
              </label>
              <label className="block text-[10px] font-black uppercase tracking-[0.12em] text-[#94a3b8]">
                EV station / PCC
                <select
                  value={stationId}
                  onChange={(event) => setStationId(event.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#374151]/70 bg-[#0f1720] px-3 py-2 text-xs text-[#f8fafc]"
                >
                  <option value={stationId}>{formatDisplayId(stationId, 'station')}</option>
                  {stationOptions.map((station) => (
                    <option key={stationIdFor(station)} value={stationIdFor(station)}>
                      {stationDisplay(station)} | {number(station.assigned_kw ?? station.p_ev_capacity_kw, 0)} kW
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                onClick={() => loadContext({ regionKey, scenarioId, stationId })}
                disabled={status === 'loading_context'}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#2dd4bf]/45 bg-[#2dd4bf]/10 px-3 py-2 text-xs font-black uppercase tracking-[0.12em] text-[#ccfbf1] disabled:opacity-60"
              >
                {status === 'loading_context' ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
                Load scenario + station trace
              </button>
            </div>
          </section>

          <section className="rounded-lg border border-[#374151]/50 bg-[#111827] p-4">
            <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#9ca3af]">
              <Zap size={15} />
              Request controls
            </div>
            <div className="mt-4 grid grid-cols-2 gap-2">
              {Object.values(SCHEDULE_PRESETS).map((preset) => (
                <button
                  key={preset.key}
                  type="button"
                  onClick={() => setPresetKey(preset.key)}
                  className="rounded-lg border px-2 py-2 text-[10px] font-black uppercase tracking-[0.1em]"
                  style={{
                    borderColor: presetKey === preset.key ? '#2dd4bf' : 'rgba(55,65,81,0.7)',
                    color: presetKey === preset.key ? '#ccfbf1' : '#94a3b8',
                    background: presetKey === preset.key ? 'rgba(45,212,191,0.12)' : '#0f1720',
                  }}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <details className="mt-3 rounded-lg border border-[#475569]/35 bg-[#0b1018] p-3 text-[11px] leading-relaxed text-[#cbd5e1]">
              <summary className="cursor-pointer font-black uppercase tracking-[0.12em] text-[#f8fafc]">Workflow note</summary>
              <div className="mt-2">
                Build JSON request creates the 48-step EV-company payload. Run advisory submits it to the live API. EV-side ranks stations only; DigitalTwin evaluates grid risk.
              </div>
            </details>
            <div className="mt-3 grid grid-cols-1 gap-2">
              <button
                type="button"
                onClick={getEvsideRecommendation}
                disabled={!region}
                className="flex items-center justify-center gap-2 rounded-lg border border-[#a78bfa]/45 bg-[#a78bfa]/10 px-3 py-2 text-xs font-black uppercase tracking-[0.12em] text-[#ddd6fe] disabled:opacity-60"
              >
                <GitBranch size={14} />
                Get EV-side recommendation
              </button>
              <button
                type="button"
                onClick={buildRequestOnly}
                disabled={!mapping?.safe_to_evaluate}
                className="flex items-center justify-center gap-2 rounded-lg border border-[#f59e0b]/45 bg-[#f59e0b]/10 px-3 py-2 text-xs font-black uppercase tracking-[0.12em] text-[#fde68a] disabled:opacity-60"
              >
                <FileJson size={14} />
                Build JSON request
              </button>
              <button
                type="button"
                onClick={runRequestCycle}
                disabled={!mapping?.safe_to_evaluate || status === 'advisory_running'}
                className="flex items-center justify-center gap-2 rounded-lg border border-[#2dd4bf]/45 bg-[#2dd4bf]/10 px-3 py-2 text-xs font-black uppercase tracking-[0.12em] text-[#ccfbf1] disabled:opacity-60"
              >
                {status === 'advisory_running' ? <Loader2 size={14} className="animate-spin" /> : <Activity size={14} />}
                Run advisory request
              </button>
            </div>
            <EvsideRecommendationSummary evside={evside} />
          </section>
        </aside>

        <main className="space-y-4">
          <div className="grid gap-3 md:grid-cols-4">
            <InfoCard icon={MapPin} label="Affected area" value={formatDisplayId(regionKey, 'area')} fullValue={regionKey} detail="Secondary-area chunk selected." />
            <InfoCard
              icon={Zap}
              label="Station / PCC"
              value={stationDisplay(selectedStation, stationId)}
              fullValue={stationId}
              detail={`PCC ${formatDisplayId(nodeIdFor(selectedStation, mapping), 'node')}`}
              fullDetail={nodeIdFor(selectedStation, mapping) || 'n/a'}
              accent="#f59e0b"
            />
            <InfoCard
              icon={ShieldCheck}
              label="Scenario"
              value={scenarioDisplay(selectedScenario, scenarioId)}
              fullValue={scenarioId}
              detail={formatDisplayId(scenarioId, 'scenario')}
              fullDetail={scenarioId}
              accent="#a78bfa"
            />
            <InfoCard
              icon={Clock3}
              label="Request"
              value={response?.verdict || status}
              detail={compactRequestId(response?.audit_id || request?.request_id || 'not submitted')}
              fullDetail={response?.audit_id || request?.request_id || 'not submitted'}
              accent="#2dd4bf"
            />
            <InfoCard icon={FileJson} label="Peak requested" value={`${number(stats.peak, 1)} kW`} detail={`${number(stats.energy, 1)} kWh over 48 half-hour steps`} accent="#38bdf8" />
            <InfoCard icon={Activity} label="API latency" value={timings.api_latency_ms === null || timings.api_latency_ms === undefined ? 'n/a' : `${number(timings.api_latency_ms, 0)} ms`} detail={`UI elapsed ${number(timings.advisory_ms, 0)} ms`} accent="#22c55e" />
            <InfoCard
              icon={GitBranch}
              label="EV-side mode"
              value={evside?.response?.mode || 'not run'}
              detail={evside?.response?.selected_station_id ? `recommended ${formatDisplayId(evside.response.selected_station_id, 'station')}` : 'EV-side ranks stations only.'}
              fullDetail={evside?.response?.selected_station_id || 'EV-side ranks stations only.'}
              accent="#c084fc"
            />
            <InfoCard icon={AlertTriangle} label="Trace source" value={sourceMode} detail={`Context ${number(timings.context_ms, 0)} ms`} accent="#fb7185" />
            <InfoCard icon={ShieldCheck} label="Model source" value={modelSource} detail={`Promotion ${promotionStatus}`} accent="#5eead4" />
            <InfoCard
              icon={Route}
              label="Fallback/OPF state"
              value={fallbackState}
              detail={fallbackJobId ? compactRequestId(fallbackJobId) : 'No exact fallback job'}
              fullDetail={fallbackJobId || 'No exact fallback job'}
              accent="#fb923c"
            />
          </div>

          <section className="rounded-lg border border-[#374151]/50 bg-[#111827] p-5">
            <div className="flex items-center justify-between">
              <div>
                <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#9ca3af]">
                  <Activity size={15} />
                  Schedule, advisory envelope, and grid response
                </div>
                <div className="mt-2 flex flex-wrap gap-2 text-[10px] font-bold">
                  <span className="rounded-full border border-[#38bdf8]/30 bg-[#38bdf8]/10 px-2 py-1 text-[#bae6fd]">left axis: station request kW</span>
                  <span className="rounded-full border border-[#94a3b8]/25 bg-[#94a3b8]/10 px-2 py-1 text-[#cbd5e1]">gray: PCC context trace</span>
                  <span className="rounded-full border border-[#f59e0b]/30 bg-[#f59e0b]/10 px-2 py-1 text-[#fde68a]">right axis: loading / stress</span>
                </div>
              </div>
              <div className="font-mono text-[11px] text-[#94a3b8]">48 half-hour steps</div>
            </div>
            <div className="mt-4 h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="rgba(148,163,184,0.14)" vertical={false} />
                  <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis yAxisId="kw" stroke="#38bdf8" tick={{ fontSize: 11 }} domain={[0, (dataMax) => Math.max(10, Math.ceil(Number(dataMax || 0) * 1.2))]} />
                  <YAxis yAxisId="context" orientation="right" hide domain={[0, (dataMax) => Math.max(1, Number(dataMax || 0))]} />
                  <YAxis yAxisId="pct" orientation="right" stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 140]} />
                  <Tooltip contentStyle={{ background: '#0f1720', border: '1px solid rgba(148,163,184,0.24)', borderRadius: 8 }} />
                  <Area yAxisId="kw" type="monotone" dataKey="requested_kw" name="Submitted schedule kW" fill="rgba(56,189,248,0.18)" stroke="#38bdf8" />
                  <Line yAxisId="context" type="monotone" dataKey="original_kw" name="Original PCC context kW" stroke="#94a3b8" strokeWidth={1.5} dot={false} />
                  <Line yAxisId="kw" type="monotone" dataKey="recommended_kw" name="Counter-offer cap kW" stroke="#2dd4bf" strokeWidth={2} dot={false} />
                  <Line yAxisId="kw" type="monotone" dataKey="opf_candidate_kw" name="Schedule repair preview kW" stroke="#fb7185" strokeWidth={2} strokeDasharray="6 4" dot={false} />
                  <Line yAxisId="pct" type="monotone" dataKey="predicted_loading" name="Predicted worst loading %" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  <Line yAxisId="pct" type="monotone" dataKey="predicted_stress" name="Predicted stress x100" stroke="#a78bfa" strokeWidth={2} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-lg border border-[#fb923c]/35 bg-[#111827] p-5">
            <div className="flex flex-col gap-3 xl:flex-row xl:items-start xl:justify-between">
              <div>
                <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#fdba74]">
                  <GitBranch size={15} />
                  Schedule repair previews
                </div>
                <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#cbd5e1]">
                  These deterministic browser previews show bounded curtailment and load-shifting behavior using the current advisory envelope.
                  Trained OPF artifacts and exact OPF/AC-PF validation remain separate runtime stages.
                </p>
              </div>
              <div className="rounded-lg border border-[#fb923c]/30 bg-[#fb923c]/10 px-3 py-2 text-[11px] font-bold text-[#fed7aa]">
                Exact fallback required before approval
              </div>
            </div>
            <div className="mt-4 grid gap-3 md:grid-cols-2">
              {Object.values(OPF_CANDIDATE_MODES).map((candidate) => (
                <button
                  key={candidate.key}
                  type="button"
                  onClick={() => setOpfCandidateMode(candidate.key)}
                  disabled={!request}
                  className="rounded-lg border p-4 text-left transition disabled:cursor-not-allowed disabled:opacity-50"
                  style={{
                    borderColor: opfCandidateMode === candidate.key ? '#fb923c' : 'rgba(71,85,105,0.55)',
                    background: opfCandidateMode === candidate.key ? 'rgba(251,146,60,0.14)' : '#0f1720',
                  }}
                >
                  <div className="flex items-center justify-between gap-3">
                    <div className="text-sm font-black text-[#f8fafc]">{candidate.label}</div>
                    <span className="rounded-md border border-[#fb923c]/35 bg-[#fb923c]/10 px-2 py-1 font-mono text-[10px] text-[#fed7aa]">
                      PREVIEW
                    </span>
                  </div>
                  <div className="mt-2 text-xs leading-relaxed text-[#cbd5e1]">{candidate.stance}</div>
                  <div className="mt-2 text-[11px] leading-relaxed text-[#fcd34d]">{candidate.limitation}</div>
                </button>
              ))}
            </div>
            {opfPreview ? (
              <>
                <div className="mt-4 grid gap-3 md:grid-cols-4">
                  <InfoCard icon={Zap} label="Candidate peak" value={`${number(opfPreview.candidate_peak_kw, 1)} kW`} detail={`${number(opfPreview.peak_reduction_kw, 1)} kW below submitted peak`} accent="#fb7185" />
                  <InfoCard icon={Activity} label="Candidate energy" value={`${number(opfPreview.candidate_energy_kwh, 1)} kWh`} detail={`${number(opfPreview.served_fraction * 100, 1)}% of submitted energy`} accent="#fb923c" />
                  <InfoCard icon={AlertTriangle} label="Deferred / curtailed" value={`${number(opfPreview.curtailed_or_deferred_kwh, 1)} kWh`} detail={opfPreview.fallback_escalation_flag ? 'Candidate preview requires exact fallback' : 'No exact fallback trigger from preview'} accent="#f59e0b" />
                  <InfoCard icon={ShieldCheck} label="Preview role" value="deterministic repair" detail={opfPreview.preview_id} accent="#a78bfa" />
                </div>
                {opfPreview.counter_offer_warning ? (
                  <div className="mt-4 rounded-lg border border-[#60a5fa]/30 bg-[#60a5fa]/10 p-3 text-xs leading-relaxed text-[#bfdbfe]">
                    {opfPreview.counter_offer_warning} The line shown is a browser-generated repair preview, not a backend-approved counter-offer.
                  </div>
                ) : null}
                <div className="mt-4 rounded-lg border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#fde68a]">
                  The repair-preview schedule is overlaid on the main chart. Exact OPF/AC-PF validation is still required before any operational approval.
                </div>
              </>
            ) : (
              <div className="mt-4 rounded-lg border border-[#475569]/45 bg-[#0b1018] p-3 text-xs leading-relaxed text-[#94a3b8]">
                Build a 48-step request first, then choose a deterministic schedule-repair preview.
              </div>
            )}
          </section>

          <section className="rounded-lg border border-[#374151]/50 bg-[#111827] p-5">
            <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-[0.18em] text-[#9ca3af]">
              <CheckCircle2 size={15} />
              Gates, verdict, and truth boundary
            </div>
            <div className="mt-4 grid gap-3 md:grid-cols-4">
              {displayedGates.map((gate) => {
                return (
                  <StepBadge
                    key={gate.gateName}
                    label={`${gate.gateName} gate`}
                    status={gate.status}
                    detail={gate.detail}
                  />
                );
              })}
            </div>
            {hasGateWarning ? (
              <div className="mt-4 rounded-lg border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#fde68a]">
                Safety boundary: this response is a new advisory audit for the submitted schedule. It does not mutate the PF scenario bundle and is not utility operational approval.
              </div>
            ) : null}
            {showOodSupportNote ? (
              <div className="mt-3 rounded-lg border border-[#60a5fa]/25 bg-[#60a5fa]/10 p-3 text-xs leading-relaxed text-[#bfdbfe]">
                OOD here means the submitted station schedule is outside the registered training-support envelope for kW/area features. It does not simply mean the scenario ID was absent from the dataset.
              </div>
            ) : null}
          </section>

          {canReadRaw ? (
            <div className="grid gap-3 xl:grid-cols-2">
              <JsonDetails title="Raw EV-company request JSON" payload={request} />
              <JsonDetails title="Raw advisory response JSON" payload={response} />
              <JsonDetails title="Raw schedule repair preview" payload={opfPreview} />
              <JsonDetails title="Raw mapping / affected grid context" payload={{
                mapping,
                advisoryContext,
                stationTraceStatus: stationTrace?.mode || stationTrace?.status || null,
                selectedStation,
                selectedScenario,
              }} />
              <JsonDetails title="Raw fallback / OPF job" payload={fallbackJob || response?.fallback || null} />
              <JsonDetails title="Raw EV-side recommendation" payload={evside} />
            </div>
          ) : (
            <div className="rounded-lg border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-4 text-xs leading-relaxed text-[#fde68a]">
              Admin raw inspection requires elevated access. Guest mode keeps the public workflow, charts, gates,
              timing, and verdicts visible while redacting raw request/response payloads and internal mappings.
            </div>
          )}
        </main>
      </div>
    </section>
  );
}

export default memo(AdvisoryServiceCyclePanel);
