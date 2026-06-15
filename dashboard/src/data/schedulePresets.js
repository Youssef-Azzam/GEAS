const HORIZON = 48;
const DEFAULT_DEMO_CAPACITY_KW = 44;
const MAX_PRESENTATION_STRESS_KW = 350;

export const SCHEDULE_PRESETS = {
  safe_like: {
    key: 'safe_like',
    label: 'Safe-like request',
    description: 'Use a station-capacity-normalized version of the selected 48-step trace.',
  },
  near_boundary: {
    key: 'near_boundary',
    label: 'Near-boundary request',
    description: 'Scale the selected trace into a bounded evening-peak request intended to exercise CAUTIOUS behavior.',
  },
  violation_stress: {
    key: 'violation_stress',
    label: 'Violation stress request',
    description: 'Submit a deliberately high but capped external request to exercise REJECT/fallback behavior.',
  },
  reduced_candidate: {
    key: 'reduced_candidate',
    label: 'Reduced candidate repair',
    description: 'Reduce and partially shift the stress request to demonstrate counter-offer style mitigation.',
  },
};

function finiteNumber(value, fallback = null) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeSchedule(values) {
  const source = Array.isArray(values) ? values : [];
  return Array.from({ length: HORIZON }, (_, step) => Math.max(0, finiteNumber(source[step], 0)));
}

function baseScheduleFromMapping(mapping) {
  return normalizeSchedule((mapping?.proposal?.submitted_schedule || []).map((row) => row?.ev_kw));
}

function stationCapacityKw(station) {
  return Math.max(
    3.3,
    finiteNumber(station?.assigned_kw, null)
      ?? finiteNumber(station?.p_ev_capacity_kw, null)
      ?? finiteNumber(station?.capacity_kw, null)
      ?? DEFAULT_DEMO_CAPACITY_KW,
  );
}

function stationLevelRequestBase(rawSchedule, capacityKw) {
  const source = normalizeSchedule(rawSchedule);
  const rawPeak = Math.max(...source, 0);
  if (rawPeak <= 0) {
    const gentlePeak = clamp(capacityKw * 0.65, 2.5, 11);
    return Array.from({ length: HORIZON }, (_, step) => {
      const inEveningWindow = step >= 30 && step <= 40;
      const inShoulder = (step >= 26 && step < 30) || (step > 40 && step <= 44);
      const value = inEveningWindow ? gentlePeak : inShoulder ? gentlePeak * 0.45 : gentlePeak * 0.12;
      return Number(value.toFixed(6));
    });
  }
  const targetPeak = clamp(capacityKw * 0.85, 2.5, 22);
  const clearlyAggregatedTrace = rawPeak > Math.max(capacityKw * 2.5, 35);
  if (!clearlyAggregatedTrace) {
    return source.map((value) => Number(Math.min(value, targetPeak).toFixed(6)));
  }
  const scale = targetPeak / rawPeak;
  return source.map((value) => Number(Math.min(value * scale, targetPeak).toFixed(6)));
}

function peakWindowSchedule(baseSchedule, targetPeakKw, { start = 31, end = 42, backgroundFraction = 0.15 } = {}) {
  const basePeak = Math.max(...baseSchedule, 0);
  const schedule = baseSchedule.map((value) => Math.min(value, targetPeakKw * backgroundFraction));
  for (let step = start; step <= end; step += 1) {
    const taper = step === start || step === end ? 0.72 : step === start + 1 || step === end - 1 ? 0.88 : 1;
    schedule[step] = Math.max(schedule[step], Math.max(basePeak, targetPeakKw) * taper);
  }
  return schedule.map((value) => Number(value.toFixed(6)));
}

export function scheduleMetrics(scheduleKw, timebaseMinutes = 30) {
  const values = normalizeSchedule(scheduleKw);
  const peakKw = Math.max(...values, 0);
  const requestedEnergyKwh = values.reduce((total, value) => total + value * timebaseMinutes / 60, 0);
  return {
    step_count: values.length,
    peak_kw: Number(peakKw.toFixed(6)),
    requested_energy_kwh: Number(requestedEnergyKwh.toFixed(6)),
    nonzero_steps: values.filter((value) => value > 0).length,
  };
}

export function buildSchedulePreset(mapping, presetKey = 'safe_like', options = {}) {
  const preset = SCHEDULE_PRESETS[presetKey] ? presetKey : 'safe_like';
  const rawBase = baseScheduleFromMapping(mapping);
  const capacityKw = stationCapacityKw(options.station);
  const base = stationLevelRequestBase(rawBase, capacityKw);
  const rawBasePeak = Math.max(...rawBase, 0);
  const basePeak = Math.max(...base, 0);
  const cappedCapacity = clamp(capacityKw, 22, MAX_PRESENTATION_STRESS_KW);
  const nearPeak = clamp(Math.max(basePeak * 1.65, capacityKw * 1.35, 12), 6, 90);
  const stressPeak = clamp(Math.max(basePeak * 3.4, cappedCapacity * 1.05, 55), 22, MAX_PRESENTATION_STRESS_KW);
  let scheduleKw = base;
  let source = rawBasePeak > Math.max(capacityKw * 2.5, 35)
    ? 'station_capacity_normalized_pcc_trace'
    : 'station_trace';
  let truthBoundary = 'Submitted schedule preset only; physical result comes from advisory/PF/OPF evidence, not from preset generation.';

  if (preset === 'near_boundary') {
    scheduleKw = peakWindowSchedule(base, nearPeak, { start: 30, end: 41, backgroundFraction: 0.2 });
    source = 'bounded_demo_scaling';
  } else if (preset === 'violation_stress') {
    scheduleKw = peakWindowSchedule(base, stressPeak, { start: 28, end: 43, backgroundFraction: 0.25 });
    source = 'bounded_manual_stress_request';
  } else if (preset === 'reduced_candidate') {
    const stress = peakWindowSchedule(base, stressPeak, { start: 28, end: 43, backgroundFraction: 0.25 });
    const reducedPeak = clamp(stressPeak * 0.58, 22, 180);
    scheduleKw = stress.map((value, step) => {
      if (step >= 28 && step <= 43) return Math.min(value * 0.58, reducedPeak);
      if ((step >= 10 && step <= 17) || (step >= 44 && step <= 47)) return Math.max(value, reducedPeak * 0.42);
      return Math.min(value, reducedPeak * 0.2);
    }).map((value) => Number(value.toFixed(6)));
    source = 'bounded_candidate_reduction';
    truthBoundary = 'Submitted schedule candidate repair for demonstration; acceptance still requires advisory gates or validated physics evidence.';
  }

  const metrics = scheduleMetrics(scheduleKw, mapping?.proposal?.timebase_minutes || 30);
  return {
    ...SCHEDULE_PRESETS[preset],
    preset_key: preset,
    schedule_kw: normalizeSchedule(scheduleKw),
    metrics,
    source,
    original_peak_kw: Number(rawBasePeak.toFixed(6)),
    station_request_base_peak_kw: Number(basePeak.toFixed(6)),
    station_capacity_kw: Number(capacityKw.toFixed(6)),
    truth_boundary: truthBoundary,
  };
}

export function scheduleRowsForSimulation(scheduleKw, { mapping = null, station = null } = {}) {
  const stationId = mapping?.station_id || station?.station_id || station?.asset_id || null;
  const proposalRows = mapping?.proposal?.submitted_schedule || [];
  return normalizeSchedule(scheduleKw).map((pKw, step) => ({
    time_index: step,
    p_kw: pKw,
    q_kvar: 0,
    source: 'full_cycle_demo_schedule',
    asset_id: station?.asset_id || stationId,
    pcc_bus_id: station?.asset_pcc_synthetic_bus_id || proposalRows[step]?.node_id || null,
    station_id: stationId,
  }));
}
