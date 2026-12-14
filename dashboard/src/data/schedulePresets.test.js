import { describe, expect, it } from 'vitest';

import { buildSchedulePreset, scheduleMetrics, scheduleRowsForSimulation } from './schedulePresets';

function mapping() {
  return {
    safe_to_evaluate: true,
    scenario_id: 'scenario-golden',
    station_id: '137778',
    proposal: {
      timebase_minutes: 30,
      submitted_schedule: Array.from({ length: 48 }, (_, step) => ({
        step,
        ev_kw: step >= 32 && step <= 38 ? 22 : 4,
        station_id: '137778',
        node_id: 'pcc-1',
      })),
      metadata: { scenario_id: 'scenario-golden', station_id: '137778' },
    },
  };
}

describe('schedule presets', () => {
  it.each(['safe_like', 'near_boundary', 'violation_stress', 'reduced_candidate'])('builds a valid 48-step %s schedule', (presetKey) => {
    const preset = buildSchedulePreset(mapping(), presetKey, {
      station: { station_id: '137778', assigned_kw: 150, asset_pcc_synthetic_bus_id: 'pcc-1' },
    });

    expect(preset.preset_key).toBe(presetKey);
    expect(preset.schedule_kw).toHaveLength(48);
    expect(preset.schedule_kw.every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
    expect(preset.metrics.step_count).toBe(48);
    expect(preset.truth_boundary).toContain('Submitted schedule');
  });

  it('keeps stress and reduced-candidate presets bounded and ordered by peak', () => {
    const base = mapping();
    const stress = buildSchedulePreset(base, 'violation_stress', { station: { assigned_kw: 150 } });
    const reduced = buildSchedulePreset(base, 'reduced_candidate', { station: { assigned_kw: 150 } });
    const near = buildSchedulePreset(base, 'near_boundary', { station: { assigned_kw: 150 } });

    expect(stress.metrics.peak_kw).toBeGreaterThan(near.metrics.peak_kw);
    expect(reduced.metrics.peak_kw).toBeLessThan(stress.metrics.peak_kw);
    expect(stress.metrics.peak_kw).toBeLessThanOrEqual(350);
  });

  it('normalizes aggregated PCC traces before using them as station-level safe-like requests', () => {
    const aggregate = mapping();
    aggregate.proposal.submitted_schedule = Array.from({ length: 48 }, (_, step) => ({
      step,
      ev_kw: step >= 28 && step <= 42 ? 628 : 90,
      station_id: '137778',
      node_id: 'pcc-1',
    }));

    const preset = buildSchedulePreset(aggregate, 'safe_like', {
      station: { station_id: '137778', assigned_kw: 5.06 },
    });

    expect(preset.source).toBe('station_capacity_normalized_pcc_trace');
    expect(preset.original_peak_kw).toBe(628);
    expect(preset.metrics.peak_kw).toBeLessThan(6);
    expect(preset.station_request_base_peak_kw).toBeLessThan(6);
  });

  it('exports PF simulation rows without inventing reactive power', () => {
    const preset = buildSchedulePreset(mapping(), 'safe_like');
    const rows = scheduleRowsForSimulation(preset.schedule_kw, {
      mapping: mapping(),
      station: { station_id: '137778', asset_id: 'asset-1', asset_pcc_synthetic_bus_id: 'pcc-1' },
    });

    expect(rows).toHaveLength(48);
    expect(rows[0]).toMatchObject({
      time_index: 0,
      q_kvar: 0,
      source: 'full_cycle_demo_schedule',
      station_id: '137778',
    });
  });

  it('summarizes requested energy deterministically', () => {
    expect(scheduleMetrics([10, 10, 0], 30).requested_energy_kwh).toBe(10);
  });
});
