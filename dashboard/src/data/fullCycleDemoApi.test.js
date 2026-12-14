import { describe, expect, it } from 'vitest';

import {
  advisoryTimingSummary,
  buildFullCycleScheduleRequest,
  initialCycleRecord,
  replaceCycleStep,
  timedCycleStep,
} from './fullCycleDemoApi';

function mapping() {
  return {
    safe_to_evaluate: true,
    scenario_id: 'scenario-golden',
    station_id: '137778',
    proposal: {
      area_id: 'area-golden',
      snapshot_id: 'snapshot-golden',
      timebase_minutes: 30,
      submitted_schedule: Array.from({ length: 48 }, (_, step) => ({
        step,
        ev_kw: 11,
        station_id: '137778',
        node_id: 'node-golden',
      })),
      metadata: { scenario_id: 'scenario-golden', station_id: '137778' },
    },
  };
}

describe('fullCycleDemoApi', () => {
  it('builds the EV-company schedule request with preset metadata', () => {
    const { request, preset } = buildFullCycleScheduleRequest(mapping(), 'near_boundary', {
      station: { assigned_kw: 120 },
      request_id: 'full-cycle-test',
    });

    expect(request.schema_version).toBe('grid_ev_company_schedule.v1');
    expect(request.request_id).toBe('full-cycle-test');
    expect(request.schedule_kw).toHaveLength(48);
    expect(request.metadata.schedule_preset).toBe('near_boundary');
    expect(request.metadata.truth_boundary).toContain('Submitted schedule');
    expect(preset.metrics.peak_kw).toBeGreaterThan(0);
  });

  it('updates cycle steps without dropping the orchestration boundary', () => {
    const cycle = initialCycleRecord({ scenarioId: 's1', stationId: 'st1', schedulePreset: 'safe_like' });
    const updated = replaceCycleStep(cycle, { name: 'advisory_runtime', status: 'complete', elapsed_ms: 123 });

    expect(updated.truth_boundary).toContain('not utility operational approval');
    expect(updated.steps.find((step) => step.name === 'advisory_runtime')).toMatchObject({
      status: 'complete',
      elapsed_ms: 123,
    });
  });

  it('captures successful and failed timed steps', async () => {
    const ok = await timedCycleStep('advisory_runtime', async () => ({ verdict: 'CAUTIOUS' }));
    const failed = await timedCycleStep('advisory_runtime', async () => {
      throw new Error('api unavailable');
    });

    expect(ok.step.status).toBe('complete');
    expect(ok.result.verdict).toBe('CAUTIOUS');
    expect(failed.step.status).toBe('failed');
    expect(failed.step.message).toContain('api unavailable');
  });

  it('summarizes advisory runtime metadata for timing cards', () => {
    const summary = advisoryTimingSummary({
      latency_ms: 188,
      verdict: 'CAUTIOUS',
      audit_id: 'audit-1',
      execution: {
        model_source: 'edge_temporal_pfnet',
        decision_source: 'policy',
        promotion_status: 'provisional',
        fallback_status: 'not_attempted',
      },
    });

    expect(summary.advisory_latency_ms).toBe(188);
    expect(summary.model_source).toBe('edge_temporal_pfnet');
    expect(summary.verdict).toBe('CAUTIOUS');
  });
});
