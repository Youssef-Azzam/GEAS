import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  buildEvCompanyScheduleRequest,
  evaluateEvCompanySchedule,
  restorePersistedAdvisory,
} from './advisoryApi';


afterEach(() => {
  vi.restoreAllMocks();
});


function jsonResponse(payload) {
  return Promise.resolve({
    ok: true,
    headers: { get: () => 'application/json' },
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  });
}


describe('restorePersistedAdvisory', () => {
  it('restores exact audit detail with GET only', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => jsonResponse({
      audit_id: 'audit-1',
      station_id: '137778',
      scenario_id: 'scenario-golden',
      request: { metadata: { station_id: '137778' } },
      response: {
        audit_id: 'audit-1',
        verdict: 'CAUTIOUS',
        model_status: 'checkpoint_provisional',
        provenance: { promotion_status: 'provisional' },
      },
      gates: { uq: { status: 'pass' } },
      provenance: { promotion_status: 'provisional' },
    }));

    const restored = await restorePersistedAdvisory({
      auditId: 'audit-1',
      stationId: '137778',
      scenarioId: 'scenario-golden',
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toContain('/v1/evaluations/audit-1/detail');
    expect(fetchMock.mock.calls[0][1]?.method).toBeUndefined();
    expect(restored.source_status).toBe('persisted live result');
    expect(restored.persisted_result).toBe(true);
    expect(restored.raw_request_body.metadata.station_id).toBe('137778');
  });

  it('searches exact station/scenario then loads newest detail without POSTing', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockImplementationOnce(() => jsonResponse({
        count: 1,
        results: [{ audit_id: 'audit-newest', verdict: 'CAUTIOUS' }],
      }))
      .mockImplementationOnce(() => jsonResponse({
        audit_id: 'audit-newest',
        station_id: '137778',
        scenario_id: 'scenario-golden',
        request: { metadata: { station_id: '137778', scenario_id: 'scenario-golden' } },
        response: { audit_id: 'audit-newest', verdict: 'CAUTIOUS' },
        gates: {},
        provenance: {},
      }));

    const restored = await restorePersistedAdvisory({
      stationId: '137778',
      scenarioId: 'scenario-golden',
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toContain('station_id=137778');
    expect(fetchMock.mock.calls[0][0]).toContain('scenario_id=scenario-golden');
    expect(fetchMock.mock.calls.every(([, options]) => !options?.method || options.method === 'GET')).toBe(true);
    expect(restored.audit_id).toBe('audit-newest');
    expect(restored.source_status).toBe('persisted live result');
  });

  it('returns null when exact persisted history is empty', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => jsonResponse({ count: 0, results: [] }));

    await expect(restorePersistedAdvisory({
      stationId: '137778',
      scenarioId: 'scenario-golden',
    })).resolves.toBeNull();
  });
});


describe('EV-company schedule intake', () => {
  const mapping = {
    safe_to_evaluate: true,
    scenario_id: 'scenario-golden',
    station_id: '137778',
    proposal: {
      area_id: 'area-golden',
      snapshot_id: 'snapshot-golden',
      timebase_minutes: 30,
      submitted_schedule: Array.from({ length: 48 }, (_, step) => ({
        step,
        ev_kw: 10,
        station_id: '137778',
        node_id: 'node-golden',
      })),
      metadata: { scenario_id: 'scenario-golden', station_id: '137778' },
    },
  };

  it('builds the compact external 48-step contract', () => {
    const request = buildEvCompanyScheduleRequest(mapping, { request_id: 'presentation-001' });

    expect(request.schema_version).toBe('grid_ev_company_schedule.v1');
    expect(request.schedule_kw).toHaveLength(48);
    expect(request.station_id).toBe('137778');
    expect(request.snapshot_id).toBe('snapshot-golden');
  });

  it('posts the external schedule to the integration endpoint', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => jsonResponse({
      audit_id: 'audit-external',
      proposal_id: 'ev-company-presentation-001',
      verdict: 'CAUTIOUS',
    }));
    const request = buildEvCompanyScheduleRequest(mapping, { request_id: 'presentation-001' });

    const response = await evaluateEvCompanySchedule(request);

    expect(fetchMock.mock.calls[0][0]).toContain('/v1/integrations/ev-company/schedules/evaluate');
    expect(fetchMock.mock.calls[0][1]?.method).toBe('POST');
    expect(response.source_status).toBe('live EV-company API request');
    expect(response.raw_request_body.schedule_kw).toHaveLength(48);
  });
});
