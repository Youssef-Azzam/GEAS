import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  cancelFallbackJob,
  loadFallbackJob,
  loadScenarioOpfOverlay,
  submitFallbackJob,
} from './opfOverlayApi';

afterEach(() => {
  vi.restoreAllMocks();
});

function jsonResponse(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 || status === 202 ? 'OK' : 'Error',
    headers: { get: () => 'application/json' },
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  };
}

describe('OPF overlay and fallback APIs', () => {
  it('loads an encoded selected-scenario overlay', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ status: 'available' }));

    const payload = await loadScenarioOpfOverlay('area/a', 'scenario::1');

    expect(payload.status).toBe('available');
    expect(fetchMock.mock.calls[0][0]).toContain('/areas/area%2Fa/scenarios/scenario%3A%3A1/opf-overlay');
  });

  it('submits, restores, and cancels fallback jobs', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ job_id: 'fallback-1', state: 'queued' }, 202))
      .mockResolvedValueOnce(jsonResponse({ job_id: 'fallback-1', state: 'running' }))
      .mockResolvedValueOnce(jsonResponse({ job_id: 'fallback-1', state: 'cancelled' }));

    expect((await submitFallbackJob({ proposal_id: 'proposal-1' })).state).toBe('queued');
    expect((await loadFallbackJob('fallback-1')).state).toBe('running');
    expect((await cancelFallbackJob('fallback-1')).state).toBe('cancelled');
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
