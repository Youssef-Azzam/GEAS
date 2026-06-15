import { afterEach, describe, expect, it, vi } from 'vitest';

import { loadEvsideRecommendation } from './evsideApi';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('EV-side recommendation API', () => {
  it('calls the live bridge and preserves replay truth mode', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      headers: new Headers({ 'content-type': 'application/json' }),
      json: async () => ({ mode: 'replay', candidates: [{ dashboard_station_id: 'station-1' }] }),
    }));

    const payload = await loadEvsideRecommendation({ request_id: 'request-1', candidate_stations: [] });

    expect(payload.mode).toBe('replay');
    expect(fetch).toHaveBeenCalledOnce();
  });
});
