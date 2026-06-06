import { fetchAdvisoryJson } from './advisoryApi';
import { authHeaders, getFinalTwinApiBaseUrl } from './loadFinalTwin';

async function fetchSupportJson(path) {
  const response = await fetch(`${getFinalTwinApiBaseUrl()}${path}`, {
    headers: {
      Accept: 'application/json',
      ...authHeaders(),
    },
  });
  const contentType = response.headers.get('content-type') || '';
  const payload = contentType.includes('application/json') ? await response.json() : await response.text();
  if (!response.ok) {
    const error = new Error(payload?.error || payload?.message || response.statusText || 'opf_overlay_api_error');
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

export async function loadScenarioOpfOverlay(regionKey, scenarioId) {
  if (!regionKey || !scenarioId) return null;
  return fetchSupportJson(
    `/api/pf-surrogate/areas/${encodeURIComponent(regionKey)}/scenarios/${encodeURIComponent(scenarioId)}/opf-overlay`,
  );
}

export async function submitFallbackJob(proposal) {
  return fetchAdvisoryJson('/v1/fallback/jobs', {
    method: 'POST',
    body: JSON.stringify(proposal),
  });
}

export async function loadFallbackJob(jobId) {
  if (!jobId) return null;
  return fetchAdvisoryJson(`/v1/fallback/jobs/${encodeURIComponent(jobId)}`);
}

export async function cancelFallbackJob(jobId) {
  if (!jobId) return null;
  return fetchAdvisoryJson(`/v1/fallback/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
}

export function fallbackJobTerminal(job) {
  return ['complete', 'failed', 'cancelled'].includes(String(job?.state || '').toLowerCase());
}

export function fallbackSourceLabel({ overlay, fallbackJob } = {}) {
  const state = String(fallbackJob?.state || '').toLowerCase();
  if (state === 'complete') return 'Validated OPF/AC-PF fallback';
  if (state === 'queued') return 'OPF/AC-PF fallback queued';
  if (state === 'running') return 'OPF/AC-PF fallback solving';
  if (overlay?.status === 'available') return 'OPF/AC-PF scenario evidence';
  return 'OPF/AC-PF unavailable';
}
