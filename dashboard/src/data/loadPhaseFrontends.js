const PHASE_PAYLOAD_PATHS = {
  phase2: '/data/phase-frontends/phase2.json',
  phase3: '/data/phase-frontends/phase3.json',
  phase35: '/data/phase-frontends/phase35.json',
  phase4: '/data/phase-frontends/phase4.json',
};

export async function loadPhaseFrontendPayload(phaseKey) {
  const path = PHASE_PAYLOAD_PATHS[phaseKey];
  if (!path) {
    throw new Error(`Unknown phase frontend payload: ${phaseKey}`);
  }

  const response = await fetch(path, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Failed to load ${path}: ${response.status} ${response.statusText}`);
  }
  return response.json();
}

export function getPhaseRoute(pathname = window.location.pathname) {
  const normalized = pathname.replace(/\/+$/, '') || '/';
  if (normalized === '/front-phase2' || normalized === '/phase2') return 'phase2';
  if (normalized === '/front-phase3' || normalized === '/phase3') return 'phase3';
  if (normalized === '/front-phase35' || normalized === '/phase35' || normalized === '/front-phase3-5') return 'phase35';
  if (normalized === '/front-phase4' || normalized === '/phase4') return 'phase4';
  return null;
}
