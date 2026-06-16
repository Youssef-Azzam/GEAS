import { Database, Network, ShieldCheck, Zap } from 'lucide-react';

export const ROLE_MODE_STORAGE_KEY = 'geas_final_twin_role_mode';

export const ROLE_MODES = {
  grid_operator: {
    key: 'grid_operator',
    label: 'Grid Operator',
    shortLabel: 'Grid',
    icon: Network,
    accent: '#bdf4ff',
    defaultWorkspace: 'overview',
    defaultViewScope: 'engineering',
    description: 'Electrical health, topology, PF replay, critical assets, and advisory readiness.',
    focus: ['Voltage', 'Thermal', 'Topology'],
  },
  ev_operator: {
    key: 'ev_operator',
    label: 'EV Operator',
    shortLabel: 'EV',
    icon: Zap,
    accent: '#22c55e',
    defaultWorkspace: 'ev',
    defaultViewScope: 'evArea',
    description: 'Station inventory, connector capacity, PCC placement, station traces, and safe schedules.',
    focus: ['Stations', 'PCC trace', 'Schedule'],
  },
  admin: {
    key: 'admin',
    label: 'Admin',
    shortLabel: 'Admin',
    icon: ShieldCheck,
    accent: '#a78bfa',
    defaultWorkspace: 'overview',
    defaultViewScope: 'engineering',
    description: 'Service health, source inspection, endpoint checks, and release diagnostics.',
    focus: ['Health', 'Sources', 'Services'],
  },
  researcher: {
    key: 'researcher',
    label: 'Researcher / API Operator',
    shortLabel: 'Research',
    icon: Database,
    accent: '#60a5fa',
    defaultWorkspace: 'overview',
    defaultViewScope: 'scenario',
    description: 'Future evidence packs, API contracts, model cards, and reproducible notebooks.',
    focus: ['Coming soon'],
    disabled: true,
  },
};

export const WORKSPACE_CATALOG = {
  overview: { key: 'overview', label: 'Overview', permission: 'read:dashboard' },
  grid: { key: 'grid', label: 'Grid Drill-Down', permission: 'read:grid' },
  ev: { key: 'ev', label: 'EV Operations', permission: 'read:ev' },
  full_cycle: { key: 'full_cycle', label: 'Advisory Service', permission: 'read:ev' },
  qa: { key: 'qa', label: 'QA / Provenance', permission: 'read:qa' },
  simulation: { key: 'simulation', label: 'Simulation Jobs', permission: 'simulate' },
};

export const ROLE_WORKSPACES = {
  grid_operator: ['overview', 'grid', 'ev', 'simulation'],
  ev_operator: ['ev', 'overview', 'simulation'],
  admin: ['overview', 'grid', 'ev', 'qa', 'simulation'],
  researcher: ['overview'],
};
