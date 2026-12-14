export function sourceKindKey(kind) {
  return String(kind || 'missing').toLowerCase().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
}

export function statusPalette(status = 'info') {
  if (status === 'violation') return { border: '#ef4444', bg: '#ef44441a', text: '#fecaca' };
  if (status === 'near') return { border: '#eab308', bg: '#eab3081a', text: '#fde68a' };
  if (status === 'safe') return { border: '#22c55e', bg: '#22c55e14', text: '#bbf7d0' };
  if (status === 'fixture') return { border: '#a78bfa', bg: '#a78bfa18', text: '#ddd6fe' };
  if (status === 'partial') return { border: '#f59e0b', bg: '#f59e0b18', text: '#ffe8bd' };
  if (status === 'raw') return { border: '#fb7185', bg: '#fb718518', text: '#fecdd3' };
  if (status === 'missing') return { border: '#64748b', bg: '#64748b18', text: '#cbd5e1' };
  if (status === 'loading') return { border: '#38bdf8', bg: '#38bdf814', text: '#bae6fd' };
  if (status === 'info') return { border: '#60a5fa', bg: '#60a5fa14', text: '#dbeafe' };
  return { border: '#424655', bg: '#151a22', text: '#dfe2eb' };
}

export const STATUS_CHIP_KIND = {
  measured: { label: 'Measured', status: 'safe', detail: 'Observed field from a source system or solved payload.' },
  'scenario-derived': { label: 'Scenario-derived', status: 'info', detail: 'Derived from selected 48-step scenario/PF replay.' },
  'scenario derived': { label: 'Scenario-derived', status: 'info', detail: 'Derived from selected 48-step scenario/PF replay.' },
  'scenario summary': { label: 'Scenario summary', status: 'info', detail: 'Scenario-index summary value; not a detailed PF time series.' },
  'solved pf': { label: 'Solved PF', status: 'safe', detail: 'Backed by solved PF labels or support API replay for the selected scenario.' },
  'support backed': { label: 'Support-backed PF', status: 'safe', detail: 'Local PF support API coverage has injections, PF bus rows, and PF edge rows for this scenario.' },
  'support partial': { label: 'Partial support PF', status: 'partial', detail: 'Local PF support evidence exists, but one or more chart chunk groups are incomplete.' },
  'summary only': { label: 'Summary only', status: 'info', detail: 'Scenario summary labels exist, but detailed local PF chunks are not available.' },
  'opf proxy': { label: 'OPF proxy', status: 'partial', detail: 'OPF/proxy/control scenario. Treat repair/control fields separately from solved PF replay.' },
  'soft/proxy pf': { label: 'Soft/proxy PF', status: 'partial', detail: 'Weak, proxy, or partial PF evidence; not final solved PF truth without escalation.' },
  'unsolved pf': { label: 'Unsolved PF', status: 'missing', detail: 'PF did not converge, labels failed QA, or required physics outputs are missing.' },
  'static topology': { label: 'Static topology', status: 'partial', detail: 'Topology/map placement is available; solved voltage/loading timelines require PF support data.' },
  'training diversity': { label: 'Training diversity', status: 'partial', detail: 'Empirical-balanced scenario diversity bundle; do not treat as solved dashboard PF truth.' },
  'support api': { label: 'Support API', status: 'safe', detail: 'Loaded from the local PF surrogate dashboard support API.' },
  synthetic: { label: 'Synthetic', status: 'fixture', detail: 'Representative/generated project data, not a utility operational feed.' },
  observed: { label: 'Observed', status: 'safe', detail: 'Observed/source-led input.' },
  'model-predicted': { label: 'Model-predicted', status: 'info', detail: 'Produced by a model or surrogate.' },
  'model predicted': { label: 'Model-predicted', status: 'info', detail: 'Produced by a model or surrogate.' },
  advisory: { label: 'Advisory', status: 'fixture', detail: 'Returned by the advisory contract/API.' },
  'live advisory': { label: 'Live advisory', status: 'safe', detail: 'Evaluated by the advisory API for the selected request.' },
  'provisional surrogate': { label: 'Provisional PF surrogate', status: 'partial', detail: 'Live checkpoint inference is provisional and cannot independently return confident OK.' },
  'persisted live result': { label: 'Persisted live result', status: 'safe', detail: 'Newest exact station/scenario advisory result restored from durable audit storage.' },
  'physics fallback': { label: 'Physics fallback', status: 'partial', detail: 'Legacy fallback label. A validated exact proposal-hash result is required for a station-level physics decision.' },
  'opf/ac-pf scenario evidence': { label: 'OPF/AC-PF scenario evidence', status: 'info', detail: 'Validated scenario-level schedule and constraint evidence; it is not a station-level fallback decision.' },
  'opf/ac-pf fallback queued': { label: 'OPF/AC-PF fallback queued', status: 'near', detail: 'The exact proposal hash is queued for the dedicated physics worker.' },
  'opf/ac-pf fallback solving': { label: 'OPF/AC-PF fallback solving', status: 'near', detail: 'The worker is solving the all48 OPF and validating nonlinear AC-PF.' },
  'validated opf/ac-pf fallback': { label: 'Validated OPF/AC-PF fallback', status: 'safe', detail: 'Exact proposal-hash all48 solve passed nonlinear AC-PF, constraints, and energy accounting.' },
  'evside live': { label: 'EV-side live', status: 'safe', detail: 'Live EV-side station ranking. Grid physics remains owned by DigitalTwin.' },
  'evside replay': { label: 'EV-side replay', status: 'info', detail: 'Replay-backed EV-side station ranking with separate DigitalTwin risk context.' },
  'evside portable': { label: 'EV-side portable', status: 'partial', detail: 'Portable/offline context is available while live EV-side inference is unavailable.' },
  fixture: { label: 'Fixture', status: 'fixture', detail: 'Demo fixture or saved example, not a station-specific verdict.' },
  missing: { label: 'Missing', status: 'missing', detail: 'Expected source is not currently available.' },
  unavailable: { label: 'Unavailable', status: 'missing', detail: 'Required source is unavailable in the active bundle/API state.' },
  'not modeled': { label: 'Not modeled', status: 'missing', detail: 'Not represented in this data model.' },
  'not loaded': { label: 'Not loaded', status: 'loading', detail: 'Waiting for a selected source or endpoint.' },
  partial: { label: 'Partial', status: 'partial', detail: 'Useful context exists, but not a complete source record.' },
  'raw/debug': { label: 'Raw/debug', status: 'raw', detail: 'Admin-only raw/source inspection.' },
  'raw debug': { label: 'Raw/debug', status: 'raw', detail: 'Admin-only raw/source inspection.' },
  'station/pcc trace': { label: 'Station/PCC trace', status: 'partial', detail: 'Scenario trace evidence only; not a real station session ledger.' },
  'station pcc trace': { label: 'Station/PCC trace', status: 'partial', detail: 'Scenario trace evidence only; not a real station session ledger.' },
  'area ev trace': { label: 'Area EV trace', status: 'partial', detail: 'Area-level EV replay fallback; not station-specific session evidence.' },
  'missing support api': { label: 'Missing support API', status: 'missing', detail: 'Start the support API or choose a static-only view.' },
  'missing support coverage': { label: 'Missing coverage', status: 'missing', detail: 'PF support coverage index is unavailable; run the coverage builder.' },
  'requires full scenario id': { label: 'Needs full scenario_id', status: 'partial', detail: 'Short scenario family must resolve to a full scenario_id before PF payloads load.' },
  'requires station session timeline': { label: 'Needs session ledger', status: 'missing', detail: 'This view requires station_session_timeline.parquet; no fake session rows are shown.' },
  'valid proposal': { label: 'Valid proposal', status: 'safe', detail: 'Selected station/scenario can be mapped to the advisory ProposalRequest contract.' },
  'missing snapshot': { label: 'Missing snapshot', status: 'missing', detail: 'Advisory runtime snapshot_id/sequence_id is not available for this selected scenario.' },
  'missing station trace': { label: 'Missing station trace', status: 'missing', detail: 'A 48-step station/PCC trace is required before live advisory evaluation.' },
  'missing scenario id': { label: 'Missing scenario_id', status: 'missing', detail: 'A full scenario_id is required before live advisory evaluation.' },
  'support api unavailable': { label: 'Support API unavailable', status: 'missing', detail: 'The selected-station mapper needs the PF support payload or station trace endpoint.' },
  'fixture only': { label: 'Fixture only', status: 'fixture', detail: 'Only demo fixture requests are available for this context.' },
  'mock model': { label: 'Mock model', status: 'partial', detail: 'Live advisory API contract returned a mock/model-adapter response; not operational approval.' },
  'live runtime': { label: 'Live runtime', status: 'safe', detail: 'Returned by the running advisory service for the selected station/scenario request.' },
};

export function statusChipMeta(kind) {
  const key = sourceKindKey(kind);
  return STATUS_CHIP_KIND[key] || STATUS_CHIP_KIND[String(kind || '').toLowerCase()] || STATUS_CHIP_KIND.missing;
}
