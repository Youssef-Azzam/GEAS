const STATUS_PRIORITY = {
  solved_pf_support_backed: 10,
  solved_pf_summary_only: 20,
  opf_proxy_control: 30,
  static_topology_only: 40,
  soft_or_proxy_pf: 50,
  unsolved_or_invalid_pf: 90,
};

const STATUS_META = {
  solved_pf_support_backed: {
    key: 'solved_pf_support_backed',
    label: 'Solved PF',
    sourceKind: 'solved PF',
    status: 'safe',
    detail: 'Valid scenario labels and detailed support PF replay are loaded for this selected scenario.',
  },
  solved_pf_summary_only: {
    key: 'solved_pf_summary_only',
    label: 'PF summary',
    sourceKind: 'scenario summary',
    status: 'info',
    detail: 'Scenario-level solved PF labels are available; detailed replay depends on the support payload.',
  },
  opf_proxy_control: {
    key: 'opf_proxy_control',
    label: 'OPF proxy',
    sourceKind: 'opf proxy',
    status: 'partial',
    detail: 'Scenario is an OPF/proxy/control case. Treat repair/control fields separately from solved PF replay.',
  },
  static_topology_only: {
    key: 'static_topology_only',
    label: 'Static only',
    sourceKind: 'static topology',
    status: 'partial',
    detail: 'Topology/map placement can be shown, but solved PF replay is not available for this scenario.',
  },
  soft_or_proxy_pf: {
    key: 'soft_or_proxy_pf',
    label: 'Proxy/partial',
    sourceKind: 'soft/proxy pf',
    status: 'partial',
    detail: 'Scenario appears to use weak, proxy, or partial PF evidence. Escalate before final advisory claims.',
  },
  unsolved_or_invalid_pf: {
    key: 'unsolved_or_invalid_pf',
    label: 'Unsolved/invalid',
    sourceKind: 'unsolved pf',
    status: 'missing',
    detail: 'PF did not converge, labels failed QA, or required physics fields are missing.',
  },
};

function flagIsFalse(value) {
  if (value === false) return true;
  const text = String(value ?? '').trim().toLowerCase();
  return ['false', '0', 'no', 'failed', 'fail', 'invalid'].includes(text);
}

function flagIsTrue(value) {
  if (value === true) return true;
  const text = String(value ?? '').trim().toLowerCase();
  return ['true', '1', 'yes', 'passed', 'pass', 'valid'].includes(text);
}

function finite(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function scenarioHasFinitePhysicsSummary(scenario) {
  return [
    scenario?.v_min_pu,
    scenario?.max_loading_percent,
    scenario?.max_line_loading_percent,
    scenario?.max_trafo_loading_percent,
    scenario?.stress_max,
    scenario?.stress_score,
  ].some((value) => finite(value) !== null);
}

export function scenarioTruthFor(scenario, options = {}) {
  const family = String(scenario?.scenario_family || scenario?.scenario_name || scenario?.scenario_id || '').toLowerCase();
  const invalidReason = String(scenario?.invalid_reason || '').trim();
  const pfInvalid = flagIsFalse(scenario?.pf_converged)
    || flagIsFalse(scenario?.label_valid_for_gnn)
    || flagIsFalse(scenario?.label_valid)
    || flagIsFalse(scenario?.qa_pass)
    || Boolean(invalidReason);
  const supportLoaded = Boolean(options.supportLoaded);
  const supportReplayLoaded = Boolean(options.supportReplayLoaded);
  const trainingBundle = Boolean(options.trainingBundle);
  const hasPhysicsSummary = scenarioHasFinitePhysicsSummary(scenario);
  const opfProxy = /(^|[_\s-])opf([_\s-]|$)|control|repair/.test(family);
  const proxyOrSoft = /proxy|soft|adapter|mock/.test(family);

  let key = 'static_topology_only';
  if (pfInvalid) key = 'unsolved_or_invalid_pf';
  else if (supportLoaded && supportReplayLoaded) key = 'solved_pf_support_backed';
  else if (opfProxy) key = 'opf_proxy_control';
  else if (flagIsTrue(scenario?.pf_converged) && (flagIsTrue(scenario?.label_valid_for_gnn) || flagIsTrue(scenario?.label_valid)) && hasPhysicsSummary && !trainingBundle) key = 'solved_pf_summary_only';
  else if (proxyOrSoft || trainingBundle) key = 'soft_or_proxy_pf';

  const meta = STATUS_META[key] || STATUS_META.static_topology_only;
  return {
    ...meta,
    priority: STATUS_PRIORITY[key] || 99,
    invalidReason,
    supportLoaded,
    supportReplayLoaded,
    hasPhysicsSummary,
  };
}

export function compareScenariosByTruth(a, b, options = {}) {
  const truthA = scenarioTruthFor(a, options);
  const truthB = scenarioTruthFor(b, options);
  return truthA.priority - truthB.priority
    || Number(b?.stress_max || b?.stress_score || 0) - Number(a?.stress_max || a?.stress_score || 0)
    || String(a?.scenario_family || '').localeCompare(String(b?.scenario_family || ''), undefined, { numeric: true, sensitivity: 'base' })
    || String(a?.scenario_id || '').localeCompare(String(b?.scenario_id || ''), undefined, { numeric: true, sensitivity: 'base' });
}

export function scenarioTruthOptionLabel(scenario, options = {}) {
  return scenarioTruthFor(scenario, options).label;
}

export function scenarioTruthStatusMeta(key) {
  return STATUS_META[key] || STATUS_META.static_topology_only;
}
