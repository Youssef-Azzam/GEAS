import DataSourceChip from './DataSourceChip';
import { scenarioTruthFor } from './scenarioTruth';

function coverageChip(coverage) {
  if (!coverage?.status) return null;
  const sourceKind = {
    support_backed: 'support backed',
    support_partial: 'support partial',
    summary_only: 'summary only',
    opf_proxy_control: 'opf proxy',
    static_topology_only: 'static topology',
    soft_or_proxy_pf: 'soft/proxy pf',
    unsolved_or_invalid_pf: 'unsolved pf',
    ambiguous: 'requires full scenario id',
    unresolved: 'unavailable',
    index_missing: 'missing support coverage',
  }[coverage.status] || 'partial';
  const label = {
    support_backed: 'Support-backed',
    support_partial: 'Support partial',
    summary_only: 'Summary only',
    opf_proxy_control: 'OPF proxy',
    static_topology_only: 'Static only',
    soft_or_proxy_pf: 'Proxy/partial',
    unsolved_or_invalid_pf: 'Unsolved/invalid',
    ambiguous: 'Ambiguous',
    unresolved: 'Unresolved',
    index_missing: 'Coverage missing',
  }[coverage.status] || coverage.status;
  return {
    sourceKind,
    label,
    detail: coverage.message || coverage.scenario_truth_status || 'PF support coverage status.',
  };
}

export default function ScenarioTruthChip({ scenario, truth, coverage, compact = false }) {
  const coverageResolved = coverageChip(coverage);
  if (coverageResolved) {
    return (
      <DataSourceChip
        kind={coverageResolved.sourceKind}
        label={compact ? coverageResolved.label : `Scenario: ${coverageResolved.label}`}
        detail={coverageResolved.detail}
      />
    );
  }
  const resolved = truth || scenarioTruthFor(scenario);
  return (
    <DataSourceChip
      kind={resolved.sourceKind}
      label={compact ? resolved.label : `Scenario: ${resolved.label}`}
      detail={resolved.invalidReason ? `${resolved.detail} ${resolved.invalidReason}` : resolved.detail}
    />
  );
}
