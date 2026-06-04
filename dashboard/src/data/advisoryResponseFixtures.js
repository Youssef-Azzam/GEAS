const HORIZON = 48;

function series(factory) {
  return Array.from({ length: HORIZON }, (_, step) => Number(factory(step).toFixed(4)));
}

function schedule(kind) {
  return series((step) => {
    if (kind === 'OK') return step >= 5 && step <= 17 ? 5.5 : 1.5;
    if (kind === 'CAUTIOUS') return step >= 16 && step <= 24 ? 26 : 5;
    if (kind === 'OOD') return step >= 14 && step <= 31 ? 118 : 18;
    return step >= 15 && step <= 27 ? 70 : 8;
  });
}

function makeResponse(kind) {
  const load = schedule(kind);
  const verdict = kind === 'OOD' ? 'REJECT' : kind;
  const status = kind === 'OK' ? 'checkpoint_accepted' : kind === 'CAUTIOUS' ? 'checkpoint_unaccepted' : 'mock';
  const stress = series((step) => {
    const base = kind === 'OK' ? 0.18 : kind === 'CAUTIOUS' ? 0.46 : kind === 'OOD' ? 0.92 : 0.78;
    const wave = Math.sin(step / 5) * 0.04;
    const loadBoost = load[step] / (kind === 'OOD' ? 110 : kind === 'REJECT' ? 135 : 180);
    return Math.min(1, base + wave + loadBoost);
  });
  const rejectLike = kind === 'REJECT' || kind === 'OOD';
  const vMin = series((step) => Math.max(0.86, 1.01 - stress[step] * (rejectLike ? 0.118 : 0.06)));
  const edge = series((step) => 28 + stress[step] * (kind === 'OOD' ? 124 : rejectLike ? 104 : 72));
  const trafo = series((step) => 24 + stress[step] * (kind === 'OOD' ? 132 : rejectLike ? 112 : 76));
  const cap = series((step) => (kind === 'OK' ? load[step] : Math.max(load[step] * (rejectLike ? 0.42 : 0.72), 12)));
  const originalKwh = Number((load.reduce((total, value) => total + value, 0) * 0.5).toFixed(4));
  const curtailed = kind === 'OOD' ? 88.5 : kind === 'REJECT' ? 31.4 : 0;
  const deferred = kind === 'OK' ? 0 : kind === 'CAUTIOUS' ? 24 : kind === 'OOD' ? 58.8 : 37.6;
  const served = Number(Math.max(originalKwh - deferred - curtailed, 0).toFixed(4));
  const reasonCodes = {
    OK: ['policy_all_gates_passed'],
    CAUTIOUS: ['model_not_accepted_blocks_ok', 'high_uncertainty'],
    REJECT: ['predicted_voltage_violation', 'predicted_thermal_violation', 'physics_gate_failed'],
    OOD: ['out_of_distribution', 'ev_kw_above_training_support', 'physics_gate_failed'],
  }[kind];
  return {
    schema_version: 'grid_ev_advisory.v1',
    proposal_id: `saved-${kind.toLowerCase()}-proposal`,
    audit_id: `audit-saved-${kind.toLowerCase()}`,
    fixture_kind: kind,
    verdict,
    model_status: status,
    reason_codes: reasonCodes,
    submitted_schedule_kw: load,
    predictions: {
      v_min_pu: vMin,
      v_max_pu: series((step) => Math.min(1.045, vMin[step] + 0.045)),
      worst_edge_loading_percent: edge,
      worst_trafo_loading_percent: trafo,
      stress_score: stress,
      binding_node_ids_by_time: Array.from({ length: HORIZON }, (_, step) => (vMin[step] < 0.955 ? ['node-ev-1'] : [])),
      binding_edge_ids_by_time: Array.from({ length: HORIZON }, (_, step) => (Math.max(edge[step], trafo[step]) > 90 ? ['edge-load-ev'] : [])),
    },
    gates: {
      uq: {
        name: 'uq',
        status: kind === 'OK' ? 'pass' : 'warn',
        reason_codes: kind === 'OK' ? [] : ['high_uncertainty'],
        score: kind === 'OK' ? 0.018 : 0.056,
        details: {},
      },
      ood: {
        name: 'ood',
        status: kind === 'OOD' ? 'fail' : kind === 'REJECT' ? 'warn' : 'pass',
        reason_codes: kind === 'OOD' ? ['out_of_distribution', 'ev_kw_above_training_support'] : kind === 'REJECT' ? ['ev_kw_above_training_support'] : [],
        score: Math.max(...load),
        details: {},
      },
      physics: {
        name: 'physics',
        status: rejectLike ? 'fail' : 'pass',
        reason_codes: rejectLike ? ['predicted_voltage_violation', 'predicted_thermal_violation'] : [],
        details: {},
      },
      policy: {
        name: 'policy',
        status: kind === 'OK' ? 'pass' : kind === 'CAUTIOUS' ? 'warn' : 'fail',
        reason_codes: reasonCodes,
        details: {},
      },
    },
    counter_offer: {
      recommended_max_ev_kw_by_time: cap,
      shift_suggestions: kind === 'OK'
        ? []
        : [
            {
              from_step: rejectLike ? 18 : 19,
              to_step: rejectLike ? 4 : 7,
              shifted_kw: kind === 'OOD' ? 58 : kind === 'REJECT' ? 28 : 12,
              shifted_kwh: kind === 'OOD' ? 29 : kind === 'REJECT' ? 14 : 6,
              reason_codes: ['move_away_from_stressed_step'],
            },
          ],
      original_kwh: originalKwh,
      served_kwh: served,
      deferred_kwh: deferred,
      curtailed_kwh: curtailed,
      served_fraction: Number(((served + deferred) / Math.max(originalKwh, 1)).toFixed(4)),
      binding_constraints: kind === 'OK' ? [] : kind === 'CAUTIOUS' ? ['model_confidence'] : kind === 'OOD' ? ['training_support_limit', 'voltage_lower_bound', 'transformer_thermal_limit'] : ['voltage_lower_bound', 'transformer_thermal_limit'],
      energy_conservation_passed: true,
      gate_agreement: kind === 'OK',
      requires_reevaluation: kind !== 'OK',
      counter_offer_status: kind === 'OK' ? 'not_needed' : 'rule_based',
      reason_codes: kind === 'OK' ? [] : ['counter_offer_requires_reevaluation'],
    },
    provenance: {
      schema_version: 'grid_ev_advisory.v1',
      model_id: kind === 'OK' ? 'accepted_temporal_fixture_v1' : kind === 'OOD' ? 'ood_safety_fixture_v1' : 'runtime_surrogate_fixture_v1',
      model_status: status,
      data_manifest_id: 'demo_fixture_snapshot_v1',
      feature_schema_hash: 'advisoryfixture01',
      snapshot_id: 'demo-snapshot-48',
      adapter_kind: kind === 'OK' ? 'temporal_checkpoint' : 'mock',
      calibration_version: kind === 'OK' ? 'split_conformal_demo_v1' : 'none',
    },
    created_at: '2026-06-06T00:00:00Z',
    latency_ms: kind === 'OK' ? 18.4 : kind === 'CAUTIOUS' ? 22.1 : 26.8,
  };
}

export const ADVISORY_RESPONSE_FIXTURES = ['OK', 'CAUTIOUS', 'REJECT', 'OOD'].map(makeResponse);
