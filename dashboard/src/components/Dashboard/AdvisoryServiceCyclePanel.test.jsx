import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import AdvisoryServiceCyclePanel, { buildOpfCandidatePreview } from './AdvisoryServiceCyclePanel';

describe('AdvisoryServiceCyclePanel', () => {
  it('renders the real request-cycle controls, affected context, and truth boundary', () => {
    const html = renderToStaticMarkup(<AdvisoryServiceCyclePanel />);

    expect(html).toContain('Grid-EV advisory workflow');
    expect(html).toContain('Grid-EV Advisory Control Center');
    expect(html).toContain('Target grid context');
    expect(html).toContain('Run advisory request');
    expect(html).toContain('Schedule repair previews');
    expect(html).toContain('Raw EV-company request JSON');
    expect(html).toContain('Raw schedule repair preview');
    expect(html).not.toContain('checkpoint 035344Z');
  });

  it('does not treat zero-only counter-offer caps as an optimized zero-kW OPF candidate', () => {
    const rows = Array.from({ length: 48 }, (_, step) => ({
      step,
      requested_kw: step >= 28 && step <= 42 ? 620 : 90,
      predicted_loading: step >= 28 && step <= 42 ? 116 : 40,
      predicted_stress: step >= 28 && step <= 42 ? 2000 : 10,
    }));
    const response = {
      verdict: 'REJECT',
      counter_offer: {
        recommended_max_ev_kw_by_time: Array(48).fill(0),
        counter_offer_status: 'unavailable',
      },
      gates: {
        ood: { status: 'fail', reason_codes: ['severe_ood'] },
        physics: { status: 'fail', reason_codes: ['predicted_thermal_violation'] },
      },
    };

    const preview = buildOpfCandidatePreview('repair_learning', rows, response);

    expect(preview.counter_offer_used_as_hard_cap).toBe(false);
    expect(preview.candidate_peak_kw).toBeGreaterThan(0);
    expect(preview.candidate_energy_kwh).toBeGreaterThan(0);
    expect(preview.candidate_energy_kwh).toBeLessThan(preview.requested_energy_kwh);
    expect(preview.counter_offer_warning).toContain('unavailable or incomplete');
  });

  it('honors every valid hard-cap step, including zero-valued steps', () => {
    const rows = Array.from({ length: 48 }, (_, step) => ({
      step,
      requested_kw: 20,
      predicted_loading: step < 36 ? 110 : 35,
      predicted_stress: step < 36 ? 150 : 0,
    }));
    const hardCap = [...Array(36).fill(0), ...Array(12).fill(5)];
    const response = {
      verdict: 'CAUTIOUS',
      counter_offer: {
        recommended_max_ev_kw_by_time: hardCap,
        counter_offer_status: 'available',
      },
      gates: { physics: { status: 'warn' } },
    };

    const preview = buildOpfCandidatePreview('repair_learning', rows, response);

    expect(preview.counter_offer_used_as_hard_cap).toBe(true);
    expect(preview.schedule_kw.slice(0, 36)).toEqual(Array(36).fill(0));
    expect(preview.schedule_kw.slice(36).every((value) => value <= 5)).toBe(true);
  });

  it('does not redistribute deferred energy above a full-horizon hard cap', () => {
    const rows = Array.from({ length: 48 }, (_, step) => ({
      step,
      requested_kw: 20,
      predicted_loading: step < 24 ? 115 : 20,
      predicted_stress: step < 24 ? 200 : 0,
    }));
    const response = {
      verdict: 'REJECT',
      counter_offer: {
        recommended_max_ev_kw_by_time: Array(48).fill(5),
        counter_offer_status: 'available',
      },
      gates: { physics: { status: 'fail' } },
    };

    const preview = buildOpfCandidatePreview('repair_learning', rows, response);

    expect(preview.counter_offer_used_as_hard_cap).toBe(true);
    expect(preview.schedule_kw.every((value) => value <= 5)).toBe(true);
  });
});
