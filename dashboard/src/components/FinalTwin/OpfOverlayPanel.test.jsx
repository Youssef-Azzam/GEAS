import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import OpfOverlayPanel from './OpfOverlayPanel';

describe('OpfOverlayPanel', () => {
  it('labels validated physics and keeps network overlays disabled without node/edge artifacts', () => {
    const html = renderToStaticMarkup(
      <OpfOverlayPanel
        overlay={{
          status: 'available',
          source_kind: 'opf_ac_pf_overlay',
          capabilities: {
            terminal_schedule: true,
            constraint_timeline: true,
            node_overlay: false,
            edge_overlay: false,
          },
          schedule_timeline: [{ time_index: 0, original_ev_p_kw: 12, optimized_ev_p_kw: 10 }],
          constraint_timeline: [{ time_index: 0, post_control_v_min_pu: 0.98, post_control_max_trafo_loading_percent: 70 }],
        }}
        fallbackJob={{
          job_id: 'fallback-1',
          state: 'complete',
          duration_seconds: 4.2,
          result_audit_id: 'audit-result',
        }}
      />,
    );

    expect(html).toContain('Validated OPF/AC-PF fallback');
    expect(html).toContain('Network map overlay unavailable');
    expect(html).toContain('audit-result');
  });
});
