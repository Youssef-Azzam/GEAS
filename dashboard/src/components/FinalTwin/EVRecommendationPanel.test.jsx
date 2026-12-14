import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import EVRecommendationPanel from './EVRecommendationPanel';

describe('EVRecommendationPanel', () => {
  it('keeps RL score separate from grid advisory risk and states the ownership boundary', () => {
    const html = renderToStaticMarkup(
      <EVRecommendationPanel
        recommendation={{
          mode: 'replay',
          candidates: [{
            dashboard_station_id: 'station-1',
            rank: 1,
            rl_score: 0.82,
            grid_risk_contribution: 0.35,
            action_available: true,
            mask_reasons: [],
            advisory_verdict: 'CAUTIOUS',
          }],
        }}
      />,
    );

    expect(html).toContain('RL score');
    expect(html).toContain('Grid risk');
    expect(html).toContain('does not solve power flow');
  });

  it('labels checkpoint-backed responses as live without claiming grid physics ownership', () => {
    const html = renderToStaticMarkup(
      <EVRecommendationPanel
        recommendation={{
          mode: 'live',
          selected_station_id: '5083339',
          candidates: [{
            dashboard_station_id: '5083339',
            rank: 1,
            rl_score: 0.909013,
            grid_risk_contribution: 0.1,
            action_available: true,
            mask_reasons: [],
            advisory_verdict: 'OK',
          }],
        }}
      />,
    );

    expect(html).toContain('Live recommendation');
    expect(html).toContain('EV-side live');
    expect(html).toContain('DigitalTwin supplies grid advisory risk separately');
  });
});
