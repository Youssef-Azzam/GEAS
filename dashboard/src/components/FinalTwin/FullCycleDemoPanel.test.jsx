import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import FullCycleDemoPanel from './FullCycleDemoPanel';

function mapping() {
  return {
    safe_to_evaluate: true,
    scenario_id: 'scenario-golden',
    station_id: '137778',
    snapshot_id: 'snapshot-golden',
    proposal: {
      area_id: 'area-golden',
      snapshot_id: 'snapshot-golden',
      timebase_minutes: 30,
      submitted_schedule: Array.from({ length: 48 }, (_, step) => ({
        step,
        ev_kw: step >= 30 && step <= 36 ? 22 : 4,
        station_id: '137778',
        node_id: 'node-golden',
      })),
      metadata: { scenario_id: 'scenario-golden', station_id: '137778' },
    },
  };
}

describe('FullCycleDemoPanel', () => {
  it('renders the four demo lanes and the EV/grid truth boundary', () => {
    const html = renderToStaticMarkup(
      <FullCycleDemoPanel
        selectedRegionKey="area-golden"
        selectedScenarioId="scenario-golden"
        selectedStationAsset={{ station_id: '137778', asset_id: 'asset-1', assigned_kw: 150 }}
        candidateStations={[{ station_id: '137778', asset_id: 'asset-1' }]}
        advisoryProposalMapping={mapping()}
        evsideRecommendation={{ mode: 'replay', candidates: [] }}
        evsideRecommendationStatus="replay"
        scenarioMetrics={Array.from({ length: 48 }, (_, step) => ({ step }))}
      />,
    );

    expect(html).toContain('Advisory Service Demo');
    expect(html).toContain('EV-side request lane');
    expect(html).toContain('External schedule intake lane');
    expect(html).toContain('Decision/runtime lane');
    expect(html).toContain('Comparison lane');
    expect(html).toContain('EV-side ranks stations');
    expect(html).toContain('DigitalTwin evaluates grid risk');
  });

  it('displays advisory gates, fallback state, and raw admin sections', () => {
    const html = renderToStaticMarkup(
      <FullCycleDemoPanel
        selectedRegionKey="area-golden"
        selectedScenarioId="scenario-golden"
        selectedStationAsset={{ station_id: '137778', asset_id: 'asset-1', assigned_kw: 150 }}
        candidateStations={[{ station_id: '137778', asset_id: 'asset-1' }]}
        advisoryProposalMapping={mapping()}
        advisoryResult={{
          verdict: 'CAUTIOUS',
          audit_id: 'audit-1',
          latency_ms: 188,
          execution: {
            model_source: 'edge_temporal_pfnet',
            decision_source: 'policy',
            promotion_status: 'provisional',
            fallback_status: 'queued',
          },
          gates: {
            uq: { status: 'pass', reason_codes: [] },
            ood: { status: 'pass', reason_codes: [] },
            physics: { status: 'warn', reason_codes: ['near_limit'] },
          },
          provenance: { limitations: ['provisional_surrogate_no_independent_ok'] },
        }}
        fallbackJob={{ job_id: 'fallback-1', state: 'queued' }}
        roleMode="admin"
      />,
    );

    expect(html).toContain('CAUTIOUS');
    expect(html).toContain('edge_temporal_pfnet');
    expect(html).toContain('uq gate');
    expect(html).toContain('physics gate');
    expect(html).toContain('fallback-1');
    expect(html).toContain('Full cycle orchestration state');
    expect(html).toContain('Raw EV-company schedule request');
  });

  it('labels OPF worker unavailable without running fallback automatically', () => {
    const html = renderToStaticMarkup(
      <FullCycleDemoPanel
        selectedRegionKey="area-golden"
        selectedScenarioId="scenario-golden"
        selectedStationAsset={{ station_id: '137778', asset_id: 'asset-1', assigned_kw: 150 }}
        advisoryProposalMapping={mapping()}
        opfStatus={{ ready: false, controls_enabled: false }}
      />,
    );

    expect(html).toContain('Benchmark mode');
    expect(html).toContain('OPF worker unavailable or intentionally stopped');
    expect(html).toContain('Run OPF fallback job if worker is enabled');
  });
});
