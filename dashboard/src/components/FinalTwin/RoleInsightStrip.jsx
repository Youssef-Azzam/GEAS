import React from 'react';
import { Activity, Database, Network, ShieldCheck, Terminal, Zap } from 'lucide-react';

import SpotlightCard from './SpotlightCard';
import { ROLE_MODES } from './roleConfig';

export function RoleInsightCard({ label, value, detail, accent = '#bdf4ff', icon = Activity }) {
  const iconNode = React.createElement(icon, { size: 18, strokeWidth: 2.2, 'aria-hidden': 'true' });
  return (
    <SpotlightCard accent={accent} className="min-h-[112px] min-w-0 rounded-3xl border border-[#64748b]/25 bg-[#0b111a] p-4 shadow-[0_14px_42px_rgba(0,0,0,0.22)]">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[10px] font-black uppercase leading-tight tracking-[0.16em] text-[#7f8aa3]">{label}</div>
          <div className="mt-2 break-words text-xl font-black leading-tight sm:text-2xl" style={{ color: accent }}>{value}</div>
        </div>
        <span className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl border" style={{ borderColor: `${accent}55`, color: accent, backgroundColor: `${accent}12` }}>
          {iconNode}
        </span>
      </div>
      {detail && <p className="mt-3 text-xs leading-relaxed text-[#93a3bd]">{detail}</p>}
    </SpotlightCard>
  );
}

export default function RoleInsightStrip({
  roleMode,
  summary,
  selectedRegion,
  selectedScenario,
  metricStep,
  currentStep,
  currentActiveMw,
  currentReactiveMvar,
  opfStatus,
  scenarioLoadStatus,
  scenarioChartSourceKind,
  formatNumber,
  tierLabel,
  tierAccent,
  compactLabel,
  videoMode = false,
}) {
  const mode = ROLE_MODES[roleMode] || ROLE_MODES.grid_operator;
  const opfLabel = opfStatus?.operator_label || opfStatus?.status || 'Checking';
  const sourceKind = scenarioChartSourceKind;
  const bundleLabel = sourceKind === 'solved PF' ? 'Solved PF loaded'
    : sourceKind === 'training diversity' ? 'Training diversity'
      : sourceKind === 'missing support api' ? 'Support API needed'
        : 'Static topology';

  let cards = [
    {
      label: 'System state',
      value: tierLabel(selectedScenario?.overall_tier || summary?.readiness_tier || 'ready'),
      detail: `${selectedScenario?.scenario_family || 'Selected scenario'} at step ${Number(currentStep) + 1}`,
      accent: tierAccent(selectedScenario?.overall_tier),
      icon: Activity,
    },
    {
      label: 'Bundle truth',
      value: bundleLabel,
      detail: videoMode
        ? (sourceKind === 'solved PF' ? 'Selected scenario is support-backed for replay.' : 'Source mode is labeled for this view.')
        : sourceKind === 'solved PF'
          ? 'Selected scenario has support-backed solved PF replay.'
          : sourceKind === 'training diversity'
            ? 'Empirical-balanced is labeled as scenario diversity, not solved dashboard PF truth.'
            : 'Map/placement can render; detailed PF charts need source-backed payloads.',
      accent: sourceKind === 'solved PF' ? '#22c55e' : '#f59e0b',
      icon: Database,
    },
  ];

  if (!videoMode || opfStatus?.opf_controls_enabled) {
    cards.push({
      label: 'OPF / advisory',
      value: compactLabel(opfLabel, 24),
      detail: videoMode ? 'Advisory and overlay readiness are tracked for the selected case.' : (opfStatus?.caveat || 'OPF actions stay disabled until validated overlays exist.'),
      accent: opfStatus?.opf_controls_enabled ? '#22c55e' : '#f59e0b',
      icon: ShieldCheck,
    });
  }

  if (roleMode === 'grid_operator') {
    cards = [
      ...cards,
      {
        label: 'Voltage margin',
        value: `${formatNumber(metricStep?.min_v_pu ?? selectedScenario?.v_min_pu, 4)} p.u.`,
        detail: 'Worst selected-step or selected-scenario minimum voltage.',
        accent: '#60a5fa',
        icon: Network,
      },
      {
        label: 'Thermal loading',
        value: `${formatNumber(metricStep?.max_loading_percent ?? selectedScenario?.max_loading_percent, 1)}%`,
        detail: 'Worst cable or transformer loading in the selected scope.',
        accent: '#f59e0b',
        icon: Activity,
      },
    ];
  } else if (roleMode === 'ev_operator') {
    cards = [
      ...cards,
      {
        label: 'Public stations',
        value: formatNumber(selectedRegion?.public_station_count),
        detail: 'Station identity and connector fields use the 80%+ coverage policy.',
        accent: '#22c55e',
        icon: Zap,
      },
      {
        label: 'Current EV/PCC P',
        value: `${formatNumber(currentActiveMw * 1000, 1)} kW`,
        detail: 'Station traces may fall back to PCC or area replay when direct session rows are unavailable.',
        accent: '#bdf4ff',
        icon: Activity,
      },
    ];
  } else if (roleMode === 'admin') {
    cards = [
      ...cards,
      {
        label: 'PF support data',
        value: scenarioLoadStatus || 'idle',
        detail: videoMode ? 'Scenario payload and service state are visible for evidence review.' : 'Admin can open QA and raw data viewers when permission allows.',
        accent: scenarioLoadStatus === 'loaded' ? '#22c55e' : '#f59e0b',
        icon: Terminal,
      },
      {
        label: 'Reactive injection',
        value: `${currentReactiveMvar.toFixed(3)} Mvar`,
        detail: videoMode ? 'Reactive demand is tracked at the selected replay step.' : 'Developer console and endpoint tester are staged for the next PR.',
        accent: '#a78bfa',
        icon: ShieldCheck,
      },
    ];
  }

  return (
    <section className="rounded-3xl border border-[#64748b]/20 bg-[#05070d]/40 p-4">
      <div className="mb-4 flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.22em]" style={{ color: mode.accent }}>{mode.label}</div>
          <h2 className="mt-1 text-xl font-black text-[#eaffff]">Live operating summary</h2>
        </div>
        <div className="rounded-full border border-[#64748b]/25 bg-[#0b111a] px-4 py-2 text-xs font-bold text-[#c8d0e6]">
          {mode.shortLabel} lens hides non-role data until requested.
        </div>
      </div>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-5">
        {cards.map((card) => (
          <RoleInsightCard key={`${roleMode}-${card.label}`} {...card} />
        ))}
      </div>
    </section>
  );
}
