import React from 'react';
import { Database, ShieldCheck, Zap } from 'lucide-react';

import SpotlightCard from './SpotlightCard';

const CARDS = [
  {
    role: 'Grid operator',
    title: 'Can this load be accepted safely?',
    body: 'The operator view starts with voltage, loading, topology, PF replay status, and source chips before any raw engineering rows.',
    accent: '#60a5fa',
    icon: ShieldCheck,
  },
  {
    role: 'EV operator',
    title: 'Which station should serve the request?',
    body: 'The EV view shows station identity, connector capacity, PCC trace evidence, advisory readiness, and RL boundary notes without claiming power-flow ownership.',
    accent: '#22c55e',
    icon: Zap,
  },
  {
    role: 'Admin / researcher',
    title: 'Can this decision be audited?',
    body: 'The admin view exposes API health, fixture labels, raw detail, request bodies, response bodies, and source-truth caveats for reproducible evidence.',
    accent: '#a78bfa',
    icon: Database,
  },
];

export default function StakeholderProofCards({ roleMode }) {
  return (
    <section className="ft-stakeholder-proof rounded-3xl border border-[#64748b]/20 bg-[#05070d]/40 p-4">
      <div className="mb-4 flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.22em] text-[#93a3bd]">Thesis demo proof points</div>
          <h2 className="mt-1 text-xl font-black text-[#eaffff]">What each audience can verify</h2>
        </div>
        <div className="rounded-full border border-[#64748b]/25 bg-[#0b111a] px-4 py-2 text-xs font-bold text-[#c8d0e6]">
          Active lens: {String(roleMode || 'grid_operator').replaceAll('_', ' ')}
        </div>
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        {CARDS.map((card) => {
          const Icon = card.icon;
          return (
            <SpotlightCard key={card.role} accent={card.accent} className="min-h-[170px] rounded-3xl border border-[#64748b]/25 bg-[#0b111a] p-4">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <div className="text-[10px] font-black uppercase tracking-[0.16em]" style={{ color: card.accent }}>{card.role}</div>
                  <h3 className="mt-2 text-base font-black leading-tight text-[#eaffff]">{card.title}</h3>
                </div>
                <span className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl border" style={{ borderColor: `${card.accent}55`, color: card.accent, backgroundColor: `${card.accent}12` }}>
                  <Icon size={20} strokeWidth={2.2} aria-hidden="true" />
                </span>
              </div>
              <p className="mt-4 text-xs leading-relaxed text-[#93a3bd]">{card.body}</p>
            </SpotlightCard>
          );
        })}
      </div>
    </section>
  );
}
