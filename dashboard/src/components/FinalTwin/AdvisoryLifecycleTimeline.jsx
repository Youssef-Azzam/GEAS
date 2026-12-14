import React from 'react';
import { CheckCircle, Clock, FileCheck, Gauge, Route, ShieldCheck } from 'lucide-react';

const STEP_ICONS = {
  complete: CheckCircle,
  active: Clock,
  pending: Gauge,
  gate: ShieldCheck,
  audit: FileCheck,
  route: Route,
};

function statusLabel(status) {
  if (status === 'complete') return 'Complete';
  if (status === 'active') return 'Active';
  if (status === 'blocked') return 'Blocked';
  return 'Pending';
}

function statusClass(status) {
  if (status === 'complete') return 'ft-timeline-step-complete';
  if (status === 'active') return 'ft-timeline-step-active';
  if (status === 'blocked') return 'ft-timeline-step-blocked';
  return 'ft-timeline-step-pending';
}

export default function AdvisoryLifecycleTimeline({ items }) {
  const resolvedItems = items || [];
  if (!resolvedItems.length) return null;

  return (
    <section className="ft-advisory-timeline rounded-2xl border border-[#60a5fa]/20 bg-[#05070d] p-4">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#93c5fd]">Advisory lifecycle</div>
          <h4 className="mt-1 text-sm font-black text-[#eaffff]">Selected station request path</h4>
        </div>
        <div className="rounded-full border border-[#60a5fa]/25 bg-[#60a5fa]/10 px-3 py-1 text-[9px] font-black uppercase tracking-[0.14em] text-[#dbeafe]">
          Runtime contract view
        </div>
      </div>
      <ol className="mt-4 grid gap-3 lg:grid-cols-5">
        {resolvedItems.map((item, index) => {
          const Icon = STEP_ICONS[item.icon] || STEP_ICONS.pending;
          return (
            <li key={item.title} className={`ft-timeline-step ${statusClass(item.status)}`}>
              <div className="flex items-start gap-3 lg:block">
                <span className="ft-timeline-node">
                  <Icon size={15} strokeWidth={2.4} aria-hidden="true" />
                </span>
                <div className="min-w-0 lg:mt-3">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[10px] font-black text-[#7dd3fc]">{String(index + 1).padStart(2, '0')}</span>
                    <span className="rounded-full border border-current/20 px-2 py-0.5 text-[8px] font-black uppercase tracking-[0.12em] opacity-80">
                      {statusLabel(item.status)}
                    </span>
                  </div>
                  <div className="mt-1 text-xs font-black text-[#eaffff]">{item.title}</div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#93a3bd]">{item.detail}</p>
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
