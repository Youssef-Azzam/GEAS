import { useMemo, useState } from 'react';
import { Activity } from 'lucide-react';

import SpotlightCard from './SpotlightCard';
import { ROLE_MODES } from './roleConfig';

export default function RoleCommandBar({ roleMode, onRoleModeChange, auth }) {
  const [accessNotice, setAccessNotice] = useState('');
  const canUseMode = useMemo(() => {
    const permissions = new Set(auth?.permissions || []);
    const has = (permission) => permissions.has('*') || permissions.has(permission);
    return (modeKey) => {
      if (modeKey === 'grid_operator') return has('read:dashboard') && has('read:grid');
      if (modeKey === 'ev_operator') return has('read:ev');
      if (modeKey === 'admin') return has('read:qa') && has('read:raw');
      if (modeKey === 'researcher') return permissions.has('*') && String(auth?.role || '').toLowerCase().includes('research');
      return false;
    };
  }, [auth?.permissions, auth?.role]);

  const handleModeClick = (mode) => {
    if (mode.disabled) return;
    if (!canUseMode(mode.key)) {
      setAccessNotice(`${mode.label} requires elevated access. Sign in with an authorized operator account to continue.`);
      return;
    }
    setAccessNotice('');
    onRoleModeChange(mode.key);
  };

  return (
    <section className="mt-6 rounded-3xl border border-[#64748b]/25 bg-[#05070d]/55 p-4 shadow-[0_18px_55px_rgba(0,0,0,0.22)]">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.22em] text-[#93a3bd]">Role workspace</div>
          <h2 className="mt-1 text-lg font-black text-[#eaffff]">Choose the operating lens for this run</h2>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#93a3bd]">
            The workspace can present grid-operator, EV-operator, and restricted admin views. Public guest access stays
            inside the live demo surface.
          </p>
        </div>
        <div className="rounded-2xl border border-[#64748b]/20 bg-[#0b111a] px-4 py-3 text-xs text-[#c8d0e6]">
          <span className="font-black uppercase tracking-[0.16em] text-[#7f8aa3]">Signed in</span>
          <span className="ml-2 font-bold text-[#dffbff]">{auth?.displayName || auth?.operatorId || 'Local operator'}</span>
        </div>
      </div>
      {accessNotice ? (
        <div className="mt-4 rounded-2xl border border-[#f59e0b]/35 bg-[#f59e0b]/10 px-4 py-3 text-xs font-semibold leading-relaxed text-[#fde68a]">
          {accessNotice}
        </div>
      ) : null}
      <div className="mt-4 grid gap-3 md:grid-cols-2 2xl:grid-cols-4">
        {Object.values(ROLE_MODES).map((mode) => {
          const Icon = mode.icon || Activity;
          const active = roleMode === mode.key;
          const restricted = !mode.disabled && !canUseMode(mode.key);
          return (
            <SpotlightCard
              as="button"
              key={mode.key}
              accent={mode.accent}
              type="button"
              disabled={mode.disabled}
              onClick={() => handleModeClick(mode)}
              className={`min-h-[124px] cursor-pointer rounded-2xl border p-4 text-left transition-colors duration-200 motion-reduce:transition-none ${
                active ? 'bg-[#101722]' : 'bg-[#0b111a]/80 hover:bg-[#101722]'
              } ${mode.disabled ? 'cursor-not-allowed opacity-55 hover:bg-[#0b111a]/80' : ''} ${restricted ? 'border-[#f59e0b]/25 opacity-75' : ''}`}
              style={{ borderColor: active ? `${mode.accent}aa` : 'rgba(100,116,139,0.28)' }}
              aria-pressed={active}
            >
              <div className="flex items-start justify-between gap-3">
                <span
                  className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border"
                  style={{ borderColor: `${mode.accent}66`, color: mode.accent, backgroundColor: `${mode.accent}14` }}
                >
                  <Icon size={20} strokeWidth={2.2} aria-hidden="true" />
                </span>
                <span
                  className="rounded-full border px-3 py-1 text-[9px] font-black uppercase tracking-[0.14em]"
                  style={{ borderColor: `${mode.accent}55`, color: mode.disabled || restricted ? '#fbbf24' : mode.accent, backgroundColor: `${mode.accent}10` }}
                >
                  {mode.disabled ? 'Coming soon' : restricted ? 'Access required' : active ? 'Active' : 'Switch'}
                </span>
              </div>
              <div className="mt-4 text-sm font-black text-[#eaffff]">{mode.label}</div>
              <p className="mt-2 text-xs leading-relaxed text-[#93a3bd] 2xl:min-h-[38px]">{mode.description}</p>
              <div className="mt-3 flex flex-wrap gap-2">
                {mode.focus.map((item) => (
                  <span key={item} className="rounded-full border border-[#64748b]/25 bg-[#151a22] px-2.5 py-1 text-[9px] font-bold uppercase tracking-[0.12em] text-[#c8d0e6]">
                    {item}
                  </span>
                ))}
              </div>
            </SpotlightCard>
          );
        })}
      </div>
    </section>
  );
}
