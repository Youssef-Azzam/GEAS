import React from 'react';

function formatBundleLabel(bundleMode, rawLabel) {
  if (bundleMode === 'simbench') return 'SimBench Legacy';
  if (bundleMode === 'smoke100') return 'V3 Smoke 100';
  if (bundleMode === 'v3') return 'Hybrid Twin';
  if (bundleMode === 'v2') return 'Legacy Twin';
  if (!rawLabel) return 'Hybrid Twin';
  return rawLabel
    .replace(/[_-]+/g, ' ')
    .replace(/\bv\d+\b/gi, '')
    .trim()
    .replace(/\b\w/g, (char) => char.toUpperCase()) || 'Hybrid Twin';
}

const TopNavBar = ({ healthState }) => {
  const label = healthState?.label || 'Nominal';
  const accent = healthState?.accent || '#22c55e';
  const depotName = healthState?.depotName || 'Fleet overview';
  const scenarioId = healthState?.scenarioId || 'No scenario selected';
  const networkId = healthState?.networkId || 'No surrogate network';
  const bundleLabel = formatBundleLabel(healthState?.bundleMode, healthState?.bundleLabel);

  return (
    <header className="fixed top-0 right-0 h-16 bg-[#10141a] flex justify-between items-center px-8 z-10 border-b border-[#424655]/15" style={{ left: '64px', width: 'calc(100% - 64px)' }}>
      <div className="flex items-center gap-6">
        <div className="flex flex-col">
          <span className="font-['Roboto_Mono'] text-xs uppercase tracking-widest text-[#bdf4ff] font-bold">
            Depot: {depotName}
          </span>
          <span className="font-['Roboto_Mono'] text-[10px] tracking-widest text-[#7f8aa3]">
            Scenario: {scenarioId} | Network: {networkId}
          </span>
        </div>
        <div className="h-4 w-[1px] bg-[#424655]/30"></div>
        <nav className="flex gap-6">
          <span className="font-['Roboto_Mono'] text-xs uppercase tracking-widest font-bold cursor-pointer transition-opacity" style={{ color: accent }}>
            System Health: {label}
          </span>
        </nav>
      </div>
      <div className="flex items-center gap-4">
        <div className="px-3 py-1 rounded border border-[#334155] bg-[#111827] text-[10px] uppercase tracking-widest text-[#94a3b8]">
          {bundleLabel}
        </div>
        <button className="text-[#c2c6d7] hover:text-[#bdf4ff] transition-opacity cursor-pointer">
          <span className="material-symbols-outlined">notifications</span>
        </button>
        <button className="text-[#c2c6d7] hover:text-[#bdf4ff] transition-opacity cursor-pointer">
          <span className="material-symbols-outlined">settings</span>
        </button>
      </div>
    </header>
  );
};

export default TopNavBar;
