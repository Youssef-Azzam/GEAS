import React from 'react';

const SideNavBar = ({ activeTab, onTabSelect }) => {
  const getTabClass = (tab) => {
    return activeTab === tab
      ? "flex items-center gap-2 px-5 py-2.5 text-[#b0c6ff] border-r-2 border-[#b0c6ff] bg-[#262a31] font-medium text-xs transition-colors duration-200 ease-in-out cursor-pointer"
      : "flex items-center gap-2 px-5 py-2.5 text-[#c2c6d7] font-medium text-xs hover:bg-[#31353c] hover:text-[#dfe2eb] transition-colors duration-200 ease-in-out cursor-pointer";
  };

  return (
    <aside className="bg-slate-900 dark:bg-[#0a0e14] h-screen w-52 fixed left-0 top-0 border-r-0 flex flex-col py-5">
      <div className="px-5 mb-6 flex items-center gap-2">
        <div className="w-6 h-6 rounded bg-gradient-to-br from-[#b0c6ff] to-[#558dff] flex items-center justify-center">
          <span className="material-symbols-outlined text-[#002d6e] text-sm">bolt</span>
        </div>
        <div>
          <h1 className="text-base font-bold tracking-tighter text-[#dfe2eb]">Grid Control</h1>
          <p className="text-[9px] uppercase tracking-widest text-[#c2c6d7] opacity-60">Station 7-Delta</p>
        </div>
      </div>
      <nav className="flex-1 space-y-1">
        <div className={getTabClass('overview')} onClick={() => onTabSelect && onTabSelect('overview')}>
          <span className="material-symbols-outlined">dashboard</span>
          <span>Overview</span>
        </div>
        <div className={getTabClass('analysis')} onClick={() => onTabSelect && onTabSelect('analysis')}>
          <span className="material-symbols-outlined">analytics</span>
          <span>Analysis</span>
        </div>
        <div className={getTabClass('repair')} onClick={() => onTabSelect && onTabSelect('repair')}>
          <span className="material-symbols-outlined">build</span>
          <span>Repair</span>
        </div>
        <div className={getTabClass('audit')} onClick={() => onTabSelect && onTabSelect('audit')}>
          <span className="material-symbols-outlined">fact_check</span>
          <span>Audit</span>
        </div>
      </nav>
      <div className="mt-auto px-5 pt-5 border-t border-[#424655]/15">
        <div className="flex items-center gap-2">
          <img alt="Operator Profile" className="w-8 h-8 rounded object-cover" src="https://lh3.googleusercontent.com/aida-public/AB6AXuCY2FfR3pjbWZn-t6IO59D1u8Wf7Tc7Gl7GcaLy58zS3lnuNcIRQ-Dje-qCX6fRXyCt7nmRT7uANt9A-bDi7OZmF541tgRl-v-e4YDgAKf0iksD1jYDwzTIK306EhP1NhEtSo0lr0ZKCapSDGtv68rF043uIiyME6d6lvll9BeOAeYmJjiPQQw1h1PyZAZi8HvwNQW5-BLQSwObHf4ts8I5eJm27Zv3o_ieMwc1ihsUkax_SQLjPyMwNFg3yTNor9Y1m4XSXKlyhdpO" />
          <div className="flex flex-col">
            <span className="text-[11px] font-bold text-[#dfe2eb]">OPERATOR_09</span>
            <span className="text-[10px] text-secondary opacity-80 mono">LEVEL 4 AUTH</span>
          </div>
        </div>
      </div>
    </aside>
  );
};

export default SideNavBar;
