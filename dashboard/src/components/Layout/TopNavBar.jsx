import React from 'react';

const TopNavBar = ({ health }) => {
  return (
    <header className="fixed top-0 right-0 w-[calc(100%-16rem)] h-16 bg-[#10141a] flex justify-between items-center px-8 z-10 border-b border-[#424655]/15">
      <div className="flex items-center gap-6">
        <div className="flex flex-col">
          <span className="font-['Roboto_Mono'] text-xs uppercase tracking-widest text-[#bdf4ff] font-bold">Feeder ID: ALPHA-9</span>
        </div>
        <div className="h-4 w-[1px] bg-[#424655]/30"></div>
        <nav className="flex gap-6">
          <span className="font-['Roboto_Mono'] text-xs uppercase tracking-widest text-[#558dff] font-bold cursor-pointer transition-opacity">
            System Health: {health || 'Optimal'}
          </span>
        </nav>
      </div>
      <div className="flex items-center gap-4">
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
