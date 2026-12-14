import React from 'react';
import SideNavBar from './SideNavBar';
import TopNavBar from './TopNavBar';

// Always offset by the collapsed width (64px). When sidebar expands it overlays.
const SIDEBAR_OFFSET = 64;

const Layout = ({ children, activeTab, onTabSelect, healthState }) => {
  return (
    <div className="flex overflow-hidden bg-[#10141a] min-h-screen font-body dark">
      <SideNavBar activeTab={activeTab} onTabSelect={onTabSelect} />
      <main
        style={{ marginLeft: `${SIDEBAR_OFFSET}px`, width: `calc(100% - ${SIDEBAR_OFFSET}px)` }}
        className="min-h-screen flex flex-col bg-[#10141a] relative"
      >
        <TopNavBar healthState={healthState} />
        {/* Page Content — padding for the fixed TopNavBar */}
        <div className="pt-24 px-8 pb-8 flex flex-col gap-6 flex-1 h-full">
          {children}
        </div>
      </main>
    </div>
  );
};

export default Layout;
