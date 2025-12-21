import React from 'react';
import SideNavBar from './SideNavBar';
import TopNavBar from './TopNavBar';

const Layout = ({ children, activeTab, onTabSelect }) => {
  return (
    <div className="flex overflow-hidden bg-[#10141a] min-h-screen font-body dark">
      <SideNavBar activeTab={activeTab} onTabSelect={onTabSelect} />
      <main className="ml-64 w-[calc(100%-16rem)] min-h-screen flex flex-col bg-[#10141a] relative">
        <TopNavBar />
        {/* Page Content padding for the fixed TopNavBar */}
        <div className="pt-24 px-8 pb-8 flex flex-col gap-6 flex-1 h-full">
          {children}
        </div>
      </main>
    </div>
  );
};

export default Layout;
