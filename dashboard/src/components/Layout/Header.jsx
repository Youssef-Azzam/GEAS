import React from 'react';
import { Zap, Activity } from 'lucide-react';

const Header = () => {
  return (
    <header style={{
      height: 'var(--header-height)',
      backgroundColor: 'var(--bg-panel)',
      borderBottom: '1px solid var(--border-subtle)',
      display: 'flex',
      alignItems: 'center',
      justifyPadding: '0 24px',
      padding: '0 1.5rem',
      justifyContent: 'space-between',
      color: 'var(--text-primary)'
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
        <Zap size={24} color="var(--color-cautious)" fill="var(--color-cautious)" />
        <h1 style={{ fontSize: '1.25rem', fontWeight: 600 }}>
          Grid Operator <span style={{ color: 'var(--text-secondary)', fontWeight: 400 }}>| EV Advisory Dashboard</span>
        </h1>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.875rem' }}>
          <Activity size={16} color="var(--color-ok)" />
          <span style={{ color: 'var(--color-ok)' }}>System Nominal</span>
        </div>
        <div style={{ 
          padding: '4px 12px', 
          backgroundColor: 'var(--bg-card)', 
          borderRadius: '4px',
          fontSize: '0.75rem',
          color: 'var(--text-secondary)',
          border: '1px solid var(--border-subtle)'
        }}>
          Simulated Env
        </div>
      </div>
    </header>
  );
};

export default Header;
