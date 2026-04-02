import React, { useState, useEffect } from 'react';
import { Activity, Zap, TrendingUp } from 'lucide-react';

const KPICard = ({ label, value, unit, icon: Icon, color }) => (
  <div style={{
    backgroundColor: 'var(--bg-card)',
    padding: '1rem',
    borderRadius: '8px',
    marginBottom: '1rem',
    border: '1px solid var(--border-subtle)'
  }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
      <span style={{ color: 'var(--text-secondary)', fontSize: '0.875rem' }}>{label}</span>
      <Icon size={16} color={color} />
    </div>
    <div style={{ fontSize: '1.5rem', fontWeight: 600 }}>
      {value} <span style={{ fontSize: '1rem', color: 'var(--text-secondary)' }}>{unit}</span>
    </div>
  </div>
);

const RealTimeTab = ({ cluster }) => {
  // Initial state based on cluster static capacity
  const [load, setLoad] = useState(cluster?.p50 || 1000);
  const [voltage, setVoltage] = useState(1.0); // Per unit
  const [loadingPct, setLoadingPct] = useState(65);
  const [timestamp, setTimestamp] = useState(new Date());

  useEffect(() => {
    const interval = setInterval(() => {
      setLoad(prev => prev + (Math.random() - 0.5) * 20); // Drift +/- 10 kW
      setVoltage(prev => Math.max(0.95, Math.min(1.05, prev + (Math.random() - 0.5) * 0.005)));
      setLoadingPct(prev => Math.max(30, Math.min(98, prev + (Math.random() - 0.5) * 2)));
      setTimestamp(new Date());
    }, 3000);

    return () => clearInterval(interval);
  }, []);

  return (
    <div className="animate-fade-in">
      <div style={{
        marginBottom: '1rem',
        fontSize: '0.75rem',
        color: 'var(--text-secondary)',
        fontFamily: 'monospace'
      }}>
        LAST UPDATED: {timestamp.toLocaleTimeString()} (SIMULATED)
      </div>

      <KPICard
        label="Aggregate EV Load"
        value={Math.round(load)}
        unit="kW"
        icon={Zap}
        color="#38bdf8"
      />

      <KPICard
        label="Avg. Voltage (pu)"
        value={voltage.toFixed(3)}
        unit="pu"
        icon={Activity}
        color={voltage < 0.96 ? '#ef4444' : '#22c55e'}
      />

      <KPICard
        label="Transformer Loading"
        value={loadingPct.toFixed(1)}
        unit="%"
        icon={TrendingUp}
        color={loadingPct > 90 ? '#ef4444' : loadingPct > 75 ? '#eab308' : '#22c55e'}
      />

      <div style={{ marginTop: '2rem', padding: '1rem', background: 'rgba(51, 65, 85, 0.5)', borderRadius: '8px' }}>
        <h4 style={{ fontSize: '0.875rem', marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>Operator Advisory</h4>
        <p style={{ fontSize: '0.875rem', lineHeight: '1.4' }}>
          {loadingPct > 85 ?
            "High loading detected. Consider scheduling adjustments or load shedding protocols." :
            "System operating within normal parameters. Capacity available for additional scheduled charging."}
        </p>
      </div>
    </div>
  );
};

export default RealTimeTab;
