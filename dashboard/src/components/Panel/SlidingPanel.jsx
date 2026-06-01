import React, { useState } from 'react';
import { X, Activity, TrendingUp } from 'lucide-react';
import { VoltageChart, LoadingChart, StressChart, LoadCompositionChart } from '../Charts/TimeSeriesChart';

const SlidingPanel = ({
  isOpen,
  onClose,
  cluster,
  scenarioPayload,
  currentTimestep,
  stepMinutes = 15,
  placement = 'right-overlay',
}) => {
  const [activeTab, setActiveTab] = useState('realtime');

  if (!cluster && !isOpen) return null;
  const isLeftDocked = placement === 'left-docked';
  const isRightFixed = placement === 'right-fixed';

  const getStatusColor = (verdict) => {
    if (verdict === 'OK') return 'var(--color-ok)';
    if (verdict === 'CAUTIOUS') return 'var(--color-cautious)';
    return 'var(--color-reject)';
  };

  const getStatusBg = (verdict) => {
    if (verdict === 'OK') return 'rgba(34, 197, 94, 0.2)';
    if (verdict === 'CAUTIOUS') return 'rgba(234, 179, 8, 0.2)';
    return 'rgba(239, 68, 68, 0.2)';
  };

  const statusColor = getStatusColor(cluster?.verdict);
  const statusBg = getStatusBg(cluster?.verdict);
  const currentBackgroundKw = scenarioPayload?.timeseries?.background_kw?.[currentTimestep] ?? null;
  const currentEvKw = scenarioPayload?.timeseries?.ev_kw?.[currentTimestep] ?? null;
  const currentTotalKw = currentBackgroundKw !== null || currentEvKw !== null
    ? (currentBackgroundKw || 0) + (currentEvKw || 0)
    : null;

  return (
    <div
      className={`sliding-panel ${isOpen ? 'open' : ''}`}
      style={{
        position: isRightFixed ? 'fixed' : (isLeftDocked ? 'relative' : 'absolute'),
        top: isRightFixed ? '64px' : 0,
        right: (isLeftDocked ? 'auto' : 0),
        width: isRightFixed ? '380px' : (isLeftDocked ? '100%' : 'var(--panel-width)'),
        height: isRightFixed ? 'calc(100vh - 64px)' : '100%',
        backgroundColor: 'var(--bg-panel)',
        borderLeft: isLeftDocked ? 'none' : '1px solid var(--border-subtle)',
        borderRight: isLeftDocked ? '1px solid var(--border-subtle)' : 'none',
        transform: isLeftDocked ? 'none' : (isOpen ? 'translateX(0)' : 'translateX(100%)'),
        transition: isLeftDocked ? 'none' : 'transform 0.3s cubic-bezier(0.4, 0, 0.2, 1)',
        zIndex: isRightFixed ? 1200 : 1000,
        display: 'flex',
        flexDirection: 'column',
        boxShadow: isOpen ? (isLeftDocked ? '4px 0 15px rgba(0,0,0,0.35)' : '-4px 0 15px rgba(0,0,0,0.5)') : 'none',
        overflow: 'hidden',   // important: clip children
      }}
    >
      {/* ── STICKY HEADER (Bus ID + close) ─────────────────── */}
      <div style={{
        flexShrink: 0,             // never shrink — sticks at top
        padding: '1.5rem',
        borderBottom: '1px solid var(--border-subtle)',
        background: 'var(--bg-panel)',
        zIndex: 10,
      }}>
        {/* Top row: Bus ID label + X button */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Bus ID
            </div>
            <h2 style={{ fontSize: '1.5rem', fontWeight: 600, margin: '4px 0 8px' }}>
              {cluster?.bus_id ?? cluster?.cluster_id ?? 'Loading…'}
            </h2>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <span style={{
                padding: '4px 8px', borderRadius: '4px', fontSize: '0.75rem', fontWeight: 600,
                backgroundColor: statusBg, color: statusColor, border: `1px solid ${statusColor}`,
              }}>
                {cluster?.verdict || cluster?.tier}
              </span>
              {cluster?.stress_score != null && (
                <span style={{
                  fontSize: '0.875rem',
                  color: cluster.stress_score > 50 ? '#ef4444' : cluster.stress_score > 0 ? '#eab308' : '#22c55e',
                  display: 'flex', alignItems: 'center',
                }}>
                  Stress: {cluster.stress_score.toFixed(1)}%
                </span>
              )}
            </div>
            {cluster?.voltage && (
              <div style={{ marginTop: '8px', fontSize: '0.875rem', color: 'var(--text-secondary)' }}>
                Min Voltage: {cluster.voltage.toFixed(4)} p.u.
              </div>
            )}
          </div>

          {/* Close button always visible in sticky header */}
          <button
            onClick={onClose}
            title="Close panel"
            style={{
              background: 'none',
              border: 'none',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
              padding: '4px',
              borderRadius: '4px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            <X size={22} />
          </button>
        </div>
      </div>

      {/* ── STICKY TABS ─────────────────────────────────────── */}
      <div style={{
        flexShrink: 0,
        display: 'flex',
        borderBottom: '1px solid var(--border-subtle)',
        background: 'var(--bg-panel)',
        zIndex: 9,
      }}>
        <button
          onClick={() => setActiveTab('realtime')}
          style={{
            flex: 1, padding: '1rem',
            background: activeTab === 'realtime' ? 'var(--bg-card)' : 'transparent',
            color: activeTab === 'realtime' ? 'var(--text-accent)' : 'var(--text-secondary)',
            borderBottom: activeTab === 'realtime' ? '2px solid var(--text-accent)' : 'none',
            display: 'flex', justifyContent: 'center', gap: '8px',
            border: 'none', cursor: 'pointer',
          }}
        >
          <Activity size={18} /> Metrics
        </button>
        <button
          onClick={() => setActiveTab('charts')}
          style={{
            flex: 1, padding: '1rem',
            background: activeTab === 'charts' ? 'var(--bg-card)' : 'transparent',
            color: activeTab === 'charts' ? 'var(--text-accent)' : 'var(--text-secondary)',
            borderBottom: activeTab === 'charts' ? '2px solid var(--text-accent)' : 'none',
            display: 'flex', justifyContent: 'center', gap: '8px',
            border: 'none', cursor: 'pointer',
          }}
        >
          <TrendingUp size={18} /> Charts
        </button>
      </div>

      {/* ── SCROLLABLE CONTENT AREA ─────────────────────────── */}
      <div className="panel-scroll-hidden" style={{ flex: 1, overflowY: 'auto', padding: '1.5rem' }}>
        {activeTab === 'realtime' ? (
          <div>
            {scenarioPayload?.timeseries && (
              <div style={{ marginBottom: '16px' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginBottom: '8px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Current Timestep ({currentTimestep})
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
                  <MetricCard
                    label="V_min"
                    value={scenarioPayload.timeseries.v_min?.[currentTimestep]?.toFixed(4)}
                    unit="p.u."
                    status={
                      scenarioPayload.timeseries.v_min?.[currentTimestep] < 0.95 ? 'danger' :
                      scenarioPayload.timeseries.v_min?.[currentTimestep] < 0.97 ? 'warning' : 'ok'
                    }
                  />
                  <MetricCard
                    label="Line Loading"
                    value={scenarioPayload.timeseries.line_loading_max?.[currentTimestep]?.toFixed(1)}
                    unit="%"
                    status={
                      scenarioPayload.timeseries.line_loading_max?.[currentTimestep] >= 100 ? 'danger' :
                      scenarioPayload.timeseries.line_loading_max?.[currentTimestep] >= 90 ? 'warning' : 'ok'
                    }
                  />
                  <MetricCard
                    label="Trafo Loading"
                    value={scenarioPayload.timeseries.trafo_loading_max?.[currentTimestep]?.toFixed(1)}
                    unit="%"
                    status={
                      scenarioPayload.timeseries.trafo_loading_max?.[currentTimestep] >= 100 ? 'danger' :
                      scenarioPayload.timeseries.trafo_loading_max?.[currentTimestep] >= 90 ? 'warning' : 'ok'
                    }
                  />
                  <MetricCard
                    label="Stress"
                    value={scenarioPayload.timeseries.stress?.[currentTimestep]?.toFixed(2)}
                    unit=""
                    status={
                      scenarioPayload.timeseries.stress?.[currentTimestep] >= 5 ? 'danger' :
                      scenarioPayload.timeseries.stress?.[currentTimestep] >= 2 ? 'warning' : 'ok'
                    }
                  />
                  <MetricCard
                    label="Background"
                    value={currentBackgroundKw !== null ? (currentBackgroundKw / 1000).toFixed(3) : null}
                    unit="MW"
                    status="ok"
                  />
                  <MetricCard
                    label="EV Load"
                    value={currentEvKw !== null ? (currentEvKw / 1000).toFixed(3) : null}
                    unit="MW"
                    status={(currentEvKw || 0) > 0.001 ? 'warning' : 'ok'}
                  />
                  <MetricCard
                    label="Total Load"
                    value={currentTotalKw !== null ? (currentTotalKw / 1000).toFixed(3) : null}
                    unit="MW"
                    status={(currentEvKw || 0) > 0.001 ? 'warning' : 'ok'}
                  />
                </div>
              </div>
            )}

            <div style={{ marginTop: '16px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginBottom: '8px', textTransform: 'uppercase' }}>
                Overall Scenario Summary
              </div>
              <div style={{ fontSize: '0.875rem' }}>
                <div>Overall Tier: <strong>{scenarioPayload?.overall_tier}</strong></div>
                <div>Worst Timestep: {scenarioPayload?.worst_timestep}</div>
                <div>Stress Max: {scenarioPayload?.stress_max?.toFixed(2)}</div>
                {scenarioPayload?.worst_trafo_id != null && (
                  <div style={{ color: '#ef4444' }}>Bottleneck: Trafo {scenarioPayload.worst_trafo_id}</div>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div>
            {scenarioPayload?.timeseries ? (
              <>
                <LoadCompositionChart timeseries={scenarioPayload.timeseries} currentStep={currentTimestep} stepMinutes={stepMinutes} />
                <VoltageChart timeseries={scenarioPayload.timeseries} currentStep={currentTimestep} stepMinutes={stepMinutes} />
                <LoadingChart timeseries={scenarioPayload.timeseries} currentStep={currentTimestep} stepMinutes={stepMinutes} />
                <StressChart timeseries={scenarioPayload.timeseries} currentStep={currentTimestep} stepMinutes={stepMinutes} />
              </>
            ) : (
              <div style={{ color: 'var(--text-secondary)', textAlign: 'center', padding: '20px' }}>
                No timeseries data available
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

// Metric card
const MetricCard = ({ label, value, unit, status }) => {
  const statusColors = { ok: '#22c55e', warning: '#eab308', danger: '#ef4444' };
  return (
    <div style={{ padding: '12px', background: 'var(--bg-card)', borderRadius: '8px', border: `1px solid ${statusColors[status] || 'var(--border-subtle)'}` }}>
      <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginBottom: '4px' }}>{label}</div>
      <div style={{ fontSize: '1.25rem', fontWeight: 'bold', color: statusColors[status] || 'var(--text-primary)' }}>
        {value ?? '-'} <span style={{ fontSize: '0.75rem', fontWeight: 'normal' }}>{unit}</span>
      </div>
    </div>
  );
};

export default SlidingPanel;
