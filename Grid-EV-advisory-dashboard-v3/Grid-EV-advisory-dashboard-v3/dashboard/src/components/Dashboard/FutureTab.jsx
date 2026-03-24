import React, { useState } from 'react';
import mockSchedules from '../../data/mock_schedules.json';
import { Check, X, AlertTriangle } from 'lucide-react';

const FutureTab = ({ cluster }) => {
  // Filter proposals for this cluster
  const proposals = mockSchedules.filter(s => s.cluster_id === cluster?.cluster_id);

  // Local state for actions (mock)
  const [actions, setActions] = useState({});

  const handleAction = (id, type) => {
    setActions(prev => ({ ...prev, [id]: type }));
  };

  if (proposals.length === 0) {
    return <div style={{ color: 'var(--text-secondary)' }}>No active proposals for this cluster timeline.</div>;
  }

  const getBorderColor = (propId, verdict) => {
    if (actions[propId]) {
      return actions[propId] === 'approved' ? 'var(--color-ok)' : 'var(--color-reject)';
    }
    return 'var(--border-subtle)';
  };

  return (
    <div className="animate-fade-in">
      {proposals.map((prop, idx) => {
        const borderColor = getBorderColor(prop.proposal_id, prop.verdict);

        return (
          <div key={prop.proposal_id} style={{
            backgroundColor: 'var(--bg-card)',
            border: `1px solid ${borderColor}`,
            borderRadius: '8px',
            padding: '1rem',
            marginBottom: '1rem',
            opacity: actions[prop.proposal_id] ? 0.7 : 1,
            transition: 'all 0.3s ease'
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
              <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>Proposal #{idx + 1}</span>
              <span style={{
                fontSize: '0.75rem',
                color: prop.verdict === 'OK' ? 'var(--color-ok)' : 'var(--color-cautious)',
                border: `1px solid ${prop.verdict === 'OK' ? 'var(--color-ok)' : 'var(--color-cautious)'}`,
                padding: '2px 6px',
                borderRadius: '4px'
              }}>
                {prop.verdict}
              </span>
            </div>

            <div style={{ height: '40px', display: 'flex', alignItems: 'flex-end', gap: '2px', marginBottom: '12px', opacity: 0.5 }}>
              {/* Mini Chart Mock */}
              {prop.aggregate_power_profile.slice(0, 12).map((val, i) => (
                <div key={i} style={{
                  flex: 1,
                  height: `${val}%`,
                  background: 'var(--text-accent)',
                  borderRadius: '1px'
                }} />
              ))}
            </div>

            <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
              {prop.explanation}
            </p>

            {!actions[prop.proposal_id] ? (
              <div style={{ display: 'flex', gap: '8px' }}>
                <button
                  onClick={() => handleAction(prop.proposal_id, 'approved')}
                  style={{
                    flex: 1,
                    padding: '8px',
                    borderRadius: '4px',
                    background: 'var(--color-ok)',
                    color: '#fff',
                    display: 'flex',
                    justifyContent: 'center',
                    alignItems: 'center',
                    gap: '4px',
                    fontSize: '0.8rem'
                  }}
                >
                  <Check size={14} /> Approve
                </button>
                <button
                  onClick={() => handleAction(prop.proposal_id, 'rejected')}
                  style={{
                    flex: 1,
                    padding: '8px',
                    borderRadius: '4px',
                    background: 'transparent',
                    border: '1px solid var(--color-reject)',
                    color: 'var(--color-reject)',
                    display: 'flex',
                    justifyContent: 'center',
                    alignItems: 'center',
                    gap: '4px',
                    fontSize: '0.8rem'
                  }}
                >
                  <X size={14} /> Reject
                </button>
              </div>
            ) : (
              <div style={{
                textAlign: 'center',
                fontSize: '0.8rem',
                fontWeight: 600,
                color: actions[prop.proposal_id] === 'approved' ? 'var(--color-ok)' : 'var(--color-reject)'
              }}>
                {actions[prop.proposal_id] === 'approved' ? 'APPROVED' : 'REJECTED'}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};

export default FutureTab;
