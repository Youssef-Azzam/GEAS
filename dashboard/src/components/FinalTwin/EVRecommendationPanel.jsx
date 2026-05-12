import React, { memo } from 'react';

import DataSourceChip from './DataSourceChip';

function number(value, digits = 2) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : 'n/a';
}

function EVRecommendationPanel({
  recommendation = null,
  status = '',
  error = '',
  onRefresh = null,
  onSelectStation = null,
  onEvaluateCandidate = null,
  showRaw = false,
  request = null,
}) {
  const candidates = recommendation?.candidates || [];
  const mode = recommendation?.mode || (status === 'loading' ? 'loading' : 'portable');
  const selected = candidates.find((item) => item.dashboard_station_id === recommendation?.selected_station_id)
    || candidates[0]
    || null;
  return (
    <section className="mt-4 rounded-2xl border border-[#22c55e]/25 bg-[#06170f] p-4" aria-label="EV-side recommendation">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#bbf7d0]">EV-side station recommendation</div>
          <h3 className="mt-2 text-lg font-black text-[#eaffff]">
            {mode === 'live' ? 'Live recommendation' : mode === 'replay' ? 'Replay-backed recommendation' : 'Portable context pending live integration'}
          </h3>
          <p className="mt-2 max-w-3xl text-xs leading-relaxed text-[#d7ffe5]">
            EV-side RL ranks station actions. It does not solve power flow or predict voltage; DigitalTwin supplies grid advisory risk separately.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <DataSourceChip
            kind={mode === 'live' ? 'live runtime' : mode === 'replay' ? 'scenario-derived' : 'partial'}
            label={`EV-side ${mode}`}
            detail={recommendation?.message || error || 'No live recommendation loaded.'}
          />
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              className="rounded-xl border border-[#22c55e]/35 bg-[#22c55e]/10 px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bbf7d0]"
            >
              Refresh recommendation
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="mt-3 rounded-xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-3 text-xs text-[#fde68a]">
          {error}; portable/offline context remains available.
        </div>
      )}

      {selected && (
        <div className="mt-4 grid gap-3 md:grid-cols-4">
          <div className="rounded-xl border border-[#424655]/30 bg-[#0b111a] p-3 text-xs text-[#c8d0e6]">
            <strong>Candidate:</strong> {selected.dashboard_station_id}
          </div>
          <div className="rounded-xl border border-[#424655]/30 bg-[#0b111a] p-3 text-xs text-[#c8d0e6]">
            <strong>RL score:</strong> {number(selected.rl_score)}
          </div>
          <div className="rounded-xl border border-[#424655]/30 bg-[#0b111a] p-3 text-xs text-[#c8d0e6]">
            <strong>Grid risk:</strong> {number(selected.grid_risk_contribution)}
          </div>
          <div className="rounded-xl border border-[#424655]/30 bg-[#0b111a] p-3 text-xs text-[#c8d0e6]">
            <strong>Advisory:</strong> {selected.advisory_verdict || 'not attached'}
          </div>
        </div>
      )}

      {candidates.length > 0 && (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-xs">
            <thead className="text-[10px] uppercase tracking-[0.14em] text-[#93a3bd]">
              <tr>
                <th className="py-2">Rank</th>
                <th>Station</th>
                <th>RL score</th>
                <th>Grid risk</th>
                <th>Action</th>
                <th>Mask reason</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {candidates.map((candidate) => (
                <tr key={candidate.dashboard_station_id} className="border-t border-[#424655]/20 text-[#d7ffe5]">
                  <td className="py-2">{candidate.rank}</td>
                  <td>{candidate.dashboard_station_id}</td>
                  <td>{number(candidate.rl_score)}</td>
                  <td>{number(candidate.grid_risk_contribution)}</td>
                  <td>{candidate.action_available ? 'available' : 'masked'}</td>
                  <td>{candidate.mask_reasons?.join(', ') || 'none'}</td>
                  <td className="space-x-2 text-right">
                    {onSelectStation && (
                      <button type="button" onClick={() => onSelectStation(candidate.dashboard_station_id)} className="text-[#93c5fd]">
                        Select
                      </button>
                    )}
                    {onEvaluateCandidate && (
                      <button
                        type="button"
                        disabled={!candidate.action_available}
                        onClick={() => onEvaluateCandidate(candidate.dashboard_station_id)}
                        className="text-[#bbf7d0] disabled:text-[#64748b]"
                      >
                        Advisory
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {showRaw && (
        <details className="mt-4 rounded-xl border border-[#fb7185]/25 bg-[#fb7185]/10 p-3 text-xs text-[#fecdd3]">
          <summary className="cursor-pointer font-black uppercase tracking-[0.14em]">Admin raw RL request / response</summary>
          <pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words bg-[#05070d] p-3 text-[11px]">
            {JSON.stringify({ request, response: recommendation }, null, 2)}
          </pre>
        </details>
      )}
    </section>
  );
}

export default memo(EVRecommendationPanel);
