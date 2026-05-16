import React, { memo, useMemo } from 'react';

import { fallbackSourceLabel } from '../../data/opfOverlayApi';

function number(value, digits = 1) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : 'n/a';
}

function linePoints(rows, key, width = 420, height = 100) {
  const values = rows.map((row) => Number(row?.[key])).filter(Number.isFinite);
  if (!values.length) return '';
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-9);
  return rows.map((row, index) => {
    const value = Number(row?.[key]);
    if (!Number.isFinite(value)) return null;
    const x = rows.length <= 1 ? 0 : (index / (rows.length - 1)) * width;
    const y = height - ((value - min) / span) * height;
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  }).filter(Boolean).join(' ');
}

const MiniSeries = memo(function MiniSeries({ rows, series, title }) {
  const paths = useMemo(
    () => series.map((item) => ({ ...item, points: linePoints(rows, item.key) })),
    [rows, series],
  );
  return (
    <div className="rounded-2xl border border-[#424655]/30 bg-[#0b111a] p-3">
      <div className="text-[10px] font-black uppercase tracking-[0.14em] text-[#93a3bd]">{title}</div>
      <svg viewBox="0 0 420 100" role="img" aria-label={title} className="mt-3 h-24 w-full">
        <line x1="0" y1="99" x2="420" y2="99" stroke="#334155" strokeWidth="1" />
        {paths.map((item) => (
          <polyline
            key={item.key}
            points={item.points}
            fill="none"
            stroke={item.color}
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>
      <div className="mt-2 flex flex-wrap gap-3 text-[10px] text-[#c8d0e6]">
        {series.map((item) => (
          <span key={item.key} style={{ color: item.color }}>{item.label}</span>
        ))}
      </div>
    </div>
  );
});

function OpfOverlayPanel({
  overlay = null,
  overlayStatus = '',
  fallbackJob = null,
  error = '',
  onCancel = null,
  showRaw = false,
}) {
  const fallbackResult = fallbackJob?.fallback_result || null;
  const fallbackSchedule = useMemo(() => {
    const requestedSchedule = fallbackJob?.request?.submitted_schedule || [];
    const optimizedSchedule = fallbackJob?.fallback_result?.counter_offer?.recommended_max_ev_kw_by_time || [];
    return requestedSchedule.map((row, index) => ({
      time_index: Number(row?.step ?? index),
      original_ev_p_kw: Number(row?.ev_kw ?? 0),
      optimized_ev_p_kw: Number(optimizedSchedule[index] ?? row?.ev_kw ?? 0),
    }));
  }, [fallbackJob]);
  const fallbackConstraints = useMemo(() => {
    const voltage = fallbackJob?.fallback_result?.voltage_series || [];
    const lineLoading = fallbackJob?.fallback_result?.line_loading_series || [];
    const trafoLoading = fallbackJob?.fallback_result?.trafo_loading_series || [];
    const length = Math.max(voltage.length, lineLoading.length, trafoLoading.length);
    return Array.from({ length }, (_, timeIndex) => ({
      time_index: timeIndex,
      post_control_v_min_pu: voltage[timeIndex],
      post_control_max_line_loading_percent: lineLoading[timeIndex],
      post_control_max_trafo_loading_percent: trafoLoading[timeIndex],
    }));
  }, [fallbackJob]);
  const schedule = overlay?.schedule_timeline?.length ? overlay.schedule_timeline : fallbackSchedule;
  const constraints = overlay?.constraint_timeline?.length ? overlay.constraint_timeline : fallbackConstraints;
  const sourceLabel = fallbackSourceLabel({ overlay, fallbackJob });
  const exactFallbackComplete = String(fallbackJob?.state || '').toLowerCase() === 'complete'
    && fallbackResult?.exact_proposal_match === true
    && fallbackResult?.all48_complete === true
    && fallbackResult?.ac_pf_validation_status === 'passed';
  const capabilities = overlay?.capabilities || {
    terminal_schedule: exactFallbackComplete && schedule.length === 48,
    constraint_timeline: exactFallbackComplete && constraints.length === 48,
    node_overlay: false,
    edge_overlay: false,
  };
  const networkAvailable = capabilities.node_overlay === true || capabilities.edge_overlay === true;
  const jobState = String(fallbackJob?.state || '').toLowerCase();
  const canCancel = ['queued', 'running'].includes(jobState) && typeof onCancel === 'function';
  const rawPayload = useMemo(
    () => ({ overlay, fallback_job: fallbackJob }),
    [fallbackJob, overlay],
  );

  return (
    <section className="rounded-3xl border border-[#14b8a6]/30 bg-[#0b2428]/55 p-5" aria-label="OPF AC-PF overlay">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.2em] text-[#99f6e4]">Physics fallback and overlay</div>
          <h3 className="mt-2 text-lg font-black text-[#eaffff]">{sourceLabel}</h3>
          <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#c8d0e6]">
            Schedule and constraint overlays are immutable scenario/PCC evidence. They are not per-car sessions,
            station measurements, or utility operational approval.
          </p>
        </div>
        <div className="rounded-2xl border border-[#14b8a6]/25 bg-[#071418] px-4 py-3 text-xs text-[#ccfbf1]">
          <div><strong>Overlay:</strong> {overlay?.status || overlayStatus || 'unavailable'}</div>
          <div><strong>Fallback job:</strong> {fallbackJob?.state || 'not submitted'}</div>
          <div><strong>Duration:</strong> {number(fallbackJob?.duration_seconds, 2)} s</div>
          <div><strong>Result audit:</strong> {fallbackJob?.result_audit_id || 'n/a'}</div>
        </div>
      </div>

      {error && (
        <div className="mt-4 rounded-xl border border-[#ef4444]/30 bg-[#ef4444]/10 p-3 text-xs text-[#fecaca]">
          {error}
        </div>
      )}

      {canCancel && (
        <button
          type="button"
          onClick={onCancel}
          className="mt-4 rounded-xl border border-[#f59e0b]/40 bg-[#f59e0b]/10 px-3 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#fde68a]"
        >
          Cancel fallback job
        </button>
      )}

      {(schedule.length > 0 || constraints.length > 0) && (
        <div className="mt-4 grid gap-3 xl:grid-cols-2">
          <MiniSeries
            title="Requested versus optimized EV power"
            rows={schedule}
            series={[
              { key: 'original_ev_p_kw', label: 'Requested kW', color: '#fb7185' },
              { key: 'optimized_ev_p_kw', label: 'Optimized kW', color: '#22c55e' },
            ]}
          />
          <MiniSeries
            title="Post-control voltage and loading"
            rows={constraints}
            series={[
              { key: 'post_control_v_min_pu', label: 'Minimum voltage p.u.', color: '#60a5fa' },
              { key: 'post_control_max_trafo_loading_percent', label: 'Transformer loading %', color: '#f59e0b' },
            ]}
          />
        </div>
      )}

      <div className="mt-4 grid gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Schedule overlay:</strong> {capabilities.terminal_schedule ? 'validated all48' : 'unavailable'}
        </div>
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Constraint overlay:</strong> {capabilities.constraint_timeline ? 'validated all48' : 'unavailable'}
        </div>
        <div className="rounded-xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-3 text-xs text-[#fde68a]">
          <strong>{networkAvailable ? 'Network map overlay available' : 'Network map overlay unavailable'}</strong>
          {!networkAvailable && ' — post-PF node/edge artifacts are absent; no heatmap is fabricated.'}
        </div>
      </div>

      <div className="mt-4 grid gap-3 md:grid-cols-4">
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Allowed peak:</strong> {number(fallbackResult?.allowed_kw)} kW
        </div>
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Served:</strong> {number(fallbackResult?.served_energy_kwh)} kWh
        </div>
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Deferred:</strong> {number(fallbackResult?.deferred_energy_kwh)} kWh
        </div>
        <div className="rounded-xl border border-[#424655]/30 bg-[#071418] p-3 text-xs text-[#c8d0e6]">
          <strong>Curtailed:</strong> {number(fallbackResult?.curtailed_energy_kwh)} kWh
        </div>
      </div>

      <div className="mt-4 grid gap-2 text-[10px] text-[#93a3bd] md:grid-cols-3">
        <div>Artifact: {overlay?.artifact_hash || fallbackResult?.artifact_hash || 'n/a'}</div>
        <div>Manifest: {overlay?.manifest_hash || fallbackResult?.manifest_hash || 'n/a'}</div>
        <div>Input: {fallbackResult?.input_hash || 'n/a'}</div>
      </div>

      {showRaw && (
        <details className="mt-4 rounded-2xl border border-[#fb7185]/25 bg-[#fb7185]/10 p-4 text-xs text-[#fecdd3]">
          <summary className="cursor-pointer font-black uppercase tracking-[0.14em]">Admin fallback raw detail</summary>
          <pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-xl bg-[#05070d] p-3 text-[11px]">
            {JSON.stringify(rawPayload, null, 2)}
          </pre>
        </details>
      )}
    </section>
  );
}

export default memo(OpfOverlayPanel);
