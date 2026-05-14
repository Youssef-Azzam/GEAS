import React, { memo, useEffect, useMemo, useState } from 'react';

import {
  FULL_CYCLE_TRUTH_BOUNDARY,
  advisoryTimingSummary,
  buildFullCycleScheduleRequest,
  cycleStep,
  initialCycleRecord,
  loadFullCycleCachedOverlay,
  loadFullCyclePfSimulationJob,
  replaceCycleStep,
  submitFullCycleFallbackJob,
  submitFullCyclePfSimulation,
  timedCycleStep,
} from '../../data/fullCycleDemoApi';
import { SCHEDULE_PRESETS, buildSchedulePreset } from '../../data/schedulePresets';
import DataSourceChip from './DataSourceChip';
import EVRecommendationPanel from './EVRecommendationPanel';
import OpfOverlayPanel from './OpfOverlayPanel';

const STORAGE_KEY = 'geas_full_cycle_demo_state_v1';

function number(value, digits = 2) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : 'n/a';
}

function statusClass(status) {
  const normalized = String(status || '').toLowerCase();
  if (['complete', 'pass', 'ok', 'safe'].includes(normalized)) return 'border-[#22c55e]/30 bg-[#22c55e]/10 text-[#bbf7d0]';
  if (['running', 'queued', 'loading', 'optional'].includes(normalized)) return 'border-[#38bdf8]/30 bg-[#38bdf8]/10 text-[#bae6fd]';
  if (['failed', 'reject', 'rejected', 'unavailable'].includes(normalized)) return 'border-[#ef4444]/30 bg-[#ef4444]/10 text-[#fecaca]';
  if (['not_attempted', 'pending'].includes(normalized)) return 'border-[#424655]/30 bg-[#111827] text-[#c8d0e6]';
  return 'border-[#f59e0b]/30 bg-[#f59e0b]/10 text-[#fde68a]';
}

function stationIdFor(station, mapping) {
  return station?.station_id || station?.asset_id || mapping?.station_id || mapping?.proposal?.metadata?.station_id || null;
}

function loadStoredCycle() {
  if (typeof window === 'undefined') return null;
  try {
    return JSON.parse(window.localStorage.getItem(STORAGE_KEY) || 'null');
  } catch {
    return null;
  }
}

function persistCycle(cycle) {
  if (typeof window === 'undefined' || !cycle) return;
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(cycle));
}

function StepStrip({ cycle }) {
  return (
    <div className="grid gap-2 md:grid-cols-5">
      {(cycle?.steps || []).map((step) => (
        <div key={step.name} className={`rounded-2xl border p-3 text-xs ${statusClass(step.status)}`}>
          <div className="text-[9px] font-black uppercase tracking-[0.16em] opacity-80">{step.name.replaceAll('_', ' ')}</div>
          <div className="mt-1 text-sm font-black">{step.status}</div>
          <div className="mt-1 font-mono text-[11px] opacity-85">
            {step.elapsed_ms === null || step.elapsed_ms === undefined ? 'time n/a' : `${number(step.elapsed_ms, 0)} ms`}
          </div>
          {step.message ? <div className="mt-1 text-[11px] opacity-90">{step.message}</div> : null}
        </div>
      ))}
    </div>
  );
}

function MetricCard({ label, value, detail, status = 'pending' }) {
  return (
    <div className={`rounded-2xl border p-3 text-xs ${statusClass(status)}`}>
      <div className="text-[9px] font-black uppercase tracking-[0.16em] opacity-80">{label}</div>
      <div className="mt-1 text-lg font-black">{value}</div>
      {detail ? <div className="mt-1 leading-relaxed opacity-85">{detail}</div> : null}
    </div>
  );
}

function JsonBlock({ title, payload }) {
  if (!payload) return null;
  return (
    <details className="rounded-2xl border border-[#fb7185]/25 bg-[#fb7185]/10 p-4 text-xs text-[#fecdd3]">
      <summary className="cursor-pointer font-black uppercase tracking-[0.14em]">{title}</summary>
      <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-[#fb7185]/20 bg-[#05070d] p-3 text-[11px] leading-relaxed">
        {JSON.stringify(payload, null, 2)}
      </pre>
    </details>
  );
}

function FullCycleDemoPanel({
  selectedRegionKey,
  selectedScenarioId,
  selectedScenario = null,
  selectedStationAsset = null,
  candidateStations = [],
  advisoryProposalMapping = null,
  advisoryResult = null,
  fallbackJob = null,
  fallbackJobError = '',
  opfStatus = null,
  opfOverlay = null,
  opfOverlayStatus = '',
  evsideRecommendation = null,
  evsideRecommendationRequest = null,
  evsideRecommendationStatus = '',
  evsideRecommendationError = '',
  scenarioMetrics = [],
  scenarioGlobal = null,
  currentStep = 0,
  roleMode = 'grid_operator',
  onRefreshRecommendation = null,
  onSelectRecommendedStation = null,
  onEvaluateEvCompanySchedule = null,
}) {
  const stationId = stationIdFor(selectedStationAsset, advisoryProposalMapping);
  const contextKey = `${selectedRegionKey || ''}::${selectedScenarioId || ''}::${stationId || ''}`;
  const [schedulePresetKey, setSchedulePresetKey] = useState('safe_like');
  const [cycle, setCycle] = useState(() => loadStoredCycle() || initialCycleRecord({
    scenarioId: selectedScenarioId,
    stationId,
    schedulePreset: 'safe_like',
  }));
  const [notification, setNotification] = useState('');
  const [scheduleError, setScheduleError] = useState('');
  const [lastRequest, setLastRequest] = useState(null);
  const [lastPreset, setLastPreset] = useState(null);
  const [localAdvisory, setLocalAdvisory] = useState(null);
  const [simulationJob, setSimulationJob] = useState(null);
  const [benchmarkOpen, setBenchmarkOpen] = useState(false);
  const [cachedOverlay, setCachedOverlay] = useState(null);
  const [lastRunContextKey, setLastRunContextKey] = useState(contextKey);
  const [simulationContextKey, setSimulationContextKey] = useState(contextKey);
  const [overlayContextKey, setOverlayContextKey] = useState(contextKey);

  const canEvaluate = Boolean(advisoryProposalMapping?.safe_to_evaluate && advisoryProposalMapping?.proposal);
  const currentLocalAdvisory = lastRunContextKey === contextKey ? localAdvisory : null;
  const currentLastRequest = lastRunContextKey === contextKey ? lastRequest : null;
  const currentLastPreset = lastRunContextKey === contextKey ? lastPreset : null;
  const currentSimulationJob = simulationContextKey === contextKey ? simulationJob : null;
  const currentCachedOverlay = overlayContextKey === contextKey ? cachedOverlay : null;
  const activeAdvisory = currentLocalAdvisory || advisoryResult;
  const activeOverlay = currentCachedOverlay || opfOverlay;
  const presetPreview = useMemo(() => (
    canEvaluate ? buildSchedulePreset(advisoryProposalMapping, schedulePresetKey, { station: selectedStationAsset }) : null
  ), [advisoryProposalMapping, canEvaluate, schedulePresetKey, selectedStationAsset]);
  const requestPreview = useMemo(() => {
    if (!canEvaluate) return null;
    try {
      return buildFullCycleScheduleRequest(advisoryProposalMapping, schedulePresetKey, {
        station: selectedStationAsset,
      }).request;
    } catch {
      return null;
    }
  }, [advisoryProposalMapping, canEvaluate, schedulePresetKey, selectedStationAsset]);
  const timing = advisoryTimingSummary(activeAdvisory);
  const adminMode = roleMode === 'admin';
  const activeCycle = useMemo(() => ({
    ...(cycle || initialCycleRecord({ scenarioId: selectedScenarioId, stationId, schedulePreset: schedulePresetKey })),
    scenario_id: selectedScenarioId || null,
    station_id: stationId || null,
    schedule_preset: schedulePresetKey,
  }), [cycle, schedulePresetKey, selectedScenarioId, stationId]);

  useEffect(() => {
    persistCycle(activeCycle);
  }, [activeCycle]);

  const updateStep = (step) => {
    setCycle((current) => replaceCycleStep(
      {
        ...(current || initialCycleRecord({ scenarioId: selectedScenarioId, stationId, schedulePreset: schedulePresetKey })),
        scenario_id: selectedScenarioId || null,
        station_id: stationId || null,
        schedule_preset: schedulePresetKey,
      },
      step,
    ));
  };

  const chooseSchedulePreset = (presetKey) => {
    setSchedulePresetKey(presetKey);
    setCycle((current) => ({
      ...(current || initialCycleRecord({ scenarioId: selectedScenarioId, stationId, schedulePreset: presetKey })),
      scenario_id: selectedScenarioId || null,
      station_id: stationId || null,
      schedule_preset: presetKey,
    }));
  };

  const runRecommendation = async () => {
    updateStep(cycleStep('evside_recommendation', 'running', { message: 'Requesting EV-side station ranking.' }));
    const { step, error } = await timedCycleStep('evside_recommendation', async () => {
      if (!onRefreshRecommendation) throw new Error('EV-side recommendation callback is unavailable.');
      return onRefreshRecommendation();
    });
    updateStep(step);
    setNotification(error ? 'EV-side recommendation unavailable; portable context remains visible.' : 'EV-side recommendation loaded.');
  };

  const submitSchedule = async () => {
    if (!canEvaluate) {
      setScheduleError(advisoryProposalMapping?.message || 'Select a station/scenario with a valid advisory proposal first.');
      return;
    }
    setScheduleError('');
    setNotification('EV-company schedule received.');
    setLastRunContextKey(contextKey);
    const constructionStart = performance.now();
    let built;
    try {
      built = buildFullCycleScheduleRequest(advisoryProposalMapping, schedulePresetKey, {
        station: selectedStationAsset,
        request_id: `full-cycle-${schedulePresetKey}-${Date.now()}`,
      });
    } catch (error) {
      setScheduleError(error?.message || 'Could not build EV-company schedule request.');
      updateStep(cycleStep('schedule_intake', 'failed', { message: error?.message || 'request construction failed' }));
      return;
    }
    setLastRequest(built.request);
    setLastPreset(built.preset);
    updateStep(cycleStep('schedule_intake', 'complete', {
      elapsed_ms: Math.round(performance.now() - constructionStart),
      message: `${built.preset.label}: ${number(built.preset.metrics.peak_kw, 1)} kW peak`,
    }));
    updateStep(cycleStep('advisory_runtime', 'running', { message: 'Advisory running through live EV-company schedule intake.' }));
    setNotification('Advisory running.');
    const { result, step, error } = await timedCycleStep('advisory_runtime', async () => {
      if (onEvaluateEvCompanySchedule) return onEvaluateEvCompanySchedule(built.request);
      throw new Error('EV-company schedule evaluator is unavailable.');
    });
    if (result) {
      setLocalAdvisory(result);
      setCycle((current) => ({
        ...replaceCycleStep({
          ...(current || initialCycleRecord({ scenarioId: selectedScenarioId, stationId, schedulePreset: schedulePresetKey })),
          scenario_id: selectedScenarioId || null,
          station_id: stationId || null,
          schedule_preset: schedulePresetKey,
        }, step),
        audit_id: result.audit_id || null,
        fallback_job_id: result.fallback?.job_id || null,
      }));
      setNotification(`Final verdict: ${result.verdict || 'unknown'}.`);
      if (result.fallback?.job_id) {
        updateStep(cycleStep('fallback_job', result.fallback.state || 'queued', {
          message: `Fallback job ${result.fallback.job_id}`,
        }));
      }
      return;
    }
    updateStep(step);
    setScheduleError(error?.message || 'Advisory runtime failed.');
    setNotification('Advisory failed.');
  };

  const runPfSimulation = async (runRealPf = false) => {
    const preset = currentLastPreset || presetPreview;
    updateStep(cycleStep('pf_simulation', 'running', { message: runRealPf ? 'Submitting real PF replay when supported.' : 'Submitting PF screening job.' }));
    const { result, step, error } = await timedCycleStep('pf_simulation', async () => submitFullCyclePfSimulation({
      mapping: advisoryProposalMapping,
      preset,
      regionKey: selectedRegionKey,
      scenarioId: selectedScenarioId,
      station: selectedStationAsset,
      runRealPf,
    }));
    updateStep(step);
    if (result?.job) {
      setSimulationJob(result.job);
      setSimulationContextKey(contextKey);
      setNotification(`PF simulation job ${result.job.job_id} submitted.`);
    } else {
      setScheduleError(error?.message || 'PF simulation job could not be submitted.');
    }
  };

  const refreshSimulationJob = async () => {
    if (!currentSimulationJob?.job_id) return;
    const job = await loadFullCyclePfSimulationJob(currentSimulationJob.job_id);
    setSimulationJob(job);
    setSimulationContextKey(contextKey);
  };

  const runFallbackJob = async () => {
    updateStep(cycleStep('fallback_job', 'running', { message: 'Submitting explicit OPF/AC-PF fallback job.' }));
    const { result, step, error } = await timedCycleStep('fallback_job', async () => submitFullCycleFallbackJob(advisoryProposalMapping));
    updateStep(result?.state ? { ...step, status: result.state, message: `Fallback job ${result.job_id}` } : step);
    if (result?.job_id) {
      setCycle((current) => ({
        ...replaceCycleStep({
          ...(current || initialCycleRecord({ scenarioId: selectedScenarioId, stationId, schedulePreset: schedulePresetKey })),
          scenario_id: selectedScenarioId || null,
          station_id: stationId || null,
          schedule_preset: schedulePresetKey,
        }, { ...step, status: result.state }),
        fallback_job_id: result.job_id,
      }));
      setNotification(`OPF/AC-PF fallback job ${result.job_id} submitted.`);
    } else {
      setScheduleError(error?.message || 'Fallback job could not be submitted.');
    }
  };

  const loadCachedOverlay = async () => {
    const { result, step, error } = await timedCycleStep('cached_opf_overlay', async () => loadFullCycleCachedOverlay(selectedRegionKey, selectedScenarioId));
    if (result) {
      setCachedOverlay(result);
      setOverlayContextKey(contextKey);
      updateStep(step);
      setNotification(result.safe_for_dashboard_overlay ? 'Cached OPF overlay loaded.' : 'Cached OPF overlay unavailable for this scenario.');
    } else {
      updateStep(step);
      setScheduleError(error?.message || 'Cached overlay could not be loaded.');
    }
  };

  const fallbackState = fallbackJob?.state || activeAdvisory?.fallback?.state || timing.fallback_status || 'not_attempted';
  const opfWorkerReady = opfStatus?.ready === true || opfStatus?.controls_enabled === true || opfStatus?.opf_controls_enabled === true;
  const advisoryLimitations = [
    ...(activeAdvisory?.provenance?.limitations || []),
    ...(activeAdvisory?.reason_codes || []),
  ];
  const validExactFallback = Boolean(
    fallbackJob?.state === 'complete'
      && fallbackJob?.fallback_result?.exact_proposal_match
      && fallbackJob?.fallback_result?.all48_complete
      && String(fallbackJob?.fallback_result?.ac_pf_validation_status || '').toLowerCase().includes('complete')
      && fallbackJob?.fallback_result?.energy_conservation_passed,
  );

  return (
    <section className="rounded-3xl border border-[#38bdf8]/25 bg-[#0b1220] p-5 text-[#eaffff]" aria-label="Advisory Service Full Cycle Demo">
      <div className="flex flex-col gap-4 xl:flex-row xl:items-start xl:justify-between">
        <div>
          <div className="text-[10px] font-black uppercase tracking-[0.22em] text-[#bae6fd]">Advisory Service Demo</div>
          <h2 className="mt-2 text-2xl font-black">EV request -&gt; grid advisory -&gt; gated physics evidence</h2>
          <p className="mt-2 max-w-4xl text-xs leading-relaxed text-[#c8d0e6]">
            Presentation-grade orchestrator using existing APIs. OPF/AC-PF exact fallback is explicit and remains off unless requested.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <DataSourceChip kind="live runtime" label="Presentation orchestration" detail={FULL_CYCLE_TRUTH_BOUNDARY} />
          <DataSourceChip kind={canEvaluate ? 'live advisory' : 'missing'} label="Proposal mapper" detail={canEvaluate ? 'Selected station/scenario can become a 48-step schedule request.' : advisoryProposalMapping?.message || 'Select a valid EV station.'} />
        </div>
      </div>

      <div className="mt-5">
        <StepStrip cycle={activeCycle} />
      </div>

      {notification ? (
        <div className="mt-4 rounded-2xl border border-[#22c55e]/25 bg-[#22c55e]/10 p-3 text-xs font-bold text-[#bbf7d0]">
          {notification}
        </div>
      ) : null}
      {scheduleError ? (
        <div className="mt-4 rounded-2xl border border-[#ef4444]/30 bg-[#ef4444]/10 p-3 text-xs font-bold text-[#fecaca]">
          {scheduleError}
        </div>
      ) : null}

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <section className="rounded-3xl border border-[#22c55e]/20 bg-[#06170f] p-4">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#bbf7d0]">1. EV-side request lane</div>
              <p className="mt-2 text-xs leading-relaxed text-[#d7ffe5]">
                EV-side ranks stations; DigitalTwin evaluates grid risk. DigitalTwin owns PF/OPF and grid advisory truth.
              </p>
            </div>
            <button
              type="button"
              onClick={runRecommendation}
              className="rounded-xl border border-[#22c55e]/35 bg-[#22c55e]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bbf7d0]"
            >
              Get EV-side recommendation
            </button>
          </div>
          <EVRecommendationPanel
            recommendation={evsideRecommendation}
            status={evsideRecommendationStatus}
            error={evsideRecommendationError}
            request={evsideRecommendationRequest}
            showRaw={adminMode}
            onRefresh={onRefreshRecommendation}
            onSelectStation={onSelectRecommendedStation}
          />
          <div className="mt-3 grid gap-2 md:grid-cols-3">
            <MetricCard label="RL mode" value={evsideRecommendation?.mode || evsideRecommendationStatus || 'not loaded'} status={evsideRecommendation?.mode === 'live' ? 'complete' : 'optional'} />
            <MetricCard label="Candidate stations" value={number(candidateStations.length, 0)} detail="Dashboard station assets sent as action candidates." status="optional" />
            <MetricCard label="Selected station" value={stationId || 'n/a'} status={stationId ? 'complete' : 'pending'} />
            <MetricCard label="Selected time step" value={Number.isFinite(Number(currentStep)) ? String(Number(currentStep) + 1) : 'n/a'} detail="1-based dashboard time index." status="optional" />
          </div>
        </section>

        <section className="rounded-3xl border border-[#38bdf8]/20 bg-[#071523] p-4">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#bae6fd]">2. External schedule intake lane</div>
              <p className="mt-2 text-xs leading-relaxed text-[#dbeafe]">
                Build and submit a compact 48-step EV-company JSON request to the live advisory API.
              </p>
            </div>
            <button
              type="button"
              onClick={submitSchedule}
              disabled={!canEvaluate}
              className="rounded-xl border border-[#38bdf8]/35 bg-[#38bdf8]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bae6fd] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Send schedule request
            </button>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            {Object.values(SCHEDULE_PRESETS).map((preset) => (
              <button
                key={preset.key}
                type="button"
                onClick={() => chooseSchedulePreset(preset.key)}
                className={`rounded-xl border px-3 py-2 text-[10px] font-black uppercase tracking-[0.12em] ${schedulePresetKey === preset.key ? 'border-[#38bdf8]/60 bg-[#38bdf8]/20 text-[#e0f2fe]' : 'border-[#424655]/35 bg-[#111827] text-[#93a3bd]'}`}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <div className="mt-4 grid gap-2 md:grid-cols-3">
            <MetricCard label="Original peak" value={`${number(presetPreview?.original_peak_kw, 1)} kW`} detail={presetPreview?.source} status={presetPreview ? 'complete' : 'pending'} />
            <MetricCard label="Requested peak" value={`${number(presetPreview?.metrics?.peak_kw, 1)} kW`} detail={presetPreview?.label} status={presetPreview ? 'complete' : 'pending'} />
            <MetricCard label="Requested energy" value={`${number(presetPreview?.metrics?.requested_energy_kwh, 1)} kWh`} detail={`${presetPreview?.metrics?.nonzero_steps || 0} nonzero steps`} status={presetPreview ? 'complete' : 'pending'} />
          </div>
          <details className="mt-4 rounded-2xl border border-[#38bdf8]/20 bg-[#05070d] p-3 text-xs text-[#dbeafe]">
            <summary className="cursor-pointer font-black uppercase tracking-[0.14em]">Generated 48-step request preview</summary>
            <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words text-[11px]">
              {requestPreview ? JSON.stringify(requestPreview, null, 2) : advisoryProposalMapping?.message || 'No request available.'}
            </pre>
          </details>
        </section>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1fr)_420px]">
        <section className="rounded-3xl border border-[#a78bfa]/20 bg-[#120b22] p-4">
          <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#ddd6fe]">3. Decision/runtime lane</div>
          <div className="mt-4 grid gap-2 md:grid-cols-4">
            <MetricCard label="Verdict" value={activeAdvisory?.verdict || 'not run'} status={activeAdvisory?.verdict || 'pending'} />
            <MetricCard label="Model source" value={timing.model_source || 'n/a'} detail={timing.promotion_status ? `promotion ${timing.promotion_status}` : ''} status={timing.model_source ? 'complete' : 'pending'} />
            <MetricCard label="Decision source" value={timing.decision_source || 'n/a'} status={timing.decision_source ? 'complete' : 'pending'} />
            <MetricCard label="Audit ID" value={activeAdvisory?.audit_id || 'n/a'} status={activeAdvisory?.audit_id ? 'complete' : 'pending'} />
            <MetricCard label="Advisory latency" value={activeAdvisory?.latency_ms === undefined ? 'n/a' : `${number(activeAdvisory.latency_ms, 0)} ms`} status={activeAdvisory?.latency_ms !== undefined ? 'complete' : 'pending'} />
            <MetricCard label="Fallback state" value={fallbackState} status={fallbackState} />
            <MetricCard label="Fixture status" value={activeAdvisory?.execution?.fixture_status || activeAdvisory?.provenance?.fixture_status || 'live'} status="optional" />
            <MetricCard label="Exact fallback" value={validExactFallback ? 'validated' : 'not proven'} detail="Requires exact proposal match, all48 solve, AC-PF validation, and energy accounting." status={validExactFallback ? 'complete' : 'pending'} />
          </div>
          <div className="mt-4 grid gap-2 md:grid-cols-3">
            {['uq', 'ood', 'support', 'physics'].map((gateName) => {
              const gate = activeAdvisory?.gates?.[gateName];
              return (
                <MetricCard
                  key={gateName}
                  label={`${gateName} gate`}
                  value={gate?.status || 'n/a'}
                  detail={(gate?.reason_codes || []).join(', ') || 'No gate detail returned yet.'}
                  status={gate?.status || 'pending'}
                />
              );
            })}
          </div>
          {advisoryLimitations.length ? (
            <div className="mt-4 rounded-2xl border border-[#f59e0b]/25 bg-[#f59e0b]/10 p-3 text-xs leading-relaxed text-[#fde68a]">
              <div className="font-black uppercase tracking-[0.14em]">Promotion / decision limitations</div>
              <div className="mt-2">{advisoryLimitations.slice(0, 8).join(', ')}</div>
            </div>
          ) : null}
        </section>

        <section className="rounded-3xl border border-[#f59e0b]/20 bg-[#1e1304] p-4">
          <div className="text-[10px] font-black uppercase tracking-[0.18em] text-[#fde68a]">4. Comparison lane</div>
          <div className="mt-4 grid gap-2">
            <MetricCard label="Baseline PF evidence" value={scenarioMetrics?.length ? `${number(scenarioMetrics.length, 0)} steps` : 'unavailable'} detail={scenarioGlobal?.source_kind || selectedScenario?.scenario_truth_status || 'Cached scenario payload when available.'} status={scenarioMetrics?.length ? 'complete' : 'pending'} />
            <MetricCard label="Surrogate result" value={activeAdvisory?.verdict || 'not run'} detail={timing.model_source || 'Run fast advisory first.'} status={activeAdvisory?.verdict || 'pending'} />
            <MetricCard label="PF simulation" value={currentSimulationJob?.status || 'not run'} detail={currentSimulationJob?.job_id || 'Optional benchmark; does not auto-run.'} status={currentSimulationJob?.status || 'optional'} />
            <MetricCard label="OPF/AC-PF overlay" value={activeOverlay?.status || opfOverlayStatus || 'not loaded'} detail={activeOverlay?.message || 'Scenario overlay only when validated manifest exists.'} status={activeOverlay?.safe_for_dashboard_overlay ? 'complete' : 'optional'} />
          </div>
        </section>
      </div>

      <details className="mt-5 rounded-3xl border border-[#424655]/30 bg-[#111620] p-4" open={benchmarkOpen} onToggle={(event) => setBenchmarkOpen(event.currentTarget.open)}>
        <summary className="cursor-pointer text-xs font-black uppercase tracking-[0.18em] text-[#c8d0e6]">Benchmark mode: optional solver comparison</summary>
        <p className="mt-3 text-xs leading-relaxed text-[#93a3bd]">
          Solver comparison is opt-in. The OPF worker stays stopped by default on low-RAM deployments.
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          <button type="button" onClick={submitSchedule} disabled={!canEvaluate} className="rounded-xl border border-[#60a5fa]/35 bg-[#60a5fa]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#dbeafe] disabled:opacity-50">Run fast advisory only</button>
          <button type="button" onClick={() => runPfSimulation(false)} disabled={!canEvaluate} className="rounded-xl border border-[#38bdf8]/35 bg-[#38bdf8]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bae6fd] disabled:opacity-50">Run PF simulation screening</button>
          <button type="button" onClick={() => runPfSimulation(true)} disabled={!canEvaluate} className="rounded-xl border border-[#f59e0b]/35 bg-[#f59e0b]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#fde68a] disabled:opacity-50">Run real PF replay if supported</button>
          <button type="button" onClick={runFallbackJob} disabled={!canEvaluate} className="rounded-xl border border-[#ef4444]/35 bg-[#ef4444]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#fecaca] disabled:opacity-50">Run OPF fallback job if worker is enabled</button>
          <button type="button" onClick={loadCachedOverlay} disabled={!selectedRegionKey || !selectedScenarioId} className="rounded-xl border border-[#a78bfa]/35 bg-[#a78bfa]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#ddd6fe] disabled:opacity-50">Load cached OPF overlay</button>
          {currentSimulationJob?.job_id ? <button type="button" onClick={refreshSimulationJob} className="rounded-xl border border-[#22c55e]/35 bg-[#22c55e]/10 px-4 py-2 text-[10px] font-black uppercase tracking-[0.14em] text-[#bbf7d0]">Refresh PF job</button> : null}
        </div>
        {!opfWorkerReady ? (
          <div className="mt-3 rounded-2xl border border-[#f59e0b]/30 bg-[#f59e0b]/10 p-3 text-xs text-[#fde68a]">
            OPF worker unavailable or intentionally stopped; cached overlay/evidence only unless the worker is started.
          </div>
        ) : null}
        <div className="mt-4">
          <OpfOverlayPanel
            overlay={activeOverlay}
            overlayStatus={opfOverlayStatus}
            fallbackJob={fallbackJob}
            error={fallbackJobError}
            showRaw={adminMode}
          />
        </div>
      </details>

      {adminMode ? (
        <div className="mt-5 grid gap-3">
          <JsonBlock title="Full cycle orchestration state" payload={activeCycle} />
          <JsonBlock title="Raw EV-side request / response" payload={{ request: evsideRecommendationRequest, response: evsideRecommendation }} />
          <JsonBlock title="Raw EV-company schedule request" payload={currentLastRequest || requestPreview} />
          <JsonBlock title="Raw advisory response" payload={activeAdvisory} />
          <JsonBlock title="Raw PF simulation job" payload={currentSimulationJob} />
          <JsonBlock title="Raw fallback job" payload={fallbackJob} />
        </div>
      ) : null}
    </section>
  );
}

export default memo(FullCycleDemoPanel);
