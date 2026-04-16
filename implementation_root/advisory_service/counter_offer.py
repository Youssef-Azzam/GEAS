from __future__ import annotations

from .reason_codes import COUNTER_OFFER_REQUIRES_REEVALUATION
from .schemas import CounterOfferPayload, HORIZON_STEPS, PredictionSeries, ProposalRequest, ShiftSuggestion
from .policy_engine import PolicyDecision


class CounterOfferEngine:
    def build(
        self,
        proposal: ProposalRequest,
        predictions: PredictionSeries,
        decision: PolicyDecision,
    ) -> CounterOfferPayload:
        original_kw = [step.ev_kw for step in sorted(proposal.submitted_schedule, key=lambda item: item.step)]
        step_hours = proposal.timebase_minutes / 60.0
        original_kwh = round(sum(original_kw) * step_hours, 6)
        if decision.verdict == "OK":
            return CounterOfferPayload(
                recommended_max_ev_kw_by_time=[round(value, 6) for value in original_kw],
                original_kwh=original_kwh,
                served_kwh=original_kwh,
                deferred_kwh=0.0,
                curtailed_kwh=0.0,
                served_fraction=1.0,
                binding_constraints=[],
                energy_conservation_passed=True,
                gate_agreement=True,
                requires_reevaluation=False,
                counter_offer_status="not_needed",
            )

        caps = self._caps(original_kw, predictions)
        excess_by_step = [max(original_kw[i] - caps[i], 0.0) * step_hours for i in range(HORIZON_STEPS)]
        spare_by_step = [max(caps[i] - original_kw[i], 0.0) * step_hours for i in range(HORIZON_STEPS)]
        served_kwh = round(sum(min(original_kw[i], caps[i]) for i in range(HORIZON_STEPS)) * step_hours, 6)
        shifted_kwh, suggestions = self._shift_energy(excess_by_step, spare_by_step, original_kw, caps, step_hours)
        curtailed_kwh = round(max(original_kwh - served_kwh - shifted_kwh, 0.0), 6)
        conserved = abs(served_kwh + shifted_kwh + curtailed_kwh - original_kwh) <= 1e-5
        served_fraction = 1.0 if original_kwh == 0 else round((served_kwh + shifted_kwh) / original_kwh, 6)
        binding_constraints = list(decision.binding_constraints or [])
        if not binding_constraints:
            binding_constraints = ["model_confidence"]
        return CounterOfferPayload(
            recommended_max_ev_kw_by_time=[round(value, 6) for value in caps],
            shift_suggestions=suggestions,
            original_kwh=original_kwh,
            served_kwh=served_kwh,
            deferred_kwh=round(shifted_kwh, 6),
            curtailed_kwh=curtailed_kwh,
            served_fraction=served_fraction,
            binding_constraints=binding_constraints,
            energy_conservation_passed=conserved,
            gate_agreement=False,
            requires_reevaluation=True,
            counter_offer_status="rule_based" if original_kwh else "unavailable",
            reason_codes=[COUNTER_OFFER_REQUIRES_REEVALUATION],
        )

    def _caps(self, original_kw: list[float], predictions: PredictionSeries) -> list[float]:
        caps: list[float] = []
        for step, kw in enumerate(original_kw):
            stress = predictions.stress_score[step]
            edge_loading = predictions.worst_edge_loading_percent[step]
            trafo_loading = predictions.worst_trafo_loading_percent[step]
            voltage = predictions.v_min_pu[step]
            if stress is None or edge_loading is None or trafo_loading is None or voltage is None:
                caps.append(0.0)
                continue
            loading = max(
                edge_loading,
                trafo_loading,
            )
            if voltage < 0.94 or loading > 100.0:
                cap = max(kw * 0.45, 0.0)
            elif voltage < 0.955 or loading > 90.0 or stress > 0.72:
                cap = max(kw * 0.68, 0.0)
            elif stress > 0.58:
                cap = max(kw * 0.82, 0.0)
            else:
                cap = max(kw, 22.0)
            caps.append(round(cap, 6))
        return caps

    def _shift_energy(
        self,
        excess_by_step: list[float],
        spare_by_step: list[float],
        original_kw: list[float],
        caps: list[float],
        step_hours: float,
    ) -> tuple[float, list[ShiftSuggestion]]:
        suggestions: list[ShiftSuggestion] = []
        shifted_total = 0.0
        spare_order = sorted(range(HORIZON_STEPS), key=lambda idx: (original_kw[idx], idx))
        spare_remaining = list(spare_by_step)
        for from_step, excess in enumerate(excess_by_step):
            remaining = excess
            if remaining <= 1e-9:
                continue
            for to_step in spare_order:
                if to_step == from_step or spare_remaining[to_step] <= 1e-9:
                    continue
                moved = min(remaining, spare_remaining[to_step])
                if moved <= 1e-9:
                    continue
                suggestions.append(
                    ShiftSuggestion(
                        from_step=from_step,
                        to_step=to_step,
                        shifted_kw=round(moved / step_hours, 6),
                        shifted_kwh=round(moved, 6),
                        reason_codes=["move_away_from_stressed_step"],
                    )
                )
                shifted_total += moved
                remaining -= moved
                spare_remaining[to_step] -= moved
                if remaining <= 1e-9:
                    break
        return round(shifted_total, 6), suggestions
