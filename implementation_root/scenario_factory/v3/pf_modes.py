from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class PFCampaignMode:
    """Public contract for one V3 PF labeling campaign shape."""

    name: str
    pf_mode: str
    pf_detail_mode: str
    expected_pf_steps_per_scenario: int
    dataset_view: str
    claim_boundary: str
    recommended_use: str
    kaggle_guidance: str

    def to_record(self) -> dict[str, Any]:
        return {
            "pf_campaign_mode": self.name,
            "pf_mode": self.pf_mode,
            "pf_detail_mode": self.pf_detail_mode,
            "expected_pf_steps_per_scenario": self.expected_pf_steps_per_scenario,
            "dataset_view": self.dataset_view,
            "claim_boundary": self.claim_boundary,
            "recommended_use": self.recommended_use,
            "kaggle_guidance": self.kaggle_guidance,
        }


PF_CAMPAIGN_MODES: dict[str, PFCampaignMode] = {
    "peak_critical": PFCampaignMode(
        name="peak_critical",
        pf_mode="peak",
        pf_detail_mode="critical",
        expected_pf_steps_per_scenario=1,
        dataset_view="PF_CRITICAL_STATE",
        claim_boundary="Critical-state and stress-boundary PF labels only; not full daily time-slice PF.",
        recommended_use="Fastest smoke and first full distributed check after scenario-factory changes.",
        kaggle_guidance="Largest shards are acceptable because each scenario solves one peak proxy step plus critical details.",
    ),
    "sampled6": PFCampaignMode(
        name="sampled6",
        pf_mode="sampled6",
        pf_detail_mode="sampled",
        expected_pf_steps_per_scenario=6,
        dataset_view="PF_SAMPLED_TIME_SLICE",
        claim_boundary="Sampled time-slice PF labels; stronger temporal surrogate evidence than critical, not full all-day PF.",
        recommended_use="Best first serious Kaggle run for GNN PF-surrogate training.",
        kaggle_guidance="Use smaller shards than peak_critical. It costs about six PF solves per scenario.",
    ),
    "sampled12": PFCampaignMode(
        name="sampled12",
        pf_mode="sampled12",
        pf_detail_mode="sampled",
        expected_pf_steps_per_scenario=12,
        dataset_view="PF_SAMPLED_TIME_SLICE",
        claim_boundary="Richer sampled time-slice PF labels; useful for second-pass temporal validation.",
        recommended_use="Second iteration after sampled6 model and QA are stable.",
        kaggle_guidance="Use smaller shards. It costs about twelve PF solves per scenario.",
    ),
    "all48": PFCampaignMode(
        name="all48",
        pf_mode="full48",
        pf_detail_mode="all",
        expected_pf_steps_per_scenario=48,
        dataset_view="PF_FULL_TIME_SLICE",
        claim_boundary="Full 48-step daily PF labels for every scenario; supports full daily time-slice PF claims.",
        recommended_use="Validation subset or final high-value campaign after sampled modes pass.",
        kaggle_guidance="Very expensive. Use small shards and expect roughly 48x peak_critical PF runtime.",
    ),
    "all96": PFCampaignMode(
        name="all96",
        pf_mode="full96",
        pf_detail_mode="all",
        expected_pf_steps_per_scenario=96,
        dataset_view="PF_FULL_96_TIME_SLICE",
        claim_boundary="Full 96-step daily PF labels for every scenario; supports quarter-hour time-slice PF claims when injections are generated at 96 steps.",
        recommended_use="High-resolution validation subset after all48 validation passes.",
        kaggle_guidance="Extremely expensive. Use smaller shards than all48 and expect roughly 2x all48 PF runtime.",
    ),
}

PF_CAMPAIGN_ALIASES = {
    "critical": "peak_critical",
    "critical_peak": "peak_critical",
    "peak": "peak_critical",
    "peak-critical": "peak_critical",
    "sample": "sampled6",
    "sampled": "sampled6",
    "sampled_6": "sampled6",
    "sampled-6": "sampled6",
    "sampled_12": "sampled12",
    "sampled-12": "sampled12",
    "all": "all48",
    "full": "all48",
    "full48": "all48",
    "a48": "all48",
    "all_48": "all48",
    "all-day": "all48",
    "all_day": "all48",
    "full96": "all96",
    "a96": "all96",
    "all96": "all96",
    "all_96": "all96",
    "quarter_hour": "all96",
    "quarter-hour": "all96",
}


def normalize_pf_campaign_mode(value: str | None) -> PFCampaignMode:
    key = str(value or "peak_critical").strip().lower().replace(" ", "_")
    key = PF_CAMPAIGN_ALIASES.get(key, key)
    if key not in PF_CAMPAIGN_MODES:
        allowed = ", ".join(sorted(PF_CAMPAIGN_MODES))
        raise ValueError(f"Unsupported PF campaign mode {value!r}. Use one of: {allowed}")
    return PF_CAMPAIGN_MODES[key]


def campaign_modes_dataframe() -> pd.DataFrame:
    return pd.DataFrame([mode.to_record() for mode in PF_CAMPAIGN_MODES.values()])


def is_sampled_pf_mode(pf_mode: str | None) -> bool:
    return str(pf_mode or "").strip().lower().startswith("sampled")


def sampled_pf_step_count(pf_mode: str | None, default: int = 6) -> int:
    mode = str(pf_mode or "").strip().lower()
    if not mode.startswith("sampled"):
        return default
    suffix = mode.removeprefix("sampled")
    if not suffix:
        return default
    try:
        return max(1, int(suffix))
    except ValueError:
        return default
