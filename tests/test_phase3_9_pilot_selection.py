from __future__ import annotations

import pandas as pd

from src.phase3_9.run_phase3_9 import Phase39RunOptions, select_pilot_secondary_area_ids


def test_public_ev_moderate_prefers_qa_plausible_ev_areas() -> None:
    containers = pd.DataFrame(
        [
            {
                "secondary_area_id": "central_high_ev",
                "public_ev_count": 9,
                "customer_count": 80,
                "uprn_count": 50,
                "building_count": 20,
                "onan_kva_total": 800,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
                "central_london_like": True,
                "review_required": False,
            },
            {
                "secondary_area_id": "missing_rating",
                "public_ev_count": 1,
                "customer_count": 60,
                "uprn_count": 20,
                "building_count": 10,
                "onan_kva_total": 0,
                "transformer_rating_source": "missing",
                "central_london_like": False,
                "review_required": False,
            },
            {
                "secondary_area_id": "moderate_review",
                "public_ev_count": 2,
                "customer_count": 90,
                "uprn_count": 40,
                "building_count": 15,
                "onan_kva_total": 500,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
                "central_london_like": False,
                "review_required": True,
            },
            {
                "secondary_area_id": "moderate_clean_a",
                "public_ev_count": 1,
                "customer_count": 70,
                "uprn_count": 30,
                "building_count": 12,
                "onan_kva_total": 500,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
                "central_london_like": False,
                "review_required": False,
            },
            {
                "secondary_area_id": "moderate_clean_b",
                "public_ev_count": 3,
                "customer_count": 75,
                "uprn_count": 35,
                "building_count": 13,
                "onan_kva_total": 800,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
                "central_london_like": False,
                "review_required": False,
            },
        ]
    )

    selected = select_pilot_secondary_area_ids(
        containers,
        Phase39RunOptions(pilot_mode="public_ev_moderate", pilot_limit=2),
    )

    assert selected == ["moderate_clean_a", "moderate_clean_b"]


def test_public_ev_moderate_falls_back_to_ev_areas_if_needed() -> None:
    containers = pd.DataFrame(
        [
            {
                "secondary_area_id": "no_ev",
                "public_ev_count": 0,
                "customer_count": 200,
                "uprn_count": 200,
                "building_count": 40,
                "onan_kva_total": 500,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
            },
            {
                "secondary_area_id": "high_ev_fallback",
                "public_ev_count": 8,
                "customer_count": 50,
                "uprn_count": 20,
                "building_count": 8,
                "onan_kva_total": 800,
                "transformer_rating_source": "ukpn_secondary_postcode_area",
            },
        ]
    )

    selected = select_pilot_secondary_area_ids(
        containers,
        Phase39RunOptions(pilot_mode="public_ev_moderate", pilot_limit=1),
    )

    assert selected == ["high_ev_fallback"]
