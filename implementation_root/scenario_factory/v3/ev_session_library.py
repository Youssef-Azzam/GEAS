from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import DEFAULT_GRID_EV_ADVISORY_DATA, DEFAULT_PROJECT_ROOT
from .reports import markdown_table, write_report


@dataclass(frozen=True)
class EVSession:
    session_id: str
    source_dataset: str
    site_type: str
    arrival_step: int
    duration_steps: int
    energy_kwh: float
    peak_kw: float
    charger_rating_kw: float
    power_factor: float = 0.98
    source_path: str = "empirical"
    quality: str = "observed"
    session_use_case: str = "public_charging"
    charger_current_type: str = "ac"

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def _first_existing(row: pd.Series, names: Iterable[str], default: object = None) -> object:
    lower_lookup = {str(column).lower(): column for column in row.index}
    for name in names:
        column = name if name in row.index else lower_lookup.get(str(name).lower())
        if column is not None and pd.notna(row[column]):
            return row[column]
    return default


def sessions_from_frame(
    frame: pd.DataFrame,
    source_dataset: str,
    time_resolution_minutes: int = 30,
    default_site_type: str = "public",
    default_charger_rating_kw: float = 7.4,
    default_session_use_case: str | None = None,
    default_charger_current_type: str | None = None,
) -> list[EVSession]:
    """Convert heterogeneous EV session tables into V3 EVSession records."""

    if frame.empty:
        return []
    step_hours = time_resolution_minutes / 60.0
    sessions: list[EVSession] = []
    for idx, row in frame.reset_index(drop=True).iterrows():
        energy = _coerce_float(
            _first_existing(
                row,
                [
                    "energy_kwh",
                    "kwhDelivered",
                    "kwh",
                    "energy",
                    "Consum(kWh)",
                    "total_kwh",
                    "flex_utilization_kwh",
                ],
                0.0,
            )
        )
        duration_hours = _duration_hours_from_row(row)
        duration_steps = int(_first_existing(row, ["duration_steps"], max(1, round(duration_hours / step_hours))) or 1)
        peak_kw = _coerce_float(
            _first_existing(row, ["peak_kw", "max_power_kw", "charge_power_kw", "ev_load_kw", "max_ev_load_kw"], 0.0)
        )
        if peak_kw <= 0 and duration_steps > 0:
            peak_kw = min(default_charger_rating_kw, energy / max(step_hours * duration_steps, 1e-9))
        charger_rating = _coerce_float(
            _first_existing(
                row,
                ["charger_rating_kw", "station_power_kw", "evse_kw", "charge_rate_kw", "max_ev_load_kw"],
                default_charger_rating_kw,
            )
        )
        if charger_rating <= 0:
            charger_rating = default_charger_rating_kw
        connector_type = _first_existing(row, ["Connector Type", "connector_type", "charger_type"], None)
        charger_rating = max(charger_rating, infer_charger_rating_kw(connector_type, default_charger_rating_kw))
        current_type = _charger_current_type_from_row(row, connector_type, charger_rating, default_charger_current_type)
        site_type = str(_first_existing(row, ["site_type", "site", "station_type"], default_site_type))
        session_use_case = str(
            _first_existing(
                row,
                ["session_use_case", "use_case", "charging_use_case"],
                default_session_use_case or _default_session_use_case(source_dataset, site_type, current_type),
            )
        )
        arrival_step = _arrival_step_from_row(row, time_resolution_minutes)
        duration_steps = max(1, duration_steps)
        energy = max(0.0, energy)
        charger_rating = max(0.1, charger_rating)
        peak_kw = max(0.0, min(peak_kw, charger_rating))
        sessions.append(
            EVSession(
                session_id=str(
                    _first_existing(
                        row,
                        ["session_id", "sessionID", "transaction_id", "_id", "id"],
                        f"{source_dataset}:{_safe_text(_first_existing(row, ['source_path'], 'source'))}:{idx}",
                    )
                ),
                source_dataset=source_dataset,
                site_type=site_type,
                arrival_step=arrival_step,
                duration_steps=duration_steps,
                energy_kwh=energy,
                peak_kw=peak_kw,
                charger_rating_kw=charger_rating,
                power_factor=_bounded_power_factor(_first_existing(row, ["power_factor", "pf"], 0.98)),
                source_path=str(_first_existing(row, ["source_path"], "empirical")),
                quality=str(_first_existing(row, ["quality"], "observed")),
                session_use_case=session_use_case,
                charger_current_type=current_type,
            )
        )
    return [session for session in sessions if session.energy_kwh >= 0 and session.duration_steps > 0]


def infer_charger_rating_kw(connector_type: object, default_kw: float = 7.4) -> float:
    """Infer a conservative charger rating from source connector labels."""

    if connector_type is None or pd.isna(connector_type):
        return default_kw
    text = str(connector_type).strip().lower()
    if not text:
        return default_kw
    if "ultra" in text:
        return 150.0
    if "rapid" in text or "dc" in text:
        return 50.0
    if "fast" in text or "three phase" in text or "3-phase" in text:
        return 22.0
    if "ac" in text:
        return 7.4
    return default_kw


def _charger_current_type_from_row(
    row: pd.Series,
    connector_type: object,
    charger_rating_kw: float,
    default_current_type: str | None,
) -> str:
    explicit = _first_existing(row, ["charger_current_type", "current_type", "ac_dc"], None)
    if explicit is not None:
        text = str(explicit).strip().lower()
        if "dc" in text:
            return "dc"
        if "ac" in text:
            return "ac"
    connector_text = "" if connector_type is None or pd.isna(connector_type) else str(connector_type).lower()
    if "dc" in connector_text or "rapid" in connector_text or "ultra" in connector_text:
        return "dc"
    if "ac" in connector_text or "three phase" in connector_text or "3-phase" in connector_text:
        return "ac"
    if default_current_type:
        return str(default_current_type).strip().lower()
    return "dc" if charger_rating_kw >= 43.0 else "ac"


def _default_session_use_case(source_dataset: str, site_type: str, current_type: str) -> str:
    source = str(source_dataset).lower()
    site = str(site_type).lower()
    if "acn" in source:
        return "workplace_ac"
    if "dundee" in source:
        return "public_dc" if current_type == "dc" else "public_ac"
    if "optimise_prime" in source:
        if "depot" in site:
            return "depot_fleet_ac"
        if "home" in site or "residential" in site:
            return "home_residential_ac"
        return "fleet_home_proxy_ac"
    if "workplace" in site:
        return "workplace_ac"
    if "home" in site or "residential" in site:
        return "home_residential_ac"
    return "public_dc" if current_type == "dc" else "public_ac"


def build_ev_session_library(
    acn_root: Path | str | None = None,
    dundee_root: Path | str | None = None,
    optimise_prime_root: Path | str | None = None,
    time_resolution_minutes: int = 30,
    max_acn_sessions_per_file: int | None = 5000,
    max_dundee_files: int | None = 12,
    max_dundee_rows_per_file: int | None = 5000,
    max_optimise_prime_fleet_files: int | None = 12,
    max_optimise_prime_rows_per_file: int | None = 5000,
    max_optimise_prime_profile_rows: int | None = 5000,
) -> pd.DataFrame:
    """Discover and normalize ACN, Dundee, and Optimise Prime EV evidence."""

    grid_ev_data = DEFAULT_GRID_EV_ADVISORY_DATA
    acn_root = Path(acn_root) if acn_root is not None else grid_ev_data / "4- ACN-Data-Static-main"
    dundee_root = Path(dundee_root) if dundee_root is not None else grid_ev_data / "5-Dundee"
    optimise_prime_root = (
        Path(optimise_prime_root) if optimise_prime_root is not None else grid_ev_data / "1- OptimizePrime"
    )

    sessions: list[EVSession] = []
    sessions.extend(
        load_acn_sessions(
            acn_root,
            time_resolution_minutes=time_resolution_minutes,
            max_sessions_per_file=max_acn_sessions_per_file,
        )
    )
    sessions.extend(
        load_dundee_sessions(
            dundee_root,
            time_resolution_minutes=time_resolution_minutes,
            max_files=max_dundee_files,
            max_rows_per_file=max_dundee_rows_per_file,
        )
    )
    sessions.extend(
        load_optimise_prime_sessions(
            optimise_prime_root,
            time_resolution_minutes=time_resolution_minutes,
            max_fleet_files=max_optimise_prime_fleet_files,
            max_rows_per_file=max_optimise_prime_rows_per_file,
            max_profile_rows=max_optimise_prime_profile_rows,
        )
    )
    frame = pd.DataFrame([session.to_record() for session in sessions])
    if frame.empty:
        return _empty_session_frame()
    frame = frame.drop_duplicates(subset=["session_id", "source_dataset"], keep="first").reset_index(drop=True)
    _validate_session_frame(frame)
    return frame


def load_acn_sessions(
    acn_root: Path | str,
    time_resolution_minutes: int = 30,
    max_sessions_per_file: int | None = 5000,
) -> list[EVSession]:
    root = Path(acn_root)
    session_dir = root / "session data"
    if not session_dir.exists():
        return []
    sessions: list[EVSession] = []
    for path in sorted(session_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = payload.get("_items", []) if isinstance(payload, dict) else payload
        if not isinstance(items, list) or not items:
            continue
        if max_sessions_per_file is not None:
            items = items[:max_sessions_per_file]
        frame = pd.DataFrame(items)
        frame["source_path"] = str(path)
        frame["site_type"] = frame.get("siteID", pd.Series(["workplace"] * len(frame))).map(_acn_site_type)
        sessions.extend(
            sessions_from_frame(
                frame,
                source_dataset="acn_data",
                time_resolution_minutes=time_resolution_minutes,
                default_site_type="workplace",
                default_charger_rating_kw=6.6,
                default_session_use_case="workplace_ac",
                default_charger_current_type="ac",
            )
        )
    return sessions


def load_dundee_sessions(
    dundee_root: Path | str,
    time_resolution_minutes: int = 30,
    max_files: int | None = 12,
    max_rows_per_file: int | None = 5000,
) -> list[EVSession]:
    root = Path(dundee_root)
    if not root.exists():
        return []
    sessions: list[EVSession] = []
    csv_paths = sorted(root.glob("*sessions*.csv"), reverse=True)
    xlsx_paths = sorted(root.glob("*sessions*.xlsx"), reverse=True)
    paths = [*csv_paths, *xlsx_paths]
    if max_files is not None:
        paths = paths[:max_files]
    for path in paths:
        try:
            if path.suffix.lower() == ".csv":
                frame = pd.read_csv(path, nrows=max_rows_per_file)
            else:
                frame = pd.read_excel(path, nrows=max_rows_per_file)
        except Exception:
            continue
        if frame.empty:
            continue
        frame["source_path"] = str(path)
        frame["site_type"] = "public"
        frame["session_id"] = [
            f"dundee:{path.stem}:{idx}:{_first_existing(row, ['CP ID', 'CPID', 'Site'], '')}"
            for idx, row in frame.reset_index(drop=True).iterrows()
        ]
        sessions.extend(
            sessions_from_frame(
                frame,
                source_dataset="dundee_public_sessions",
                time_resolution_minutes=time_resolution_minutes,
                default_site_type="public",
                default_charger_rating_kw=22.0,
                default_session_use_case=None,
                default_charger_current_type="dc",
            )
        )
    return sessions


def load_optimise_prime_sessions(
    optimise_prime_root: Path | str,
    time_resolution_minutes: int = 30,
    max_fleet_files: int | None = 12,
    max_rows_per_file: int | None = 5000,
    max_profile_rows: int | None = 5000,
) -> list[EVSession]:
    root = Path(optimise_prime_root)
    if not root.exists():
        return []
    sessions: list[EVSession] = []
    sessions.extend(
        _load_optimise_prime_fleet_transactions(
            root,
            time_resolution_minutes,
            max_files=max_fleet_files,
            max_rows_per_file=max_rows_per_file,
        )
    )
    sessions.extend(_load_optimise_prime_depot_profile_rows(root, time_resolution_minutes, max_rows=max_profile_rows))
    return sessions


def write_ev_session_library_outputs(
    acn_root: Path | str | None = None,
    dundee_root: Path | str | None = None,
    optimise_prime_root: Path | str | None = None,
    report_dir: Path | str | None = None,
    time_resolution_minutes: int = 30,
    max_acn_sessions_per_file: int | None = 5000,
    max_dundee_files: int | None = 12,
    max_dundee_rows_per_file: int | None = 5000,
    max_optimise_prime_fleet_files: int | None = 12,
    max_optimise_prime_rows_per_file: int | None = 5000,
    max_optimise_prime_profile_rows: int | None = 5000,
) -> pd.DataFrame:
    """Build and write V3 EV session library artifacts."""

    report_dir = (
        Path(report_dir)
        if report_dir is not None
        else DEFAULT_PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    )
    frame = build_ev_session_library(
        acn_root=acn_root,
        dundee_root=dundee_root,
        optimise_prime_root=optimise_prime_root,
        time_resolution_minutes=time_resolution_minutes,
        max_acn_sessions_per_file=max_acn_sessions_per_file,
        max_dundee_files=max_dundee_files,
        max_dundee_rows_per_file=max_dundee_rows_per_file,
        max_optimise_prime_fleet_files=max_optimise_prime_fleet_files,
        max_optimise_prime_rows_per_file=max_optimise_prime_rows_per_file,
        max_optimise_prime_profile_rows=max_optimise_prime_profile_rows,
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(report_dir / "ev_session_library.parquet", index=False)
    write_report(report_dir / "ev_session_library_report.md", render_ev_session_library_report(frame))
    return frame


def render_ev_session_library_report(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "\n".join(
            [
                "# Scenario Factory V3 EV Session Library",
                "",
                "No EV sessions were discovered. Scenario Factory V3 must not run production scenarios until this is fixed.",
                "Do not claim hidden UKPN LV cable truth.",
            ]
        )

    source_counts = frame["source_dataset"].value_counts(dropna=False).rename_axis("source_dataset").reset_index(name="sessions")
    quality_counts = frame["quality"].value_counts(dropna=False).rename_axis("quality").reset_index(name="sessions")
    site_counts = frame["site_type"].value_counts(dropna=False).rename_axis("site_type").reset_index(name="sessions")
    use_case_counts = (
        frame["session_use_case"].value_counts(dropna=False).rename_axis("session_use_case").reset_index(name="sessions")
        if "session_use_case" in frame.columns
        else pd.DataFrame(columns=["session_use_case", "sessions"])
    )
    current_counts = (
        frame["charger_current_type"]
        .value_counts(dropna=False)
        .rename_axis("charger_current_type")
        .reset_index(name="sessions")
        if "charger_current_type" in frame.columns
        else pd.DataFrame(columns=["charger_current_type", "sessions"])
    )
    summary = pd.DataFrame(
        [
            {"metric": "sessions", "value": len(frame)},
            {"metric": "negative_energy_rows", "value": int((frame["energy_kwh"] < 0).sum())},
            {"metric": "non_positive_duration_rows", "value": int((frame["duration_steps"] <= 0).sum())},
            {"metric": "peak_above_rating_rows", "value": int((frame["peak_kw"] > frame["charger_rating_kw"]).sum())},
            {"metric": "median_energy_kwh", "value": float(frame["energy_kwh"].median())},
            {"metric": "median_duration_steps", "value": float(frame["duration_steps"].median())},
            {"metric": "median_peak_kw", "value": float(frame["peak_kw"].median())},
        ]
    )
    lines = [
        "# Scenario Factory V3 EV Session Library",
        "",
        "This library normalizes ACN, Dundee, and Optimise Prime evidence into the V3 `EVSession` schema.",
        "ACN and Dundee rows are empirical session evidence. Optimise Prime depot profile rows are tagged `profile_derived` when they are half-hour load-profile evidence rather than individual charging transactions.",
        "Do not claim hidden UKPN LV cable truth.",
        "",
        "## Validation Summary",
        "",
        markdown_table(summary, max_rows=20),
        "",
        "## Source Counts",
        "",
        markdown_table(source_counts, max_rows=20),
        "",
        "## Quality Counts",
        "",
        markdown_table(quality_counts, max_rows=20),
        "",
        "## Site Type Counts",
        "",
        markdown_table(site_counts, max_rows=20),
        "",
        "## Session Use Case Counts",
        "",
        markdown_table(use_case_counts, max_rows=20),
        "",
        "## Charger Current Type Counts",
        "",
        markdown_table(current_counts, max_rows=20),
        "",
        "## Caveats",
        "",
        "- Session records preserve source dataset and source path so ACN, Dundee, and Optimise Prime remain distinguishable.",
        "- The default artifact build is bounded for fast, repeatable canary use; pass `None` limits for explicit full ingestion.",
        "- `profile_derived` rows are useful for depot/fleet load-shape priors but are not individual measured charging sessions.",
        "- Peak kW is capped by charger rating at normalization time; PCC capacity is enforced later by Agent 04.",
        "- No V3 production scenario should use sessions without retaining source, site type, arrival, duration, energy, peak, and charger rating.",
    ]
    return "\n".join(lines)


def sample_sessions(
    sessions: list[EVSession],
    n: int,
    rng: np.random.Generator,
    site_type_weights: dict[str, float] | None = None,
    replace: bool = True,
) -> list[EVSession]:
    if n <= 0:
        return []
    if not sessions:
        raise ValueError("Cannot sample EV sessions from an empty library")
    weights = np.ones(len(sessions), dtype=float)
    if site_type_weights:
        weights = np.array([site_type_weights.get(session.site_type, 0.0) for session in sessions], dtype=float)
        if weights.sum() <= 0:
            weights = np.ones(len(sessions), dtype=float)
    weights = weights / weights.sum()
    size = n if replace else min(n, len(sessions))
    indices = rng.choice(len(sessions), size=size, replace=replace, p=weights)
    return [sessions[int(index)] for index in indices]


def session_power_curve(session: EVSession, horizon_steps: int) -> np.ndarray:
    """Create a bounded rectangular session curve in kW."""

    curve = np.zeros(horizon_steps, dtype=float)
    if horizon_steps <= 0:
        return curve
    start = max(0, min(horizon_steps, session.arrival_step))
    end = max(start, min(horizon_steps, start + session.duration_steps))
    if end <= start:
        return curve
    required_average_kw = session.energy_kwh / ((end - start) * 0.5)
    power_kw = min(session.peak_kw or session.charger_rating_kw, session.charger_rating_kw, max(0.0, required_average_kw))
    curve[start:end] = power_kw
    return curve


def _load_optimise_prime_fleet_transactions(
    root: Path,
    time_resolution_minutes: int,
    max_files: int | None = 12,
    max_rows_per_file: int | None = 5000,
) -> list[EVSession]:
    sessions: list[EVSession] = []
    paths = sorted(
        [
            path
            for path in root.glob("WS1/**/*charging*.csv")
            if path.suffix.lower() == ".csv" and not path.name.endswith(".metadata")
        ],
        reverse=True,
    )
    if max_files is not None:
        paths = paths[:max_files]
    for path in paths:
        try:
            frame = pd.read_csv(path, sep=None, engine="python", nrows=max_rows_per_file)
        except Exception:
            continue
        if frame.empty:
            continue
        use_case, site_type, source_dataset = _optimise_prime_ws1_policy_for_path(path)
        frame["source_path"] = str(path)
        frame["site_type"] = site_type
        frame["session_use_case"] = use_case
        frame["charger_current_type"] = "ac"
        frame["session_id"] = [
            f"optimise_prime:{use_case}:{path.stem}:{idx}:{_first_existing(row, ['transaction_id', 'charger_id'], '')}"
            for idx, row in frame.reset_index(drop=True).iterrows()
        ]
        sessions.extend(
            sessions_from_frame(
                frame,
                source_dataset=source_dataset,
                time_resolution_minutes=time_resolution_minutes,
                default_site_type=site_type,
                default_charger_rating_kw=7.4,
                default_session_use_case=use_case,
                default_charger_current_type="ac",
            )
        )
    return sessions


def _optimise_prime_ws1_policy_for_path(path: Path) -> tuple[str, str, str]:
    text = str(path).lower()
    if any(token in text for token in ("home", "domestic", "residential", "private")):
        return "home_residential_ac", "home_residential", "optimise_prime_ws1_home_residential_charging"
    if any(token in text for token in ("work", "office", "workplace")):
        return "workplace_ac", "workplace", "optimise_prime_ws1_workplace_charging"
    return "fleet_home_proxy_ac", "fleet", "optimise_prime_ws1_fleet_charging"


def _load_optimise_prime_depot_profile_rows(
    root: Path,
    time_resolution_minutes: int,
    max_rows: int | None = 5000,
) -> list[EVSession]:
    sessions: list[EVSession] = []
    for path in sorted(root.glob("WS2/**/load_profiles_dataset.csv")):
        try:
            frame = pd.read_csv(path, nrows=max_rows)
        except Exception:
            continue
        if frame.empty or "ev_load_kw" not in frame.columns:
            continue
        view = frame.copy()
        view["ev_load_kw"] = pd.to_numeric(view["ev_load_kw"], errors="coerce").fillna(0.0)
        view = view[view["ev_load_kw"] > 0].copy()
        if view.empty:
            continue
        step_hours = time_resolution_minutes / 60.0
        view["energy_kwh"] = view["ev_load_kw"] * step_hours
        view["peak_kw"] = view["ev_load_kw"]
        if "max_ev_load_kw" not in view.columns:
            view["max_ev_load_kw"] = view["peak_kw"]
        view["charger_rating_kw"] = pd.to_numeric(view["max_ev_load_kw"], errors="coerce").fillna(view["peak_kw"])
        view["duration_steps"] = 1
        view["arrival_step"] = view["timestamp"].map(lambda value: _arrival_step_from_timestamp(value, time_resolution_minutes))
        view["site_type"] = "depot"
        view["quality"] = "profile_derived"
        view["session_use_case"] = "depot_fleet_ac"
        view["charger_current_type"] = "ac"
        view["source_path"] = str(path)
        view["session_id"] = [
            f"optimise_prime:depot_profile:{_safe_text(row.get('depot_name', 'unknown'))}:{idx}"
            for idx, row in view.reset_index(drop=True).iterrows()
        ]
        sessions.extend(
            sessions_from_frame(
                view,
                source_dataset="optimise_prime_ws2_depot_load_profile",
                time_resolution_minutes=time_resolution_minutes,
                default_site_type="depot",
                default_charger_rating_kw=22.0,
                default_session_use_case="depot_fleet_ac",
                default_charger_current_type="ac",
            )
        )
    return sessions


def _validate_session_frame(frame: pd.DataFrame) -> None:
    required = {
        "session_id",
        "source_dataset",
        "site_type",
        "arrival_step",
        "duration_steps",
        "energy_kwh",
        "peak_kw",
        "charger_rating_kw",
        "source_path",
        "quality",
        "session_use_case",
        "charger_current_type",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"EV session library missing required columns: {sorted(missing)}")
    if (frame["energy_kwh"] < 0).any():
        raise ValueError("EV session library contains negative energy")
    if (frame["duration_steps"] <= 0).any():
        raise ValueError("EV session library contains non-positive duration")
    if (frame["peak_kw"] > frame["charger_rating_kw"]).any():
        raise ValueError("EV session library contains peak_kw above charger_rating_kw")


def _empty_session_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "session_id",
            "source_dataset",
            "site_type",
            "arrival_step",
            "duration_steps",
            "energy_kwh",
            "peak_kw",
            "charger_rating_kw",
            "power_factor",
            "source_path",
            "quality",
            "session_use_case",
            "charger_current_type",
        ]
    )


def _duration_hours_from_row(row: pd.Series) -> float:
    explicit = _first_existing(row, ["duration_hours", "dwell_hours", "connection_hours"], None)
    if explicit is not None:
        return max(0.0, _coerce_float(explicit))

    minutes = _first_existing(
        row,
        ["duration_minutes", "charge_duration_minutes", "plug_duration_minutes"],
        None,
    )
    if minutes is not None:
        return max(0.0, _coerce_float(minutes) / 60.0)

    duration = _first_existing(row, ["Duration", "duration", "charge_duration", "plug_duration"], None)
    parsed_duration = _parse_duration_hours(duration)
    if parsed_duration is not None:
        return max(0.0, parsed_duration)

    start = _first_existing(row, ["Start", "start", "connectionTime", "start_date_time", "timestamp"], None)
    end = _first_existing(row, ["End", "end", "disconnectTime", "end_date_time"], None)
    if start is not None and end is not None:
        start_ts = pd.to_datetime(start, errors="coerce", utc=True)
        end_ts = pd.to_datetime(end, errors="coerce", utc=True)
        if pd.notna(start_ts) and pd.notna(end_ts):
            hours = (end_ts - start_ts).total_seconds() / 3600.0
            if np.isfinite(hours) and hours > 0:
                return float(hours)

    return 0.5


def _parse_duration_hours(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() / 3600.0
    if hasattr(value, "hour") and hasattr(value, "minute") and hasattr(value, "second"):
        return float(value.hour + value.minute / 60.0 + value.second / 3600.0)
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        try:
            parts = [float(part) for part in text.split(":") if part != ""]
        except ValueError:
            return None
        if len(parts) == 3:
            return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0
        if len(parts) == 2:
            return parts[0] + parts[1] / 60.0
    parsed = pd.to_timedelta(text, errors="coerce")
    if pd.notna(parsed):
        return parsed.total_seconds() / 3600.0
    numeric = _coerce_float(text)
    return numeric if numeric > 0 else None


def _arrival_step_from_row(row: pd.Series, time_resolution_minutes: int) -> int:
    explicit = _first_existing(row, ["arrival_step", "start_step"], None)
    if explicit is not None:
        return max(0, int(_coerce_float(explicit)))
    start = _first_existing(row, ["Start", "start", "connectionTime", "start_date_time", "timestamp"], None)
    return _arrival_step_from_timestamp(start, time_resolution_minutes)


def _arrival_step_from_timestamp(value: object, time_resolution_minutes: int) -> int:
    timestamp = pd.NaT
    for timestamp_format in (
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ):
        timestamp = pd.to_datetime(value, errors="coerce", format=timestamp_format)
        if pd.notna(timestamp):
            break
    if pd.isna(timestamp):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            timestamp = pd.to_datetime(value, errors="coerce", dayfirst=True)
        if pd.isna(timestamp):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                timestamp = pd.to_datetime(value, errors="coerce", dayfirst=False)
    if pd.isna(timestamp):
        return 0
    minutes = int(timestamp.hour) * 60 + int(timestamp.minute)
    return max(0, min(int(round(minutes / time_resolution_minutes)), int(round(24 * 60 / time_resolution_minutes)) - 1))


def _bounded_power_factor(value: object) -> float:
    pf = _coerce_float(value)
    if pf <= 0 or not np.isfinite(pf):
        return 0.98
    return float(min(1.0, max(0.80, pf)))


def _coerce_float(value: object) -> float:
    if value is None or pd.isna(value):
        return 0.0
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else 0.0
    text = str(value).strip().replace(",", "")
    if not text:
        return 0.0
    try:
        numeric = float(text)
    except ValueError:
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _acn_site_type(value: object) -> str:
    text = str(value).strip().lower()
    if "office" in text or text == "0003":
        return "workplace"
    if text in {"0001", "jpl"}:
        return "workplace"
    return "public_workplace"


def _safe_text(value: object) -> str:
    text = "unknown" if value is None or pd.isna(value) else str(value).strip().lower()
    return "".join(char if char.isalnum() else "_" for char in text).strip("_") or "unknown"
