from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import DEFAULT_PROJECT_ROOT
from .reports import markdown_table, write_report


SMART_METER_HALF_HOUR_WH_TO_KW = 1.0 / 500.0
VALID_QUALITY_FLAGS = {
    "measured",
    "ukpn_utilisation_calibrated",
    "profile_proxy",
    "weak_proxy",
}


@dataclass(frozen=True)
class BaseLoadCalibrationResult:
    secondary_area_id: str
    secondary_site_id: str
    base_peak_kw: float
    base_mean_kw: float
    daily_energy_kwh: float
    transformer_kva: float | None
    customer_count: float | None
    utilisation_band: str | None
    utilisation_midpoint_pct: float | None
    utilisation_alignment_error: float | None
    evidence_quality: str
    base_load_quality: str
    source_dataset: str
    load_shape_source: str
    scaling_factor: float
    measured_load_claim: bool
    proxy_only: bool
    caveat: str

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def parse_utilisation_band_midpoint(value: object) -> float | None:
    """Return the midpoint percentage for UKPN utilisation bands."""

    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric * 100.0 if 0.0 <= numeric <= 1.0 else numeric

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None
    numbers = [float(match) for match in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        return None
    if "+" in text and len(numbers) == 1:
        return numbers[0] + 10.0
    if len(numbers) >= 2:
        return (numbers[0] + numbers[1]) / 2.0
    return numbers[0]


def calibrate_base_loads(
    area_frame: pd.DataFrame,
    utilisation_frame: pd.DataFrame | None = None,
    smart_meter_frame: pd.DataFrame | None = None,
    lv_feeder_frame: pd.DataFrame | None = None,
    transformer_frame: pd.DataFrame | None = None,
    default_kw_per_customer: float = 0.60,
    transformer_proxy_cap_fraction: float = 0.85,
) -> pd.DataFrame:
    """Produce area-level base-load calibration records.

    The evidence hierarchy is:

    1. privacy-aggregated UKPN smart-meter substation or LV-feeder evidence,
    2. UKPN utilisation band plus transformer capacity,
    3. customer-count profile proxy,
    4. weak default proxy.

    Profile-only rows are always flagged as proxy rows and never receive a
    measured-load claim.
    """

    if "secondary_area_id" not in area_frame.columns:
        raise ValueError("area_frame must include secondary_area_id")

    util_lookup = _utilisation_lookup(utilisation_frame)
    transformer_lookup = _transformer_lookup(transformer_frame)
    smart_lookup = _smart_meter_lookup(smart_meter_frame, "ukpn_smart_meter_consumption_substation")
    lv_lookup = _smart_meter_lookup(lv_feeder_frame, "ukpn_smart_meter_consumption_lv_feeder")

    records: list[BaseLoadCalibrationResult] = []
    for _, row in area_frame.iterrows():
        area_id = str(row["secondary_area_id"])
        site_id = _site_id_from_row(row, area_id)
        customer_count = _first_numeric(row, ["customer_count", "uprn_count", "service_terminal_count"])
        transformer_kva = _first_numeric(
            row,
            ["transformer_kva", "onan_kva_total", "synthetic_transformer_kva", "transformer_rating"],
        )
        if transformer_kva is None:
            transformer_kva = transformer_lookup.get(site_id)

        proxy_peak = _proxy_peak_kw(
            customer_count,
            transformer_kva,
            default_kw_per_customer,
            transformer_proxy_cap_fraction,
        )
        area_util_band = _first_present(row, ["utilisation_band", "Utilisation Band"])
        util_evidence = util_lookup.get(site_id) or util_lookup.get(_clean_site_id(area_id))
        util_band = util_evidence["band"] if util_evidence else area_util_band
        util_midpoint = parse_utilisation_band_midpoint(util_band)
        util_peak = (
            transformer_kva * util_midpoint / 100.0
            if transformer_kva is not None and util_midpoint is not None
            else None
        )
        topology_base_peak = _first_numeric(row, ["base_peak_kw", "p_base_kw_total", "base_p_kw_total"])

        smart_evidence = smart_lookup.get(site_id) or lv_lookup.get(site_id)
        if smart_evidence is not None:
            base_peak = smart_evidence["peak_kw"]
            base_mean = smart_evidence["mean_kw"] if smart_evidence["mean_kw"] > 0 else base_peak * 0.45
            quality = "measured"
            measured_claim = True
            proxy_only = False
            source_dataset = smart_evidence["source_dataset"]
            load_shape_source = smart_evidence["source_dataset"]
            caveat = "Privacy-aggregated UKPN smart-meter evidence; not individual customer load."
        elif util_peak is not None and util_peak > 0:
            base_peak = util_peak
            base_mean = base_peak * 0.45
            quality = "ukpn_utilisation_calibrated"
            measured_claim = False
            proxy_only = False
            source_dataset = "ukpn_secondary_site_utilisation"
            load_shape_source = "ukpn_standard_profile_or_simbench_shape_fallback"
            caveat = "Calibrated to UKPN utilisation band and transformer capacity; not measured demand."
        elif topology_base_peak is not None and topology_base_peak > 0:
            base_peak = topology_base_peak
            base_mean = base_peak * 0.45
            quality = "profile_proxy"
            measured_claim = False
            proxy_only = True
            source_dataset = "topology_node_base_load_profile_proxy"
            load_shape_source = "electrical_nodes_p_base_kw_profile_proxy"
            caveat = "Derived from topology node base-load proxy; not measured demand."
        else:
            base_peak = proxy_peak
            base_mean = base_peak * 0.45
            quality = "profile_proxy" if customer_count is not None else "weak_proxy"
            measured_claim = False
            proxy_only = True
            source_dataset = "customer_count_profile_proxy" if customer_count is not None else "weak_default_profile_proxy"
            load_shape_source = "ukpn_standard_profile_or_simbench_shape_fallback"
            caveat = "Profile-only proxy; must not be reported as measured demand."

        alignment_reference_peak = base_peak if smart_evidence is not None else proxy_peak
        alignment_error = _alignment_error(alignment_reference_peak, util_peak)
        scaling_factor = base_peak / max(proxy_peak, 1.0)
        records.append(
            BaseLoadCalibrationResult(
                secondary_area_id=area_id,
                secondary_site_id=site_id,
                base_peak_kw=float(max(base_peak, 0.0)),
                base_mean_kw=float(max(base_mean, 0.0)),
                daily_energy_kwh=float(max(base_mean, 0.0) * 24.0),
                transformer_kva=transformer_kva,
                customer_count=customer_count,
                utilisation_band=None if util_band is None else str(util_band),
                utilisation_midpoint_pct=util_midpoint,
                utilisation_alignment_error=alignment_error,
                evidence_quality=quality,
                base_load_quality=quality,
                source_dataset=source_dataset,
                load_shape_source=load_shape_source,
                scaling_factor=float(scaling_factor),
                measured_load_claim=measured_claim,
                proxy_only=proxy_only,
                caveat=caveat,
            )
        )

    frame = pd.DataFrame([record.to_record() for record in records])
    invalid = set(frame["evidence_quality"]) - VALID_QUALITY_FLAGS
    if invalid:
        raise ValueError(f"Unsupported base-load quality flags: {sorted(invalid)}")
    return frame


def write_base_load_calibration_outputs(
    ukpn_root: Path | str | None = None,
    topology_root: Path | str | None = None,
    report_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build and write the V3 base-load calibration artifacts."""

    project_root = DEFAULT_PROJECT_ROOT
    ukpn_root = Path(ukpn_root) if ukpn_root is not None else project_root / "implementation_root" / "canonical" / "ukpn"
    topology_root = (
        Path(topology_root)
        if topology_root is not None
        else project_root / "data" / "digital_twin_outputs" / "v3" / "topology" / "phase3_9"
    )
    report_dir = (
        Path(report_dir)
        if report_dir is not None
        else project_root / "implementation_root" / "reports" / "scenario_factory_v3"
    )

    area_path = resolve_area_container_path(topology_root)
    paths = {
        "secondary_area_containers": area_path,
        "ukpn_secondary_site_utilisation": _latest_snapshot(
            ukpn_root / "ukpn.network_usage.ukpn_secondary_site_utilisation"
        ),
        "ukpn_smart_meter_consumption_substation": _latest_snapshot(
            ukpn_root / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation"
        ),
        "ukpn_smart_meter_consumption_lv_feeder": _latest_snapshot(
            ukpn_root / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder"
        ),
        "ukpn_secondary_site_transformers": _latest_snapshot(
            ukpn_root / "ukpn.network_infrastructure.ukpn_secondary_site_transformers"
        ),
    }

    area_frame = _read_area_frame(area_path)
    calibration = calibrate_base_loads(
        area_frame=area_frame,
        utilisation_frame=_read_parquet_columns(
            paths["ukpn_secondary_site_utilisation"],
            ["Functional Location", "Utilisation Band", "Source"],
        ),
        smart_meter_frame=_read_parquet_columns(
            paths["ukpn_smart_meter_consumption_substation"],
            [
                "secondary_substation_id",
                "aggregated_device_count_active",
                "total_consumption_active_import",
            ],
        ),
        lv_feeder_frame=_read_parquet_columns(
            paths["ukpn_smart_meter_consumption_lv_feeder"],
            [
                "secondary_substation_id",
                "lv_feeder_id",
                "aggregated_device_count_active",
                "total_consumption_active_import",
            ],
        ),
        transformer_frame=_read_parquet_columns(
            paths["ukpn_secondary_site_transformers"],
            ["Secondary Site Functional Location", "Onan Rating (kVA)"],
        ),
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    calibration.to_parquet(report_dir / "base_load_calibration.parquet", index=False)
    write_report(
        report_dir / "base_load_calibration_report.md",
        render_base_load_calibration_report(calibration, paths),
    )
    return calibration


def render_base_load_calibration_report(
    calibration: pd.DataFrame,
    source_paths: Mapping[str, Path] | None = None,
) -> str:
    quality_counts = (
        calibration["evidence_quality"]
        .value_counts(dropna=False)
        .rename_axis("evidence_quality")
        .reset_index(name="area_count")
    )
    proxy_count = int(calibration["proxy_only"].sum()) if "proxy_only" in calibration else 0
    measured_count = int(calibration["measured_load_claim"].sum()) if "measured_load_claim" in calibration else 0
    alignment = pd.to_numeric(calibration["utilisation_alignment_error"], errors="coerce")
    high_alignment = calibration[alignment > 0.50][
        [
            "secondary_area_id",
            "secondary_site_id",
            "base_peak_kw",
            "transformer_kva",
            "utilisation_band",
            "utilisation_alignment_error",
            "evidence_quality",
        ]
    ].head(25)

    lines = [
        "# Scenario Factory V3 Base Load Calibration",
        "",
        "This report calibrates area base loads from UKPN aggregate evidence where available.",
        "Measured rows use privacy-aggregated UKPN smart-meter evidence, not individual customer demand.",
        "Profile-only rows are flagged as `profile_proxy` or `weak_proxy` and are never reported as measured demand.",
        "The LV topology remains representative; do not claim hidden UKPN LV cable truth.",
        "",
        "## Summary",
        "",
        f"- Areas: {len(calibration)}",
        f"- Smart-meter measured aggregate rows: {measured_count}",
        f"- Proxy-only rows: {proxy_count}",
        f"- Median base peak kW: {float(calibration['base_peak_kw'].median()):.3f}",
        f"- Median utilisation alignment error: {float(alignment.median(skipna=True)):.3f}"
        if alignment.notna().any()
        else "- Median utilisation alignment error: unavailable",
        "",
        "## Evidence Quality Counts",
        "",
        markdown_table(quality_counts, max_rows=20),
        "",
        "## Source Paths",
        "",
    ]
    if source_paths:
        for name, path in source_paths.items():
            lines.append(f"- `{name}`: `{path}`")
    else:
        lines.append("_No source paths supplied._")
    lines.extend(
        [
            "",
            "## High Utilisation Alignment Error Sample",
            "",
            markdown_table(high_alignment, max_rows=25),
            "",
            "## Output Caveats",
            "",
            "- `measured` means privacy-aggregated UKPN smart-meter aggregate evidence was available.",
            "- `ukpn_utilisation_calibrated` means transformer capacity and UKPN utilisation band evidence were available.",
            "- `profile_proxy` and `weak_proxy` rows must not be described as observed or measured demand.",
            "- ESQCR/statutory voltage checks are kept separate from this base-load magnitude calibration.",
        ]
    )
    return "\n".join(lines)


def resolve_area_container_path(topology_root: Path) -> Path:
    direct = topology_root / "secondary_area_containers.parquet"
    if direct.exists():
        return direct
    direct_inventory = topology_root / "area_inventory.parquet"
    if direct_inventory.exists():
        return direct_inventory
    direct_nodes = topology_root / "electrical_nodes.parquet"
    if direct_nodes.exists():
        return direct_nodes
    preferred = topology_root / "snapshot=phase39_4_high_ev_repair_010" / "secondary_area_containers.parquet"
    if preferred.exists():
        return preferred
    candidates = sorted(
        topology_root.glob("snapshot=*/secondary_area_containers.parquet"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            topology_root.glob("snapshot=*/area_inventory.parquet"),
            key=lambda path: (_parquet_num_rows(path), path.stat().st_mtime),
            reverse=True,
        )
    if not candidates:
        candidates = sorted(
            topology_root.glob("snapshot=*/electrical_nodes.parquet"),
            key=lambda path: (_parquet_num_rows(path), path.stat().st_mtime),
            reverse=True,
        )
    if not candidates:
        raise FileNotFoundError(
            f"No secondary_area_containers.parquet, area_inventory.parquet, or electrical_nodes.parquet found under {topology_root}"
        )
    return candidates[0]


def _read_area_frame(path: Path) -> pd.DataFrame:
    if path.name == "electrical_nodes.parquet":
        return _area_frame_from_electrical_nodes(path)
    return _read_parquet_columns(
        path,
        [
            "secondary_area_id",
            "secondary_site_id",
            "onan_kva_total",
            "transformer_rating",
            "customer_count",
            "uprn_count",
            "service_terminal_count",
            "utilisation_band",
        ],
    )


def _area_frame_from_electrical_nodes(path: Path) -> pd.DataFrame:
    columns = [
        "secondary_area_id",
        "p_base_kw",
        "base_p_kw",
        "customer_count_proxy",
        "assigned_customer_count_proxy",
        "uprn_count_proxy",
        "assigned_uprn_count",
        "building_count_proxy",
        "assigned_building_count",
    ]
    nodes = _read_parquet_columns(path, columns)
    if nodes.empty or "secondary_area_id" not in nodes.columns:
        return pd.DataFrame(columns=["secondary_area_id"])
    frame = nodes.copy()
    for column in columns:
        if column != "secondary_area_id" and column not in frame.columns:
            frame[column] = 0.0
    for column in columns:
        if column != "secondary_area_id":
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["_base_kw"] = frame[["p_base_kw", "base_p_kw"]].max(axis=1)
    frame["_customer_count"] = frame[["customer_count_proxy", "assigned_customer_count_proxy"]].max(axis=1)
    frame["_uprn_count"] = frame[["uprn_count_proxy", "assigned_uprn_count"]].max(axis=1)
    frame["_building_count"] = frame[["building_count_proxy", "assigned_building_count"]].max(axis=1)
    grouped = (
        frame.groupby("secondary_area_id", dropna=True)
        .agg(
            base_peak_kw=("_base_kw", "sum"),
            customer_count=("_customer_count", "sum"),
            uprn_count=("_uprn_count", "sum"),
            service_terminal_count=("_building_count", "sum"),
        )
        .reset_index()
    )
    grouped["secondary_site_id"] = grouped["secondary_area_id"].astype(str)
    return grouped


def _latest_snapshot(dataset_root: Path) -> Path:
    if dataset_root.exists() and dataset_root.name.startswith("snapshot="):
        return dataset_root
    candidates = sorted(dataset_root.glob("snapshot=*"), key=lambda path: path.name, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No snapshot directory found under {dataset_root}")
    return candidates[0]


def _read_parquet_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    available = set(_parquet_columns(path))
    selected = [column for column in columns if column in available]
    if not selected:
        return pd.DataFrame()
    return pd.read_parquet(path, columns=selected)


def _parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.ParquetDataset(path).schema.names)


def _parquet_num_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq

        metadata = pq.ParquetFile(path).metadata
        return int(metadata.num_rows) if metadata is not None else -1
    except Exception:
        return -1


def _utilisation_lookup(frame: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if frame is None or frame.empty:
        return {}
    key_col = _first_column(frame, ["secondary_site_id", "secondary_area_id", "Functional Location", "functionallocation"])
    value_col = _first_column(frame, ["Utilisation Band", "utilisation_band"])
    if key_col is None or value_col is None:
        return {}
    source_col = _first_column(frame, ["Source", "source"])
    lookup: dict[str, dict[str, object]] = {}
    for _, row in frame[[col for col in [key_col, value_col, source_col] if col is not None]].iterrows():
        key = _clean_site_id(row[key_col])
        midpoint = parse_utilisation_band_midpoint(row[value_col])
        if not key or midpoint is None:
            continue
        lookup.setdefault(
            key,
            {
                "band": row[value_col],
                "midpoint_pct": midpoint,
                "source": None if source_col is None else row[source_col],
            },
        )
    return lookup


def _transformer_lookup(frame: pd.DataFrame | None) -> dict[str, float]:
    if frame is None or frame.empty:
        return {}
    key_col = _first_column(frame, ["Secondary Site Functional Location", "secondary_site_id", "functionallocation"])
    rating_col = _first_column(frame, ["Onan Rating (kVA)", "onanrating", "transformer_kva"])
    if key_col is None or rating_col is None:
        return {}
    view = frame[[key_col, rating_col]].copy()
    view["_site_id"] = view[key_col].map(_clean_site_id)
    view["_rating_kva"] = view[rating_col].map(_numeric_from_text)
    view = view.dropna(subset=["_site_id", "_rating_kva"])
    return view.groupby("_site_id")["_rating_kva"].sum().to_dict()


def _smart_meter_lookup(frame: pd.DataFrame | None, source_dataset: str) -> dict[str, dict[str, float | str]]:
    if frame is None or frame.empty:
        return {}
    key_col = _first_column(frame, ["secondary_substation_id", "secondary_site_id", "Functional Location"])
    if key_col is None:
        return {}

    peak_col = _first_column(frame, ["base_peak_kw", "peak_kw"])
    mean_col = _first_column(frame, ["base_mean_kw", "mean_kw"])
    if peak_col is not None:
        view = frame[[col for col in [key_col, peak_col, mean_col] if col is not None]].copy()
        view["_site_id"] = view[key_col].map(_clean_site_id)
        view["_peak_kw"] = pd.to_numeric(view[peak_col], errors="coerce")
        view["_mean_kw"] = pd.to_numeric(view[mean_col], errors="coerce") if mean_col else view["_peak_kw"] * 0.45
        summary = view.groupby("_site_id", dropna=True).agg(peak_kw=("_peak_kw", "max"), mean_kw=("_mean_kw", "mean"))
    else:
        value_col = _first_column(frame, ["total_consumption_active_import", "secondary_consumption_active_import"])
        if value_col is None:
            return {}
        view = frame.copy()
        view["_site_id"] = view[key_col].map(_clean_site_id)
        view["_active_import"] = pd.to_numeric(view[value_col], errors="coerce")
        feeder_col = _first_column(view, ["lv_feeder_id", "feeder_id"])
        if feeder_col is not None:
            per_feeder = view.groupby(["_site_id", feeder_col], dropna=True)["_active_import"].agg(["max", "mean"])
            summary = per_feeder.groupby("_site_id").sum()
        else:
            summary = view.groupby("_site_id", dropna=True)["_active_import"].agg(["max", "mean"])
        summary = summary.rename(columns={"max": "peak_kw", "mean": "mean_kw"}) * SMART_METER_HALF_HOUR_WH_TO_KW

    return {
        str(site_id): {
            "peak_kw": float(row["peak_kw"]),
            "mean_kw": float(row["mean_kw"]),
            "source_dataset": source_dataset,
        }
        for site_id, row in summary.dropna(subset=["peak_kw"]).iterrows()
        if np.isfinite(float(row["peak_kw"])) and float(row["peak_kw"]) > 0
    }


def _proxy_peak_kw(
    customer_count: float | None,
    transformer_kva: float | None,
    default_kw_per_customer: float,
    transformer_cap_fraction: float,
) -> float:
    if customer_count is None or customer_count <= 0:
        peak = max(1.0, default_kw_per_customer)
    else:
        peak = max(1.0, customer_count * default_kw_per_customer)
    if transformer_kva is not None and transformer_kva > 0:
        peak = min(peak, transformer_kva * transformer_cap_fraction)
    return float(peak)


def _alignment_error(base_peak_kw: float, utilisation_peak_kw: float | None) -> float | None:
    if utilisation_peak_kw is None or utilisation_peak_kw <= 0:
        return None
    return float(abs(base_peak_kw - utilisation_peak_kw) / max(utilisation_peak_kw, 1.0))


def _site_id_from_row(row: pd.Series, area_id: str) -> str:
    for column in ["secondary_site_id", "site_id", "secondary_substation_id"]:
        if column in row.index and pd.notna(row[column]) and str(row[column]).strip():
            return _clean_site_id(row[column])
    return _clean_site_id(area_id)


def _clean_site_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    return text


def _first_column(frame: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower = {column.lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _first_numeric(row: pd.Series, candidates: Sequence[str]) -> float | None:
    for column in candidates:
        if column in row.index:
            value = _numeric_from_text(row[column])
            if value is not None:
                return value
    return None


def _first_present(row: pd.Series, candidates: Sequence[str]) -> object | None:
    for column in candidates:
        if column in row.index and pd.notna(row[column]) and str(row[column]).strip():
            return row[column]
    return None


def _numeric_from_text(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    if not match:
        return None
    numeric = float(match.group(0))
    return numeric if np.isfinite(numeric) else None
