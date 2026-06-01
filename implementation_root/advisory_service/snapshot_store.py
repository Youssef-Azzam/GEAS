from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

from .audit_log import hash_payload

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID, demo_snapshot_payload
from .reason_codes import FORBIDDEN_RUNTIME_COLUMNS, LEAKAGE_BLOCKED, SNAPSHOT_NOT_FOUND
from .schemas import HORIZON_STEPS


class SnapshotNotFoundError(LookupError):
    def __init__(self, snapshot_id: str, area_id: str) -> None:
        super().__init__(f"{SNAPSHOT_NOT_FOUND}: snapshot_id={snapshot_id} area_id={area_id}")
        self.error_code = SNAPSHOT_NOT_FOUND
        self.snapshot_id = snapshot_id
        self.area_id = area_id


class GridSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str
    area_id: str
    data_manifest_id: str
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    base_load_kw_by_step: list[float]
    existing_ev_kw_by_step: list[float] = Field(default_factory=lambda: [0.0] * HORIZON_STEPS)
    thermal_capacity_kw: float = Field(default=140.0, gt=0.0)
    training_support: dict[str, Any] = Field(default_factory=dict)
    source_kind: str = "demo"

    @field_validator("base_load_kw_by_step", "existing_ev_kw_by_step")
    @classmethod
    def validate_48_values(cls, value: list[float]) -> list[float]:
        if len(value) != HORIZON_STEPS:
            raise ValueError(f"expected {HORIZON_STEPS} profile values")
        return value

    def leakage_columns(self) -> set[str]:
        keys: set[str] = set()
        for row in [*self.nodes, *self.edges]:
            keys.update(str(key) for key in row)
        return keys & FORBIDDEN_RUNTIME_COLUMNS

    def runtime_input_payload(self) -> dict[str, Any]:
        def clean(row: dict[str, Any]) -> dict[str, Any]:
            return {key: value for key, value in row.items() if key not in FORBIDDEN_RUNTIME_COLUMNS}

        return {
            "snapshot_id": self.snapshot_id,
            "area_id": self.area_id,
            "data_manifest_id": self.data_manifest_id,
            "nodes": [clean(row) for row in self.nodes],
            "edges": [clean(row) for row in self.edges],
            "base_load_kw_by_step": list(self.base_load_kw_by_step),
            "existing_ev_kw_by_step": list(self.existing_ev_kw_by_step),
            "thermal_capacity_kw": self.thermal_capacity_kw,
            "training_support": dict(self.training_support),
        }

    def summary(self, *, source_kind: str | None = None) -> dict[str, Any]:
        payload = self.runtime_input_payload()
        topology_hash = hash_payload({"nodes": payload["nodes"], "edges": payload["edges"]})[:16]
        profile_hash = hash_payload(
            {
                "base": payload["base_load_kw_by_step"],
                "existing_ev": payload["existing_ev_kw_by_step"],
            }
        )[:16]
        return {
            "snapshot_id": self.snapshot_id,
            "area_id": self.area_id,
            "data_manifest_id": self.data_manifest_id,
            "horizon_steps": HORIZON_STEPS,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "thermal_capacity_kw": self.thermal_capacity_kw,
            "topology_hash": topology_hash,
            "profile_hash": profile_hash,
            "source_kind": source_kind or self.source_kind,
        }


class SnapshotStore:
    def __init__(self, snapshots: dict[tuple[str, str], GridSnapshot] | None = None) -> None:
        self._snapshots = snapshots or {}
        self._lazy_training_manifest: dict[str, Any] | None = None
        self._lazy_manifest_dir: Path | None = None
        self._lazy_sequence_rows_by_id: dict[str, dict[str, Any]] = {}

    @classmethod
    def demo(cls) -> "SnapshotStore":
        snapshot = GridSnapshot.model_validate(demo_snapshot_payload())
        return cls({(DEMO_SNAPSHOT_ID, DEMO_AREA_ID): snapshot})

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        include_demo: bool = True,
        max_snapshots: int = 8,
    ) -> "SnapshotStore":
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        store = cls.demo() if include_demo else cls()
        if "runtime_snapshots" in manifest or "snapshots" in manifest:
            for payload in manifest.get("runtime_snapshots") or manifest.get("snapshots") or []:
                snapshot_payload = _load_runtime_snapshot_payload(payload, manifest_path.parent)
                snapshot_payload.setdefault("source_kind", "runtime_manifest")
                snapshot = GridSnapshot.model_validate(snapshot_payload)
                _reject_leakage(snapshot)
                store.put(snapshot)
            return store
        if "balanced_temporal_sequence_manifest" in manifest:
            sequence_rows = _sequence_rows_from_training_manifest(manifest, manifest_path.parent)
            store._lazy_training_manifest = manifest
            store._lazy_manifest_dir = manifest_path.parent
            store._lazy_sequence_rows_by_id = {
                str(row.get("sequence_id")): row
                for row in sequence_rows
                if row.get("sequence_id") is not None
            }
            for snapshot in _snapshots_from_training_manifest(
                manifest,
                manifest_path.parent,
                max_snapshots=max_snapshots,
                sequence_rows=sequence_rows,
            ):
                _reject_leakage(snapshot)
                store.put(snapshot)
            return store
        raise ValueError(f"unsupported snapshot manifest format: {manifest_path}")

    def load(self, snapshot_id: str, area_id: str) -> GridSnapshot:
        snapshot = self._snapshots.get((snapshot_id, area_id))
        if snapshot is None:
            snapshot = self._load_lazy_sequence_snapshot(snapshot_id)
            if snapshot is not None and snapshot.area_id != area_id:
                snapshot = None
        if snapshot is None:
            raise SnapshotNotFoundError(snapshot_id, area_id)
        return snapshot

    def put(self, snapshot: GridSnapshot) -> None:
        self._snapshots[(snapshot.snapshot_id, snapshot.area_id)] = snapshot

    def list(self) -> list[GridSnapshot]:
        return sorted(self._snapshots.values(), key=lambda item: (item.area_id, item.snapshot_id))

    def get(self, snapshot_id: str, area_id: str | None = None) -> GridSnapshot | None:
        if area_id is not None:
            snapshot = self._snapshots.get((snapshot_id, area_id))
            if snapshot is not None:
                return snapshot
            snapshot = self._load_lazy_sequence_snapshot(snapshot_id)
            if snapshot is not None and snapshot.area_id == area_id:
                return snapshot
            return None
        matches = [snapshot for (known_id, _), snapshot in self._snapshots.items() if known_id == snapshot_id]
        if len(matches) == 1:
            return matches[0]
        return self._load_lazy_sequence_snapshot(snapshot_id) if not matches else None

    def _load_lazy_sequence_snapshot(self, snapshot_id: str) -> GridSnapshot | None:
        if not self._lazy_training_manifest or self._lazy_manifest_dir is None:
            return None
        row = self._lazy_sequence_rows_by_id.get(str(snapshot_id))
        if not row:
            return None
        snapshot = _snapshot_from_sequence_row(row, self._lazy_training_manifest, self._lazy_manifest_dir)
        _reject_leakage(snapshot)
        self.put(snapshot)
        return snapshot


def _load_runtime_snapshot_payload(payload: dict[str, Any], manifest_dir: Path) -> dict[str, Any]:
    if "payload_path" not in payload:
        return dict(payload)
    payload_path = Path(payload["payload_path"])
    if not payload_path.is_absolute():
        payload_path = manifest_dir / payload_path
    loaded = json.loads(payload_path.read_text(encoding="utf-8"))
    overrides = {key: value for key, value in payload.items() if key != "payload_path"}
    return {**loaded, **overrides}


def _snapshots_from_training_manifest(
    manifest: dict[str, Any],
    manifest_dir: Path,
    *,
    max_snapshots: int,
    sequence_rows: list[dict[str, Any]] | None = None,
) -> list[GridSnapshot]:
    snapshots: list[GridSnapshot] = []
    seen: set[tuple[str, str]] = set()
    rows = sequence_rows if sequence_rows is not None else _sequence_rows_from_training_manifest(manifest, manifest_dir)
    for row in rows[: max_snapshots * 6]:
        if len(snapshots) >= max_snapshots:
            break
        try:
            snapshot = _snapshot_from_sequence_row(row, manifest, manifest_dir)
        except Exception:
            continue
        key = (snapshot.snapshot_id, snapshot.area_id)
        if key in seen:
            continue
        seen.add(key)
        snapshots.append(snapshot)
    if not snapshots:
        print("WARNING: no runtime-safe snapshots could be discovered; continuing with registered demo/runtime snapshots.")
    return snapshots


def _sequence_rows_from_training_manifest(manifest: dict[str, Any], manifest_dir: Path) -> list[dict[str, Any]]:
    if not (manifest.get("accepted_for_notebook30") and manifest.get("accepted_for_notebook36")):
        raise ValueError("training manifest is not accepted for runtime snapshot discovery")
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - dependency exists in project env
        raise RuntimeError("pandas is required for training-manifest snapshot discovery") from exc

    sequence_manifest_path = _resolve_path(manifest["balanced_temporal_sequence_manifest"], manifest_dir)
    sequences = pd.read_parquet(sequence_manifest_path)
    if "expected_steps" in sequences.columns:
        sequences = sequences[sequences["expected_steps"].fillna(HORIZON_STEPS).astype(int) == HORIZON_STEPS]
    if "step_count" in sequences.columns:
        sequences = sequences[sequences["step_count"].fillna(HORIZON_STEPS).astype(int) == HORIZON_STEPS]
    if "sequence_valid_for_training" in sequences.columns:
        sequences = sequences[sequences["sequence_valid_for_training"].fillna(False).astype(bool)]
    return sequences.to_dict(orient="records")


def _snapshot_from_sequence_row(row: dict[str, Any], manifest: dict[str, Any], manifest_dir: Path) -> GridSnapshot:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pandas is required for training-manifest snapshot discovery") from exc

    area_id = str(row["secondary_area_id"])
    scenario_id = str(row["scenario_id"])
    scenario_root = _resolve_path(str(row["scenario_root_path"]), manifest_dir)
    topology_root = _resolve_path(str(row["topology_root_path"]), manifest_dir)
    nodes_frame = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges_frame = pd.read_parquet(topology_root / "electrical_edges.parquet")
    injections_frame = pd.read_parquet(scenario_root / "injection_timeseries.parquet")

    nodes_frame = nodes_frame[nodes_frame["secondary_area_id"] == area_id].copy()
    edges_frame = edges_frame[edges_frame["secondary_area_id"] == area_id].copy()
    injections_frame = injections_frame[
        (injections_frame["secondary_area_id"] == area_id) & (injections_frame["scenario_id"] == scenario_id)
    ].copy()
    if nodes_frame.empty or edges_frame.empty or injections_frame.empty:
        raise ValueError("manifest row does not contain runtime-safe topology/injection inputs")

    topology_candidate_id = _first_non_empty(nodes_frame.get("topology_candidate_id"))
    if topology_candidate_id and "topology_candidate_id" in edges_frame.columns:
        edges_frame = edges_frame[edges_frame["topology_candidate_id"] == topology_candidate_id]
    if topology_candidate_id and "topology_candidate_id" in nodes_frame.columns:
        nodes_frame = nodes_frame[nodes_frame["topology_candidate_id"] == topology_candidate_id]

    nodes = _runtime_nodes(nodes_frame.to_dict(orient="records"), edges_frame.to_dict(orient="records"))
    node_ids = {node["node_id"] for node in nodes}
    edges = [
        _runtime_edge(raw)
        for raw in edges_frame.to_dict(orient="records")
        if str(raw.get("from_node_id")) in node_ids and str(raw.get("to_node_id")) in node_ids
    ]
    if not edges:
        raise ValueError("manifest row has no connected runtime-safe edges")

    base_profile, existing_ev_profile = _profiles_from_injections(injections_frame)
    scenario = _scenario_row(scenario_root, scenario_id)
    thermal_capacity_kw = _thermal_capacity(base_profile, existing_ev_profile, scenario)
    max_ev_kw = float(scenario.get("total_ev_peak_kw") or max(existing_ev_profile or [0.0]) or 0.0)
    return GridSnapshot(
        snapshot_id=str(row.get("sequence_id") or hash_payload({"scenario_id": scenario_id})[:16]),
        area_id=area_id,
        data_manifest_id=str(manifest.get("dataset_name") or "accepted_training_manifest"),
        nodes=nodes,
        edges=edges,
        base_load_kw_by_step=base_profile,
        existing_ev_kw_by_step=existing_ev_profile,
        thermal_capacity_kw=thermal_capacity_kw,
        training_support={
            "area_ids": [area_id],
            "max_ev_kw": max(max_ev_kw, max(existing_ev_profile or [0.0])),
            "source_manifest_kind": "accepted_training_manifest",
            "scenario_family": row.get("scenario_family"),
            "scenario_id": scenario_id,
        },
        source_kind="accepted_training_manifest",
    )


def _runtime_nodes(raw_nodes: list[dict[str, Any]], raw_edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    depths = _node_depths(raw_nodes, raw_edges)
    nodes: list[dict[str, Any]] = []
    for raw in raw_nodes:
        node_id = str(raw.get("electrical_node_id") or raw.get("node_id"))
        nodes.append(
            {
                "node_id": node_id,
                "node_type": str(raw.get("node_type") or raw.get("bus_role") or "load_bus"),
                "base_p_kw": _float(raw.get("p_base_kw") if "p_base_kw" in raw else raw.get("base_p_kw")),
                "base_q_kvar": _float(raw.get("q_base_kvar") if "q_base_kvar" in raw else raw.get("base_q_kvar")),
                "depth_to_root": float(depths.get(node_id, 0)),
                "path_r_ohm_to_root": 0.0,
                "path_x_ohm_to_root": 0.0,
                "station_id": _none_or_str(raw.get("station_id")),
            }
        )
    return nodes


def _runtime_edge(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "edge_id": str(raw.get("electrical_edge_id") or raw.get("edge_id")),
        "from_node_id": str(raw.get("from_node_id")),
        "to_node_id": str(raw.get("to_node_id")),
        "edge_type": str(raw.get("edge_type") or raw.get("element_type") or "line"),
        "length_km": _float(raw.get("length_km") if "length_km" in raw else _float(raw.get("length_m")) / 1000.0),
        "r_ohm_per_km": _float(raw.get("r_ohm_per_km")),
        "x_ohm_per_km": _float(raw.get("x_ohm_per_km")),
        "max_i_ka": _float(raw.get("max_i_ka")),
    }


def _profiles_from_injections(injections_frame: Any) -> tuple[list[float], list[float]]:
    frame = injections_frame.copy()
    frame["injection_type_normalized"] = frame["injection_type"].astype(str).str.lower()
    base = frame[frame["injection_type_normalized"].str.contains("base")]
    ev = frame[frame["injection_type_normalized"].str.contains("ev")]
    base_profile = _step_profile(base)
    ev_profile = _step_profile(ev)
    if len(base_profile) != HORIZON_STEPS or len(ev_profile) != HORIZON_STEPS:
        raise ValueError("runtime injection profile is not 48-step")
    return base_profile, ev_profile


def _step_profile(frame: Any) -> list[float]:
    grouped = frame.groupby("time_index")["p_kw"].sum() if not frame.empty else {}
    profile: list[float] = []
    for step in range(HORIZON_STEPS):
        try:
            value = grouped.loc[step]
        except Exception:
            value = 0.0
        profile.append(round(float(value), 6))
    return profile


def _scenario_row(scenario_root: Path, scenario_id: str) -> dict[str, Any]:
    path = scenario_root / "scenarios.parquet"
    if not path.exists():
        return {}
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
        match = frame[frame["scenario_id"] == scenario_id]
        if match.empty:
            return {}
        return match.iloc[0].to_dict()
    except Exception:
        return {}


def _thermal_capacity(base_profile: list[float], ev_profile: list[float], scenario: dict[str, Any]) -> float:
    scenario_capacity = _float(scenario.get("base_peak_kw")) + _float(scenario.get("pcc_headroom_kw"))
    observed_peak = max(base_profile[i] + ev_profile[i] for i in range(HORIZON_STEPS))
    return round(max(scenario_capacity, observed_peak * 1.25, 1.0), 6)


def _node_depths(raw_nodes: list[dict[str, Any]], raw_edges: list[dict[str, Any]]) -> dict[str, int]:
    node_ids = [str(raw.get("electrical_node_id") or raw.get("node_id")) for raw in raw_nodes]
    source = next(
        (
            node_id
            for node_id, raw in zip(node_ids, raw_nodes, strict=True)
            if "transformer" in str(raw.get("node_type") or raw.get("bus_role") or "").lower()
        ),
        node_ids[0] if node_ids else "",
    )
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for raw in raw_edges:
        from_node = str(raw.get("from_node_id"))
        to_node = str(raw.get("to_node_id"))
        if from_node in adjacency and to_node in adjacency:
            adjacency[from_node].append(to_node)
            adjacency[to_node].append(from_node)
    depths = {source: 0}
    queue: deque[str] = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, []):
            if neighbor not in depths:
                depths[neighbor] = depths[node] + 1
                queue.append(neighbor)
    return depths


def _reject_leakage(snapshot: GridSnapshot) -> None:
    leakage = snapshot.leakage_columns()
    if leakage:
        raise ValueError(f"{LEAKAGE_BLOCKED}: forbidden runtime columns {sorted(leakage)}")


def _resolve_path(value: str, base_dir: Path) -> Path:
    text = str(value)
    path = Path(text)
    try:
        if path.is_absolute() and path.exists():
            return path
    except OSError:
        pass

    repo_root = _repo_root_from_manifest_dir(base_dir)
    normalized = text.replace("\\", "/")
    is_windows_absolute = len(normalized) >= 3 and normalized[1] == ":" and normalized[2] == "/"
    candidates: list[Path] = []

    if path.is_absolute() and not is_windows_absolute:
        candidates.append(path)

    for anchor in ("data/", "outputs/", "implementation_root/", "dashboard/"):
        index = normalized.find(anchor)
        if index >= 0:
            candidates.append(repo_root / normalized[index:])

    if is_windows_absolute:
        candidates.append(repo_root / normalized[3:])

    if not path.is_absolute() and not is_windows_absolute:
        candidates.append(base_dir / path)
    if normalized != text and not is_windows_absolute:
        candidates.append(base_dir / normalized)

    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate
        except OSError:
            continue
    if not candidates:
        return base_dir / path
    return candidates[0]


def _repo_root_from_manifest_dir(base_dir: Path) -> Path:
    resolved = base_dir.resolve()
    parts = resolved.parts
    if "data" in parts:
        return Path(*parts[: parts.index("data")])
    return resolved


def _first_non_empty(values: Any) -> str | None:
    if values is None:
        return None
    for value in values:
        if value is not None and str(value) and str(value).lower() != "nan":
            return str(value)
    return None


def _float(value: Any) -> float:
    try:
        if value is None or str(value).lower() == "nan":
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _none_or_str(value: Any) -> str | None:
    if value is None or str(value).lower() in {"", "nan", "none"}:
        return None
    return str(value)
