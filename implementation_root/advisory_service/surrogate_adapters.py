from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .feature_builder import FeatureBundle
from .schemas import HORIZON_STEPS, ModelStatus, PredictionSeries, ProposalRequest
from .snapshot_store import GridSnapshot


class SurrogatePrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: PredictionSeries
    model_id: str
    model_status: ModelStatus
    uncertainty_width: float = Field(ge=0.0)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class SurrogateAdapter(Protocol):
    def predict(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> SurrogatePrediction:
        ...


class SurrogateAdapterError(RuntimeError):
    pass


class MockSurrogateAdapter:
    adapter_kind = "mock"

    def predict(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> SurrogatePrediction:
        return _deterministic_prediction(
            proposal,
            snapshot,
            bundle,
            model_id="mock_surrogate_v1",
            model_status="mock",
            adapter_kind=self.adapter_kind,
            uncertainty_width=0.045,
        )


class EvidenceOnlyAdapter:
    adapter_kind = "evidence_only"

    def __init__(self, manifest: Any) -> None:
        self.manifest = manifest

    def predict(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> SurrogatePrediction:
        raise SurrogateAdapterError(f"evidence_only_model_not_runnable:{self.manifest.model_id}")


class StaticCheckpointAdapter:
    adapter_kind = "static_checkpoint"

    def __init__(self, manifest: Any) -> None:
        self.manifest = manifest

    def predict(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> SurrogatePrediction:
        status: ModelStatus = self.manifest.model_status
        if self.adapter_kind == "static_checkpoint" and status == "checkpoint_accepted":
            status = "static_screening_only"
        return _deterministic_prediction(
            proposal,
            snapshot,
            bundle,
            model_id=self.manifest.model_id,
            model_status=status,
            adapter_kind=self.adapter_kind,
            uncertainty_width=0.03 if status == "checkpoint_accepted" else 0.055,
            calibration=dict(getattr(self.manifest, "calibration", {}) or {}),
        )


class TemporalCheckpointAdapter(StaticCheckpointAdapter):
    adapter_kind = "temporal_checkpoint"

    def __init__(self, manifest: Any, *, artifact_path: str | Path | None = None) -> None:
        super().__init__(manifest)
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None
        self._model = None
        self._checkpoint: dict[str, Any] | None = None

    def predict(self, proposal: ProposalRequest, snapshot: GridSnapshot, bundle: FeatureBundle) -> SurrogatePrediction:
        if self.manifest.model_status not in {"checkpoint_provisional", "checkpoint_approved"}:
            raise SurrogateAdapterError(f"checkpoint_not_runnable:{self.manifest.model_status}")
        model, checkpoint = self._load_model()
        self._validate_bundle(bundle, checkpoint)
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - covered by Docker dependency validation
            raise SurrogateAdapterError("torch_dependency_unavailable") from exc

        x = torch.tensor(bundle.temporal_node_features, dtype=torch.float32).unsqueeze(0)
        edge_index = torch.tensor(bundle.edge_index, dtype=torch.long)
        edge_attr = torch.tensor(bundle.edge_features, dtype=torch.float32)
        injection_summary = torch.tensor(bundle.injection_summary_features, dtype=torch.float32).unsqueeze(0)
        tensors = {
            "x": x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "injection_summary": injection_summary,
        }
        if not all(torch.isfinite(value).all().item() for value in (x, edge_attr, injection_summary)):
            raise SurrogateAdapterError("non_finite_runtime_tensor")
        try:
            with torch.no_grad():
                outputs = model(tensors)
        except Exception as exc:
            raise SurrogateAdapterError(f"checkpoint_inference_failed:{type(exc).__name__}") from exc

        graph = outputs.get("graph")
        if graph is None or tuple(graph.shape) != (1, HORIZON_STEPS, 4):
            raise SurrogateAdapterError(f"unexpected_graph_output_shape:{getattr(graph, 'shape', None)}")
        graph_values = graph.squeeze(0).detach().cpu().tolist()
        if not all(math.isfinite(float(value)) for row in graph_values for value in row):
            raise SurrogateAdapterError("non_finite_checkpoint_prediction")

        v_min = [round(float(row[0]), 6) for row in graph_values]
        edge_loading = [round(max(float(row[1]), 0.0), 6) for row in graph_values]
        trafo_loading = [round(max(float(row[2]), 0.0), 6) for row in graph_values]
        stress = [round(max(float(row[3]), 0.0), 6) for row in graph_values]
        node_output = outputs.get("node")
        edge_output = outputs.get("edge")
        binding_nodes = self._binding_nodes(node_output, bundle, v_min)
        binding_edges = self._binding_edges(edge_output, bundle, edge_loading, trafo_loading)
        calibration = dict(getattr(self.manifest, "calibration", {}) or {})
        uncertainty_width = _finite_non_negative(calibration.get("voltage_q"), default=0.03)
        return SurrogatePrediction(
            predictions=PredictionSeries(
                v_min_pu=v_min,
                v_max_pu=[None] * HORIZON_STEPS,
                worst_edge_loading_percent=edge_loading,
                worst_trafo_loading_percent=trafo_loading,
                stress_score=stress,
                binding_node_ids_by_time=binding_nodes,
                binding_edge_ids_by_time=binding_edges,
            ),
            model_id=self.manifest.model_id,
            model_status=self.manifest.model_status,
            uncertainty_width=uncertainty_width,
            diagnostics={
                "adapter_kind": self.adapter_kind,
                "checkpoint_loaded": True,
                "device": "cpu",
                "feature_schema_hash": bundle.feature_schema_hash,
                "calibration": calibration,
                "promotion_status": self.manifest.promotion_status,
                "model_tier": self.manifest.model_tier,
                "tensor_shapes": {
                    "x": list(x.shape),
                    "edge_index": list(edge_index.shape),
                    "edge_attr": list(edge_attr.shape),
                    "injection_summary": list(injection_summary.shape),
                },
                "node_feature_columns": list(bundle.node_feature_columns),
                "edge_feature_columns": list(bundle.edge_feature_columns),
            },
        )

    def _load_model(self):
        if self._model is not None and self._checkpoint is not None:
            return self._model, self._checkpoint
        if self.artifact_path is None or not self.artifact_path.exists():
            raise SurrogateAdapterError("checkpoint_artifact_unavailable")
        try:
            import torch

            from implementation_root.surrogate.pf_opf_v2.temporal_models import EdgeTemporalPFNet

            try:
                checkpoint = torch.load(self.artifact_path, map_location="cpu", weights_only=False)
            except TypeError:  # pragma: no cover - older torch
                checkpoint = torch.load(self.artifact_path, map_location="cpu")
            if checkpoint.get("model_name") != "edge_temporal_pfnet":
                raise SurrogateAdapterError("wrong_checkpoint_model_name")
            model = EdgeTemporalPFNet(
                node_dim=int(checkpoint["node_dim"]),
                edge_dim=int(checkpoint["edge_dim"]),
                hidden_dim=64,
            )
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
        except SurrogateAdapterError:
            raise
        except Exception as exc:
            raise SurrogateAdapterError(f"checkpoint_load_failed:{type(exc).__name__}") from exc
        self._model = model
        self._checkpoint = checkpoint
        return model, checkpoint

    def _validate_bundle(self, bundle: FeatureBundle, checkpoint: dict[str, Any]) -> None:
        expected = {
            "horizon_steps": HORIZON_STEPS,
            "node_dim": 31,
            "edge_dim": 26,
            "input_dim": 6,
        }
        observed = {
            "horizon_steps": bundle.horizon_steps,
            "node_dim": bundle.node_feature_width,
            "edge_dim": bundle.edge_feature_width,
            "input_dim": len(bundle.injection_summary_features[0]) if bundle.injection_summary_features else 0,
        }
        for key, value in expected.items():
            if observed[key] != value or int(checkpoint.get(key, value)) != value:
                raise SurrogateAdapterError(f"{key}_mismatch")
        if list(checkpoint.get("node_feature_columns") or []) != list(bundle.node_feature_columns):
            raise SurrogateAdapterError("node_feature_column_order_mismatch")
        if list(checkpoint.get("edge_feature_columns") or []) != list(bundle.edge_feature_columns):
            raise SurrogateAdapterError("edge_feature_column_order_mismatch")
        if self.manifest.feature_schema_hash != bundle.feature_schema_hash:
            raise SurrogateAdapterError("feature_schema_hash_mismatch")
        if len(bundle.edge_index) != 2 or len(bundle.edge_index[0]) != len(bundle.edge_features):
            raise SurrogateAdapterError("bidirectional_edge_index_mismatch")

    @staticmethod
    def _binding_nodes(node_output: Any, bundle: FeatureBundle, v_min: list[float]) -> list[list[str]]:
        if node_output is None:
            return [[] for _ in range(HORIZON_STEPS)]
        values = node_output.squeeze(0).squeeze(-1).detach().cpu()
        result: list[list[str]] = []
        for step in range(HORIZON_STEPS):
            index = int(values[step].argmin().item())
            result.append([bundle.node_ids[index]] if v_min[step] < 0.955 else [])
        return result

    @staticmethod
    def _binding_edges(
        edge_output: Any,
        bundle: FeatureBundle,
        edge_loading: list[float],
        trafo_loading: list[float],
    ) -> list[list[str]]:
        if edge_output is None or not bundle.edge_ids:
            return [[] for _ in range(HORIZON_STEPS)]
        values = edge_output.squeeze(0).squeeze(-1).detach().cpu()
        result: list[list[str]] = []
        for step in range(HORIZON_STEPS):
            directed_index = int(values[step].argmax().item())
            edge_id = bundle.edge_ids[directed_index % len(bundle.edge_ids)]
            result.append([edge_id] if max(edge_loading[step], trafo_loading[step]) > 88.0 else [])
        return result


def _deterministic_prediction(
    proposal: ProposalRequest,
    snapshot: GridSnapshot,
    bundle: FeatureBundle,
    *,
    model_id: str,
    model_status: ModelStatus,
    adapter_kind: str,
    uncertainty_width: float,
    calibration: dict[str, Any] | None = None,
) -> SurrogatePrediction:
    v_min: list[float] = []
    v_max: list[float] = []
    edge_loading: list[float] = []
    trafo_loading: list[float] = []
    stress_scores: list[float] = []
    binding_nodes: list[list[str]] = []
    binding_edges: list[list[str]] = []
    schedule = sorted(proposal.submitted_schedule, key=lambda item: item.step)
    capacity = max(float(snapshot.thermal_capacity_kw), 1.0)
    node_id = bundle.node_ids[-1] if bundle.node_ids else "unknown-node"
    edge_id = bundle.edge_ids[-1] if bundle.edge_ids else "unknown-edge"

    for step in range(HORIZON_STEPS):
        base = float(snapshot.base_load_kw_by_step[step])
        existing_ev = float(snapshot.existing_ev_kw_by_step[step])
        ev = float(schedule[step].ev_kw)
        total = base + existing_ev + ev
        load_ratio = total / capacity
        peak_pressure = ev / capacity
        stress = min(max(0.05 + load_ratio * 0.78 + peak_pressure * 0.42, 0.0), 1.25)
        voltage = max(1.015 - stress * 0.105, 0.86)
        line = min(24.0 + stress * 92.0, 155.0)
        trafo = min(22.0 + stress * 98.0, 165.0)
        v_min.append(round(voltage, 5))
        v_max.append(round(min(1.045, voltage + 0.045), 5))
        edge_loading.append(round(line, 4))
        trafo_loading.append(round(trafo, 4))
        stress_scores.append(round(min(stress, 1.0), 5))
        binding_nodes.append([node_id] if voltage < 0.955 else [])
        binding_edges.append([edge_id] if max(line, trafo) > 90.0 else [])

    return SurrogatePrediction(
        predictions=PredictionSeries(
            v_min_pu=v_min,
            v_max_pu=v_max,
            worst_edge_loading_percent=edge_loading,
            worst_trafo_loading_percent=trafo_loading,
            stress_score=stress_scores,
            binding_node_ids_by_time=binding_nodes,
            binding_edge_ids_by_time=binding_edges,
        ),
        model_id=model_id,
        model_status=model_status,
        uncertainty_width=uncertainty_width,
        diagnostics={
            "adapter_kind": adapter_kind,
            "feature_schema_hash": bundle.feature_schema_hash,
            "calibration": calibration or {},
            "max_ev_kw": max(step.ev_kw for step in schedule),
            "max_total_kw": max(
                snapshot.base_load_kw_by_step[i] + snapshot.existing_ev_kw_by_step[i] + schedule[i].ev_kw
                for i in range(HORIZON_STEPS)
            ),
        },
    )


def _finite_non_negative(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed < 0:
        return default
    return parsed
