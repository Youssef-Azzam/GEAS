from __future__ import annotations

import math
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

from implementation_root.surrogate.pf_opf_v2.features import build_edge_feature_matrix, build_node_feature_matrix

from .reason_codes import LEAKAGE_BLOCKED
from .schema_registry import SchemaRegistry
from .schemas import HORIZON_STEPS, ProposalRequest
from .snapshot_store import GridSnapshot


class FeatureLeakageError(ValueError):
    pass


class FeatureInputError(ValueError):
    pass


class FeatureBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_features: list[list[float]]
    temporal_node_features: list[list[list[float]]]
    edge_features: list[list[float]]
    temporal_node_injections_kw: list[list[float]]
    edge_index: list[list[int]]
    graph_summary_features: list[float]
    injection_summary_features: list[list[float]]
    feature_schema_hash: str
    node_feature_width: int
    edge_feature_width: int
    horizon_steps: int
    node_ids: list[str]
    edge_ids: list[str]
    node_feature_columns: list[str]
    edge_feature_columns: list[str]


class FeatureBuilder:
    def __init__(self, schema_registry: SchemaRegistry | None = None) -> None:
        self.schema = (schema_registry or SchemaRegistry()).active_schema()

    def build(self, snapshot: GridSnapshot, proposal: ProposalRequest) -> FeatureBundle:
        leakage = snapshot.leakage_columns()
        if leakage:
            raise FeatureLeakageError(f"{LEAKAGE_BLOCKED}: forbidden runtime columns {sorted(leakage)}")

        sorted_nodes = sorted(snapshot.nodes, key=lambda row: str(row["node_id"]))
        sorted_edges = sorted(snapshot.edges, key=lambda row: str(row["edge_id"]))
        node_ids = [str(node["node_id"]) for node in sorted_nodes]
        edge_ids = [str(edge["edge_id"]) for edge in sorted_edges]
        proposal_ev = self._ev_by_node_step(node_ids, proposal)
        existing_ev = self._existing_ev_by_node_step(sorted_nodes, snapshot)
        base_by_node_step = self._base_by_node_step(sorted_nodes, snapshot)
        temporal_node_features: list[list[list[float]]] = []
        temporal_injections: list[list[float]] = []
        injection_summary: list[list[float]] = []
        node_columns: list[str] = []
        for step in range(HORIZON_STEPS):
            rows: list[dict[str, Any]] = []
            total_injection_row: list[float] = []
            base_q_total = 0.0
            ev_q_total = 0.0
            for node_index, node in enumerate(sorted_nodes):
                base_p = base_by_node_step[step][node_index]
                static_base_p = max(float(node.get("base_p_kw", 0.0) or 0.0), 0.0)
                static_base_q = float(node.get("base_q_kvar", 0.0) or 0.0)
                base_q = static_base_q * (base_p / static_base_p) if static_base_p > 0 else 0.0
                ev_p = existing_ev[step][node_index] + proposal_ev[step][node_index]
                row = {
                    **node,
                    "base_p_kw": base_p,
                    "base_q_kvar": base_q,
                    "ev_p_kw": ev_p,
                    "ev_q_kvar": 0.0,
                    "total_p_kw": base_p + ev_p,
                    "total_q_kvar": base_q,
                }
                rows.append(row)
                total_injection_row.append(round(base_p + ev_p, 6))
                base_q_total += base_q
            matrix, current_node_columns = build_node_feature_matrix(pd.DataFrame(rows))
            if not node_columns:
                node_columns = current_node_columns
            elif current_node_columns != node_columns:
                raise FeatureLeakageError("node_feature_column_order_changed")
            temporal_node_features.append(matrix.to_numpy(dtype=float).tolist())
            temporal_injections.append(total_injection_row)
            base_p_total = sum(base_by_node_step[step])
            ev_p_total = sum(existing_ev[step]) + sum(proposal_ev[step])
            injection_summary.append(
                [
                    round(base_p_total, 6),
                    round(base_q_total, 6),
                    round(ev_p_total, 6),
                    round(ev_q_total, 6),
                    round(base_p_total + ev_p_total, 6),
                    round(base_q_total + ev_q_total, 6),
                ]
            )

        edge_matrix, edge_columns = build_edge_feature_matrix(pd.DataFrame(sorted_edges))
        directed_edge_features = edge_matrix.to_numpy(dtype=float).tolist()
        edge_features = [*directed_edge_features, *directed_edge_features]
        edge_index = self._edge_index(node_ids, sorted_edges)
        node_features = [
            [
                round(
                    sum(temporal_node_features[step][node_index][column_index] for step in range(HORIZON_STEPS))
                    / HORIZON_STEPS,
                    8,
                )
                for column_index in range(len(node_columns))
            ]
            for node_index in range(len(node_ids))
        ]

        ev_kw = [step.ev_kw for step in proposal.submitted_schedule]
        graph_summary = [
            float(len(node_ids)),
            float(len(edge_ids)),
            round(sum(ev_kw) / HORIZON_STEPS, 6),
            max(ev_kw),
            sum(snapshot.base_load_kw_by_step) / HORIZON_STEPS,
            max(snapshot.base_load_kw_by_step),
            (sum(ev_kw) / max(sum(snapshot.base_load_kw_by_step), 1.0)),
            max(
                snapshot.base_load_kw_by_step[i] + snapshot.existing_ev_kw_by_step[i] + ev_kw[i]
                for i in range(HORIZON_STEPS)
            ),
        ]
        if node_columns != list(self.schema.node_features):
            raise FeatureLeakageError("node_feature_schema_mismatch")
        if edge_columns != list(self.schema.edge_features):
            raise FeatureLeakageError("edge_feature_schema_mismatch")
        self._assert_finite(
            [
                *node_features,
                *edge_features,
                *temporal_injections,
                *injection_summary,
                *[row for step_rows in temporal_node_features for row in step_rows],
                graph_summary,
            ]
        )
        return FeatureBundle(
            node_features=node_features,
            temporal_node_features=temporal_node_features,
            edge_features=edge_features,
            temporal_node_injections_kw=temporal_injections,
            edge_index=edge_index,
            graph_summary_features=graph_summary,
            injection_summary_features=injection_summary,
            feature_schema_hash=self.schema.schema_hash,
            node_feature_width=len(node_columns),
            edge_feature_width=len(edge_columns),
            horizon_steps=HORIZON_STEPS,
            node_ids=node_ids,
            edge_ids=edge_ids,
            node_feature_columns=node_columns,
            edge_feature_columns=edge_columns,
        )

    def _base_by_node_step(self, nodes: list[dict[str, Any]], snapshot: GridSnapshot) -> list[list[float]]:
        raw = [max(float(node.get("base_p_kw", 0.0) or 0.0), 0.0) for node in nodes]
        total = sum(raw) or 1.0
        weights = [value / total for value in raw]
        if not any(raw) and weights:
            weights = [1.0 / len(weights)] * len(weights)
        return [
            [round(float(snapshot.base_load_kw_by_step[step]) * weight, 6) for weight in weights]
            for step in range(HORIZON_STEPS)
        ]

    def _ev_by_node_step(self, node_ids: list[str], proposal: ProposalRequest) -> list[list[float]]:
        if not node_ids:
            raise FeatureInputError("snapshot_has_no_nodes")
        node_index_by_id = {node_id: index for index, node_id in enumerate(node_ids)}
        default_node_index = len(node_ids) - 1
        by_step = [[0.0 for _ in node_ids] for _ in range(HORIZON_STEPS)]
        for step in proposal.submitted_schedule:
            if step.node_id is None:
                node_index = default_node_index
            else:
                node_index = node_index_by_id.get(step.node_id)
                if node_index is None:
                    raise FeatureInputError(f"unknown_proposal_node_id:{step.node_id}")
            by_step[step.step][node_index] += float(step.ev_kw)
        return by_step

    def _existing_ev_by_node_step(
        self,
        nodes: list[dict[str, Any]],
        snapshot: GridSnapshot,
    ) -> list[list[float]]:
        public_ev_indices = [
            index
            for index, node in enumerate(nodes)
            if "public_ev" in str(node.get("node_type") or "").lower() or node.get("station_id")
        ]
        targets = public_ev_indices or ([len(nodes) - 1] if nodes else [])
        by_step = [[0.0 for _ in nodes] for _ in range(HORIZON_STEPS)]
        if not targets:
            return by_step
        for step, total_ev in enumerate(snapshot.existing_ev_kw_by_step):
            share = float(total_ev) / len(targets)
            for node_index in targets:
                by_step[step][node_index] = share
        return by_step

    def _edge_index(self, node_ids: list[str], edges_payload: list[dict[str, Any]]) -> list[list[int]]:
        node_index = {node_id: index for index, node_id in enumerate(node_ids)}
        sources: list[int] = []
        targets: list[int] = []
        for edge in edges_payload:
            source = node_index.get(str(edge.get("from_node_id")))
            target = node_index.get(str(edge.get("to_node_id")))
            if source is None or target is None:
                continue
            sources.append(source)
            targets.append(target)
        return [sources + targets, targets + sources]

    def _assert_finite(self, blocks: list[list[float]]) -> None:
        for row in blocks:
            if not all(math.isfinite(float(value)) for value in row):
                raise FeatureLeakageError("non_finite_runtime_feature")
