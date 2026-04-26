from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .graph_build import build_pyg_graphs, pyg_available
from .live_intake import allowed_areas_for_root, allowed_graphs_for_root
from .reporting import write_json
from .splits import attach_splits


class GraphDiskDataset:
    """Small PyTorch-style dataset backed by one `.pt` file per graph."""

    def __init__(self, manifest: pd.DataFrame) -> None:
        self.manifest = manifest.reset_index(drop=True).copy()

    def __len__(self) -> int:
        return int(len(self.manifest))

    def __getitem__(self, idx: int):
        import torch

        path = self.manifest.iloc[int(idx)]["graph_path"]
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def subset(self, split: str | set[str]) -> "GraphDiskDataset":
        if isinstance(split, str):
            wanted = {split}
        else:
            wanted = set(split)
        return GraphDiskDataset(self.manifest[self.manifest["split"].astype(str).isin(wanted)].copy())

    def head(self, count: int) -> "GraphDiskDataset":
        return GraphDiskDataset(self.manifest.head(int(count)).copy())

    @property
    def splits(self) -> dict[str, int]:
        if "split" not in self.manifest:
            return {}
        return self.manifest["split"].astype(str).value_counts().to_dict()


def _graph_feature_shape(graph: Any) -> tuple[int, int]:
    node_features = getattr(graph, "x", None)
    edge_features = getattr(graph, "edge_attr", None)
    node_width = int(node_features.size(-1)) if node_features is not None and node_features.ndim else 0
    edge_width = int(edge_features.size(-1)) if edge_features is not None and edge_features.ndim else 0
    return node_width, edge_width


def _graph_feature_example(graphs: Any, idx: int, graph: Any) -> dict[str, Any]:
    example = {
        "index": int(idx),
        "graph_id": str(getattr(graph, "graph_id", "")),
        "secondary_area_id": str(getattr(graph, "secondary_area_id", "")),
        "split": str(getattr(graph, "split", "")),
    }
    manifest = getattr(graphs, "manifest", None)
    if manifest is not None and idx < len(manifest):
        row = manifest.iloc[int(idx)]
        for col in ["graph_path", "source_root", "primary_class", "scenario_family"]:
            if col in row:
                example[col] = str(row.get(col, ""))
    return example


def graph_feature_schema_report(graphs: Any, *, max_examples_per_shape: int = 5) -> dict[str, Any]:
    """Scan PyG graphs and summarize node/edge feature widths.

    Works with an in-memory list of `Data` objects or a `GraphDiskDataset`.
    """

    shape_counts: Counter[tuple[int, int]] = Counter()
    examples: dict[tuple[int, int], list[dict[str, Any]]] = {}
    total = int(len(graphs)) if graphs is not None else 0
    for idx in range(total):
        graph = graphs[idx]
        shape = _graph_feature_shape(graph)
        shape_counts[shape] += 1
        if len(examples.setdefault(shape, [])) < max_examples_per_shape:
            examples[shape].append(_graph_feature_example(graphs, idx, graph))
    shape_rows = [
        {
            "node_feature_width": int(node_width),
            "edge_feature_width": int(edge_width),
            "graph_count": int(count),
            "examples": examples.get((node_width, edge_width), []),
        }
        for (node_width, edge_width), count in sorted(shape_counts.items())
    ]
    return {
        "graph_count": total,
        "unique_shape_count": int(len(shape_counts)),
        "shape_counts": shape_rows,
        "schema_consistent": len(shape_counts) <= 1,
    }


def assert_graph_feature_schema_consistent(graphs: Any, *, max_examples_per_shape: int = 5) -> dict[str, Any]:
    report = graph_feature_schema_report(graphs, max_examples_per_shape=max_examples_per_shape)
    if report["unique_shape_count"] > 1:
        brief = [
            f"node={row['node_feature_width']} edge={row['edge_feature_width']} count={row['graph_count']} "
            f"examples={row['examples']}"
            for row in report["shape_counts"]
        ]
        raise ValueError("Inconsistent PyG graph feature schema: " + " | ".join(brief))
    return report


def load_graph_disk_dataset(cache_dir: Path) -> tuple[GraphDiskDataset | None, dict[str, Any]]:
    manifest_path = Path(cache_dir) / "graph_cache_manifest.parquet"
    report_path = Path(cache_dir) / "graph_cache_report.json"
    if not manifest_path.exists():
        return None, {"built": False, "skip_reason": "graph cache manifest not found"}
    manifest = pd.read_parquet(manifest_path)
    if manifest.empty:
        return None, {"built": False, "skip_reason": "graph cache manifest is empty"}
    missing = [path for path in manifest["graph_path"].head(100).astype(str) if not Path(path).exists()]
    if missing:
        return None, {"built": False, "skip_reason": f"graph cache files missing, first={missing[0]}"}
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report.setdefault("built", True)
    report.setdefault("graph_count", int(len(manifest)))
    return GraphDiskDataset(manifest), report


def _infer_source_version(root: Path) -> str:
    root_text = str(root).lower()
    if "v3_physical" in root_text or "pf_surrogate_v3" in root_text:
        return "v3"
    if "pf_surrogate_v2" in root_text or "v2" in root_text:
        return "v2"
    return "unknown"


def _class_balanced_graph_selection(
    root_paths: list[str],
    *,
    max_graphs: int,
    area_source_policy: pd.DataFrame | None = None,
    seed: int = 20260513,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    candidates: list[pd.DataFrame] = []
    root_reports: list[dict[str, Any]] = []
    for root_text in root_paths:
        root = Path(root_text)
        labels = pd.read_parquet(root / "labels.parquet")
        allowed_areas = allowed_areas_for_root(area_source_policy if area_source_policy is not None else pd.DataFrame(), root)
        if allowed_areas is not None:
            labels = labels[labels["secondary_area_id"].astype(str).isin(allowed_areas)].copy()
        labels = labels[labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool)].copy()
        needed = [col for col in ["graph_id", "primary_class"] if col in labels.columns]
        if len(needed) < 2 or labels.empty:
            root_reports.append({"root": str(root), "candidate_graphs": 0})
            continue
        work = labels[["graph_id", "primary_class"]].dropna().copy()
        work["graph_id"] = work["graph_id"].astype(str)
        work["primary_class"] = work["primary_class"].astype(str)
        work = work.drop_duplicates("graph_id")
        work["root_text"] = str(root)
        candidates.append(work)
        root_reports.append({"root": str(root), "candidate_graphs": int(len(work))})

    if not candidates:
        return {}, {"selection_strategy": "class_balanced", "selected_graphs": 0, "root_reports": root_reports}

    all_candidates = pd.concat(candidates, ignore_index=True)
    classes = [cls for cls in ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"] if cls in set(all_candidates["primary_class"])]
    per_class = max(int(max_graphs) // max(len(classes), 1), 1)
    selected_parts: list[pd.DataFrame] = []
    for cls in classes:
        group = all_candidates[all_candidates["primary_class"].eq(cls)].copy()
        take = min(per_class, len(group))
        selected_parts.append(group.sample(n=take, random_state=seed) if take < len(group) else group)
    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    if len(selected) < max_graphs:
        selected_ids = set(selected["graph_id"].astype(str))
        remainder = all_candidates[~all_candidates["graph_id"].astype(str).isin(selected_ids)].copy()
        take = min(int(max_graphs) - len(selected), len(remainder))
        if take > 0:
            selected = pd.concat(
                [selected, remainder.sample(n=take, random_state=seed + 1) if take < len(remainder) else remainder],
                ignore_index=True,
            )
    if len(selected) > max_graphs:
        selected = selected.sample(n=int(max_graphs), random_state=seed + 2)

    selected_by_root = {
        str(root_text): set(group["graph_id"].astype(str).tolist())
        for root_text, group in selected.groupby("root_text")
    }
    report = {
        "selection_strategy": "class_balanced",
        "candidate_graphs": int(len(all_candidates)),
        "selected_graphs": int(len(selected)),
        "candidate_class_counts": all_candidates["primary_class"].value_counts().to_dict(),
        "selected_class_counts": selected["primary_class"].value_counts().to_dict() if not selected.empty else {},
        "max_graphs": int(max_graphs),
        "root_reports": root_reports,
    }
    return selected_by_root, report


def build_pyg_graph_cache_from_roots(
    root_paths: list[str],
    splits: pd.DataFrame,
    cache_dir: Path,
    *,
    max_graphs: int | None = None,
    rebuild: bool = False,
    area_source_policy: pd.DataFrame | None = None,
    graph_allowlist: pd.DataFrame | None = None,
    selection_strategy: str = "first",
) -> tuple[GraphDiskDataset | None, dict[str, Any]]:
    """Build a disk graph cache root-by-root.

    This avoids loading every node and edge parquet table at once. Each root is
    loaded, converted to PyG `Data` objects, saved immediately, then released.
    """

    available, reason = pyg_available()
    if not available:
        return None, {"built": False, "skip_reason": reason or "torch_geometric unavailable"}

    import torch

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "graph_cache_manifest.parquet"
    report_path = cache_dir / "graph_cache_report.json"
    if manifest_path.exists() and not rebuild:
        return load_graph_disk_dataset(cache_dir)

    graph_dir = cache_dir / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    graph_allowlist = graph_allowlist if graph_allowlist is not None else pd.DataFrame()
    selected_by_root: dict[str, set[str]] = {}
    selection_report: dict[str, Any] = {"selection_strategy": selection_strategy}
    if not graph_allowlist.empty:
        selected_by_root = {
            str(root): set(ids)
            for root, ids in graph_allowlist.groupby("source_root")["graph_id"].agg(lambda values: set(values.astype(str))).items()
        }
        selection_strategy = "manifest_allowlist"
        selection_report = {
            "selection_strategy": "manifest_allowlist",
            "selected_graphs": int(graph_allowlist["graph_id"].astype(str).nunique()),
            "selected_rows": int(len(graph_allowlist)),
            "source_root_count": int(graph_allowlist["source_root"].astype(str).nunique()),
            "manifest_columns": list(graph_allowlist.columns),
        }
    elif max_graphs is not None and selection_strategy == "class_balanced":
        selected_by_root, selection_report = _class_balanced_graph_selection(
            root_paths,
            max_graphs=int(max_graphs),
            area_source_policy=area_source_policy,
        )

    rows: list[dict[str, Any]] = []
    root_reports: list[dict[str, Any]] = []
    remaining = max_graphs
    for root_idx, root_text in enumerate(root_paths):
        if remaining is not None and remaining <= 0:
            break
        root = Path(root_text)
        selected_graphs_for_root = selected_by_root.get(str(root)) if selected_by_root else None
        if selection_strategy == "manifest_allowlist" and selected_graphs_for_root is None:
            selected_graphs_for_root = allowed_graphs_for_root(graph_allowlist, root)
        if selection_strategy in {"class_balanced", "manifest_allowlist"} and not selected_graphs_for_root:
            root_reports.append({"root": str(root), "graph_count": 0, "skipped": f"no {selection_strategy} selected graph ids"})
            continue
        labels = pd.read_parquet(root / "labels.parquet")
        allowed_areas = allowed_areas_for_root(area_source_policy if area_source_policy is not None else pd.DataFrame(), root)
        if allowed_areas is not None:
            labels = labels[labels["secondary_area_id"].astype(str).isin(allowed_areas)].copy()
        labels = labels[labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool)].copy()
        if selected_graphs_for_root is not None:
            labels = labels[labels["graph_id"].astype(str).isin(selected_graphs_for_root)].copy()
        if labels.empty:
            root_reports.append({"root": str(root), "graph_count": 0, "skipped": "no valid labels"})
            continue
        labels = attach_splits(labels, splits)
        selected_graph_ids = set(labels["graph_id"].dropna().astype(str)) if "graph_id" in labels.columns else set()
        label_meta = labels.set_index("graph_id") if "graph_id" in labels.columns else pd.DataFrame()
        nodes = pd.read_parquet(root / "pf_node_labels.parquet")
        edges = pd.read_parquet(root / "pf_edge_labels.parquet")
        if selected_graph_ids:
            nodes = nodes[nodes["graph_id"].astype(str).isin(selected_graph_ids)].copy()
            edges = edges[edges["graph_id"].astype(str).isin(selected_graph_ids)].copy()
        public_ev_node = pd.Series(False, index=nodes.index)
        if "is_public_ev_terminal" in nodes:
            public_ev_node = public_ev_node | nodes["is_public_ev_terminal"].fillna(False).astype(bool)
        if "node_type" in nodes:
            public_ev_node = public_ev_node | nodes["node_type"].astype(str).str.lower().eq("public_ev")
        public_ev_edge = pd.Series(False, index=edges.index)
        if "is_public_ev_lateral" in edges:
            public_ev_edge = public_ev_edge | edges["is_public_ev_lateral"].fillna(False).astype(bool)
        if "edge_type" in edges:
            public_ev_edge = public_ev_edge | edges["edge_type"].astype(str).str.lower().eq("public_ev_lateral")
        public_ev_by_graph = {
            str(graph_id): True
            for graph_id in set(nodes.loc[public_ev_node, "graph_id"].astype(str)).union(
                set(edges.loc[public_ev_edge, "graph_id"].astype(str))
            )
        }
        root_max = None if selection_strategy == "class_balanced" else remaining
        graphs, build_report = build_pyg_graphs(labels, nodes, edges, max_graphs=root_max, cache_dir=cache_dir / "_tmp")
        root_name = root.name.replace("snapshot=", "").replace(":", "_")
        root_graph_dir = graph_dir / f"{root_idx:04d}_{root_name[:120]}"
        root_graph_dir.mkdir(parents=True, exist_ok=True)
        for graph_idx, graph in enumerate(graphs):
            graph_path = root_graph_dir / f"graph_{graph_idx:05d}.pt"
            graph_id = str(getattr(graph, "graph_id", ""))
            meta = label_meta.loc[graph_id] if graph_id in label_meta.index else {}
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]
            source_version = _infer_source_version(root)
            graph.source_root = str(root)
            graph.source_version = source_version
            graph.scenario_suite = str(meta.get("scenario_suite", "")) if hasattr(meta, "get") else ""
            graph.pf_detail_mode = str(meta.get("pf_detail_mode", "")) if hasattr(meta, "get") else ""
            graph.primary_subclass = str(meta.get("primary_subclass", "")) if hasattr(meta, "get") else ""
            graph.has_public_ev_topology = bool(public_ev_by_graph.get(graph_id, False))
            torch.save(graph, graph_path)
            rows.append(
                {
                    "graph_path": str(graph_path),
                    "graph_id": graph_id,
                    "secondary_area_id": str(getattr(graph, "secondary_area_id", "")),
                    "scenario_family": str(getattr(graph, "scenario_family", "")),
                    "primary_class": str(meta.get("primary_class", "")) if hasattr(meta, "get") else "",
                    "primary_subclass": str(meta.get("primary_subclass", "")) if hasattr(meta, "get") else "",
                    "scenario_suite": str(meta.get("scenario_suite", "")) if hasattr(meta, "get") else "",
                    "pf_detail_mode": str(meta.get("pf_detail_mode", "")) if hasattr(meta, "get") else "",
                    "split": str(getattr(graph, "split", "unknown")),
                    "source_root": str(root),
                    "source_version": source_version,
                    "has_public_ev_topology": bool(getattr(graph, "has_public_ev_topology", False)),
                }
            )
        root_reports.append({"root": str(root), **build_report})
        if remaining is not None:
            remaining -= len(graphs)
        del labels, nodes, edges, graphs

    manifest = pd.DataFrame(rows)
    if not manifest.empty:
        manifest.to_parquet(manifest_path, index=False)
        manifest.to_csv(cache_dir / "graph_cache_manifest.csv", index=False)
    report = {
        "built": not manifest.empty,
        "graph_count": int(len(manifest)),
        "root_count_requested": int(len(root_paths)),
        "root_count_processed": int(len(root_reports)),
        "max_graphs": max_graphs,
        "area_source_policy_applied": bool(area_source_policy is not None and not area_source_policy.empty),
        "graph_allowlist_applied": bool(graph_allowlist is not None and not graph_allowlist.empty),
        "selection_report": selection_report,
        "split_counts": manifest["split"].value_counts().to_dict() if "split" in manifest else {},
        "root_reports": root_reports,
        "cache_dir": str(cache_dir),
        "manifest_path": str(manifest_path),
    }
    write_json(report_path, report)
    if manifest.empty:
        return None, {**report, "skip_reason": "no graph files were written"}
    return GraphDiskDataset(manifest), report
