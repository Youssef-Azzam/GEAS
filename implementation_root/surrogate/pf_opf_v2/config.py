from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_PF_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
)

OPTIONAL_OPF_FILES = (
    "opf_proxy/opf_proxy_control_labels.parquet",
    "opf_proxy/opf_proxy_post_pf_node_labels.parquet",
    "opf_proxy/opf_proxy_post_pf_edge_labels.parquet",
    "opf_proxy/opf_proxy_objective_labels.parquet",
    "opf_proxy/opf_proxy_constraint_labels.parquet",
    "opf_proxy/opf_proxy_solver_status.parquet",
)

TERMINAL_MANIFEST_STATUSES = {
    "complete",
    "completed",
    "done",
    "success",
    "succeeded",
    "labels_complete",
    "pf_labels_complete",
}

DEFAULT_ACCEPTED_SUITES = (
    "pf_surrogate_v2",
    "pf_surrogate_v2_core",
    "pf_surrogate_v2_min",
    "pf_surrogate_v2_adaptive",
    "pf_surrogate_v2_full",
    "pf_surrogate_v3",
)

DEFAULT_ACCEPTED_DETAIL_MODES = ("critical", "sampled", "all")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass
class ExperimentConfig:
    project_root: Path
    experiment_name: str = "pf_opf_surrogate_v2_livebatch"
    strict_schema: bool = True
    canary_mode: bool = True
    random_seed: int = 20260513
    train_tabular_baselines: bool = True
    train_gnn_baselines: bool = True
    train_pna: bool = False
    train_radial_typed_pna: bool = False
    train_graphgps: bool = False
    train_physics_loss_ablation: bool = False
    train_opf_proxy: bool = False
    max_canary_graphs: int = 96
    canary_epochs: int = 3
    accepted_suites: tuple[str, ...] = DEFAULT_ACCEPTED_SUITES
    accepted_detail_modes: tuple[str, ...] = DEFAULT_ACCEPTED_DETAIL_MODES
    candidate_roots: list[Path] = field(default_factory=list)
    run_root: Path | None = None

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        if not self.candidate_roots:
            self.candidate_roots = [
                self.project_root / "data" / "digital_twin_outputs",
            ]
        self.candidate_roots = [Path(path).resolve() for path in self.candidate_roots]
        if self.run_root is None:
            self.run_root = (
                self.project_root
                / "implementation_root"
                / "surrogate"
                / "pf_opf_v2"
                / "runs"
                / f"{self.experiment_name}_{utc_stamp()}"
            )
        self.run_root = Path(self.run_root).resolve()

    @property
    def figures_dir(self) -> Path:
        return self.run_root / "figures"

    @property
    def cache_dir(self) -> Path:
        return self.run_root / "cache"

    def make_dirs(self) -> None:
        for path in (self.run_root, self.figures_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)
