
from dataclasses import dataclass

@dataclass
class Phase1Config:
    sb_code: str
    algo: str = "bfsw"
    seed: int = 42
    out_dir: str = "data/phase1"
    pruning_logic: str = "union_connected_to_ext_grid"
    switch_policy: str = "Policy A (closed only)"
