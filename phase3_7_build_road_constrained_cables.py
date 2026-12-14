"""CLI entrypoint for Phase 3.7 road-constrained cable reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import click

from src.config import get_config
from src.orchestration.phase3_7 import DEFAULT_ROAD_GPKG, run_phase3_7


@click.command()
@click.option(
    "--road-gpkg-path",
    type=click.Path(dir_okay=False, path_type=Path),
    help=f"OS Open Roads GeoPackage path. Default within the project: {DEFAULT_ROAD_GPKG.as_posix()}",
)
@click.option(
    "--topology36-snapshot-id",
    default="",
    help="Specific Phase 3.6 topology snapshot id to consume. Defaults to latest Phase 3.6.",
)
@click.option(
    "--topology37-snapshot-id",
    default="",
    help="Optional explicit Phase 3.7 snapshot id. Defaults to a new UTC timestamp.",
)
@click.option(
    "--max-regions",
    default=0,
    type=int,
    help="Optional smoke-test cap. 0 means process all regions.",
)
@click.option(
    "--max-terminals-per-region",
    default=0,
    type=int,
    show_default=True,
    help="Optional cap for routed terminals per region. 0 means all buses.",
)
@click.option(
    "--road-buffer-m",
    default=1800.0,
    type=float,
    show_default=True,
    help="Road query buffer around each region in metres.",
)
def main(
    road_gpkg_path: Path | None,
    topology36_snapshot_id: str,
    topology37_snapshot_id: str,
    max_regions: int,
    max_terminals_per_region: int,
    road_buffer_m: float,
) -> None:
    """Build the road-constrained representative cable network."""
    result = run_phase3_7(
        get_config(),
        road_gpkg_path=road_gpkg_path,
        topology36_snapshot_id=topology36_snapshot_id or None,
        topology37_snapshot_id=topology37_snapshot_id or None,
        max_regions=max_regions or None,
        max_terminals_per_region=max_terminals_per_region,
        road_buffer_m=road_buffer_m,
    )
    payload = {
        "topology37_snapshot_id": result["topology37_snapshot_id"],
        "topology36_snapshot_id": result["topology36_snapshot_id"],
        "bridge_snapshot_id": result["bridge_snapshot_id"],
        "graph_snapshot_id": result["graph_snapshot_id"],
        "canonical_snapshot_id": result["canonical_snapshot_id"],
        "counts": result["counts"],
        "summary": result["summary"],
        "paths": {key: str(value) for key, value in result["paths"].items()},
    }
    click.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
