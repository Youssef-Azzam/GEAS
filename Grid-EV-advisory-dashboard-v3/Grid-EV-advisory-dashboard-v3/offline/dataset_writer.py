"""
Dataset Writer - Saves Phase 1 simulation results to reproducible dataset format.

Output Structure:
    phase1_out/
      manifest.json       - Full reproducibility metadata
      net.p               - Pickled pandapower network
      grid_index.json     - Bus/element mapping
      scenarios.parquet   - Scenario specifications
      timeseries_inputs.parquet   - Input time series (loads, EV)
      timeseries_outputs_pf.parquet  - Power flow results per timestep
      labels.parquet      - Classification labels and stress scores
"""

import json
import hashlib
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import pandapower as pp

from offline.physics_loop import ScenarioResult, StressThresholds


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]  # Truncate for readability


def compute_dict_hash(data: dict) -> str:
    """Compute hash of a dictionary (for inline data)."""
    json_str = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(json_str.encode()).hexdigest()[:16]


class Phase1DatasetWriter:
    """
    Writes Phase 1 simulation outputs to a structured, reproducible dataset.
    
    The manifest includes all metadata needed to reproduce the dataset:
    - Source data hashes
    - Configuration parameters
    - Thresholds and random seeds
    """
    
    def __init__(
        self,
        output_dir: str | Path,
        overwrite: bool = False,
    ):
        """
        Initialize the dataset writer.
        
        Args:
            output_dir: Directory to write dataset files
            overwrite: Whether to overwrite existing files
        """
        self.output_dir = Path(output_dir)
        self.overwrite = overwrite
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Manifest data (accumulated during write)
        self.manifest: Dict[str, Any] = {
            "version": "1.0.0",
            "created_at": datetime.utcnow().isoformat() + "Z",
            "phase": 1,
            "files": {},
            "sources": {},
            "config": {},
            "thresholds": {},
            "statistics": {},
        }
    
    def _check_file(self, filename: str) -> Path:
        """Check if file exists and handle overwrite policy."""
        filepath = self.output_dir / filename
        if filepath.exists() and not self.overwrite:
            raise FileExistsError(
                f"File {filepath} exists. Set overwrite=True to replace."
            )
        return filepath
    
    def write_network(
        self,
        net: pp.pandapowerNet,
        filename: str = "net.p",
    ) -> Path:
        """
        Write pandapower network to pickle file.
        
        Args:
            net: Pandapower network object
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        # Use pandapower's save function for better compatibility
        pp.to_pickle(net, str(filepath))
        
        # Record in manifest
        self.manifest["files"]["network"] = {
            "filename": filename,
            "format": "pandapower_pickle",
            "n_buses": len(net.bus),
            "n_lines": len(net.line),
            "n_loads": len(net.load),
            "n_sgens": len(net.sgen),
            "n_trafos": len(net.trafo),
        }
        
        return filepath
    
    def write_grid_index(
        self,
        grid_index,
        filename: str = "grid_index.json",
    ) -> Path:
        """
        Write grid index (ID mappings) to JSON.
        
        Args:
            grid_index: GridIndex object (or dict)
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        # Convert to dict if needed
        if hasattr(grid_index, 'to_dict'):
            data = grid_index.to_dict()
        else:
            data = dict(grid_index)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_types(obj):
            """Recursively convert numpy/pandas types to native Python types."""
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_types(v) for v in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        data = convert_types(data)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.manifest["files"]["grid_index"] = {
            "filename": filename,
            "format": "json",
            "hash": compute_dict_hash(data),
        }
        
        return filepath
    
    def write_scenarios(
        self,
        scenarios: List[Dict[str, Any]],
        filename: str = "scenarios.parquet",
    ) -> Path:
        """
        Write scenario specifications to Parquet.
        
        Args:
            scenarios: List of scenario spec dicts
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        # Flatten scenarios to tabular format
        records = []
        for spec in scenarios:
            base = {
                "scenario_id": spec.get("scenario_id"),
                "start_step": spec.get("start_step"),
                "horizon_steps": spec.get("horizon_steps"),
                "n_evs": len(spec.get("evs", [])),
            }
            
            # Add EV summary
            evs = spec.get("evs", [])
            if evs:
                base["total_ev_scale"] = sum(ev.get("scale", 1.0) for ev in evs)
                base["ev_buses"] = ",".join(str(ev["bus"]) for ev in evs)
                base["ev_sessions"] = ",".join(ev["session_id"] for ev in evs)
            
            records.append(base)
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["scenarios"] = {
            "filename": filename,
            "format": "parquet",
            "n_scenarios": len(scenarios),
            "columns": list(df.columns),
        }
        
        # Also save full scenario specs as JSON for complete reproducibility
        specs_path = self._check_file("scenarios_full.json")
        with open(specs_path, 'w') as f:
            json.dump(scenarios, f, indent=2, default=str)
        
        self.manifest["files"]["scenarios_full"] = {
            "filename": "scenarios_full.json",
            "format": "json",
        }
        
        return filepath
    
    def write_timeseries_inputs(
        self,
        results: List[ScenarioResult],
        scenarios: List[Dict[str, Any]],
        filename: str = "timeseries_inputs.parquet",
    ) -> Path:
        """
        Write input time series (EV loads, etc.) to Parquet.
        
        Args:
            results: List of ScenarioResult objects
            scenarios: List of scenario specifications
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        records = []
        for result, spec in zip(results, scenarios):
            scenario_id = result.scenario_id
            horizon = result.total_steps
            
            # We don't have direct access to EV injections here,
            # but we can reconstruct from spec if needed
            # For now, save metadata
            for t in range(horizon):
                records.append({
                    "scenario_id": scenario_id,
                    "timestep": t,
                    "global_step": spec.get("start_step", 0) + t,
                })
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["timeseries_inputs"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
        }
        
        return filepath
    
    def write_timeseries_outputs(
        self,
        results: List[ScenarioResult],
        filename: str = "timeseries_outputs_pf.parquet",
    ) -> Path:
        """
        Write power flow output time series to Parquet.
        
        Args:
            results: List of ScenarioResult objects
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        records = []
        for result in results:
            for t in range(result.total_steps):
                records.append({
                    "scenario_id": result.scenario_id,
                    "timestep": t,
                    "v_min": result.v_min_trace[t] if t < len(result.v_min_trace) else np.nan,
                    "v_max": result.v_max_trace[t] if t < len(result.v_max_trace) else np.nan,
                    "line_loading_max": result.line_loading_trace[t] if t < len(result.line_loading_trace) else np.nan,
                    "trafo_loading_max": result.trafo_loading_trace[t] if t < len(result.trafo_loading_trace) else np.nan,
                    "stress_score": result.stress_trace[t] if t < len(result.stress_trace) else np.nan,
                    "label": result.label_trace[t] if t < len(result.label_trace) else "unknown",
                })
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["timeseries_outputs"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_records": len(records),
        }
        
        return filepath
    
    def write_labels(
        self,
        results: List[ScenarioResult],
        filename: str = "labels.parquet",
    ) -> Path:
        """
        Write scenario-level labels and summary metrics.
        
        This is the primary output for ML training.
        
        Enhanced with:
        - Path A/B visibility (pathA_frac, pathB_count)
        - Baseline validation flag (baseline_ok)
        - Richer labels (delta metrics, EV impact severity)
        
        Args:
            results: List of ScenarioResult objects
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        records = []
        for result in results:
            record = {
                "scenario_id": result.scenario_id,
                "overall_label": result.overall_label,
                "v_min_overall": result.v_min_overall,
                "v_max_overall": result.v_max_overall,
                "max_line_loading": result.max_line_loading,
                "max_trafo_loading": result.max_trafo_loading,
                "mean_stress": result.mean_stress,
                "max_stress": result.max_stress,
                "converged_steps": result.converged_steps,
                "total_steps": result.total_steps,
                "convergence_rate": result.converged_steps / result.total_steps if result.total_steps > 0 else 0.0,
                "total_ev_energy_mwh": result.total_ev_energy_mwh,
                "peak_ev_power_mw": result.peak_ev_power_mw,
                # Path A/B visibility (Phase 1 requirement)
                "pathA_frac": getattr(result, 'pathA_fraction', 1.0),
                "pathB_count": getattr(result, 'pathB_count', 0),
                # Baseline validation
                "baseline_ok": getattr(result, 'baseline_ok', True),
                "baseline_v_min": getattr(result, 'baseline_v_min', None),
                "baseline_line_loading_max": getattr(result, 'baseline_line_loading_max', None),
                # Richer labels
                "delta_v_min": getattr(result, 'delta_v_min', None),
                "delta_line_loading": getattr(result, 'delta_line_loading', None),
                "ev_impact_severity": getattr(result, 'ev_impact_severity', "unknown"),
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        # Compute label distribution
        label_counts = df['overall_label'].value_counts().to_dict()
        
        # Compute path visibility stats
        pathA_mean = df['pathA_frac'].mean() if 'pathA_frac' in df.columns else 1.0
        pathB_total = df['pathB_count'].sum() if 'pathB_count' in df.columns else 0
        baseline_ok_count = df['baseline_ok'].sum() if 'baseline_ok' in df.columns else len(df)
        
        self.manifest["files"]["labels"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_scenarios": len(records),
            "label_distribution": label_counts,
        }
        
        # Add to statistics
        self.manifest["statistics"]["label_distribution"] = label_counts
        self.manifest["statistics"]["total_scenarios"] = len(records)
        self.manifest["statistics"]["convergence_rate"] = df["convergence_rate"].mean()
        # Path visibility stats
        self.manifest["statistics"]["pathA_mean_fraction"] = float(pathA_mean)
        self.manifest["statistics"]["pathB_total_count"] = int(pathB_total)
        self.manifest["statistics"]["baseline_ok_count"] = int(baseline_ok_count)
        self.manifest["statistics"]["baseline_ok_rate"] = float(baseline_ok_count / len(records)) if records else 1.0
        
        return filepath
    
    def write_kpi_summary(
        self,
        results: List[ScenarioResult],
        filename: str = "kpi_summary.json",
    ) -> Path:
        """
        Write aggregated KPI summary for dataset quality assessment.
        
        This provides a quick overview of:
        - Data source quality (Path A/B distribution)
        - Baseline validation success rates
        - Label distribution balance
        - Impact severity distribution
        
        Args:
            results: List of ScenarioResult objects
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        # Path visibility KPIs
        pathA_fractions = [getattr(r, 'pathA_fraction', 1.0) for r in results]
        pathB_counts = [getattr(r, 'pathB_count', 0) for r in results]
        
        path_kpi = {
            "pathA_mean_fraction": float(np.mean(pathA_fractions)) if pathA_fractions else 1.0,
            "pathA_min_fraction": float(np.min(pathA_fractions)) if pathA_fractions else 1.0,
            "pathB_total_sessions": int(np.sum(pathB_counts)),
            "pathB_scenarios_with_synthetic": sum(1 for c in pathB_counts if c > 0),
            "pure_pathA_scenarios": sum(1 for f in pathA_fractions if f >= 0.999),
        }
        
        # Baseline validation KPIs
        baseline_ok_list = [getattr(r, 'baseline_ok', True) for r in results]
        baseline_kpi = {
            "baseline_ok_count": sum(baseline_ok_list),
            "baseline_ok_rate": float(np.mean(baseline_ok_list)) if baseline_ok_list else 1.0,
            "baseline_failed_count": sum(1 for b in baseline_ok_list if not b),
        }
        
        # Label distribution KPIs
        labels = [r.overall_label for r in results]
        label_counts = {}
        for label in set(labels):
            label_counts[label] = labels.count(label)
        
        label_kpi = {
            "label_distribution": label_counts,
            "n_safe": label_counts.get(0, 0),
            "n_near": label_counts.get(1, 0),
            "n_violation": label_counts.get(2, 0),
        }
        
        # EV impact severity KPIs
        severities = [getattr(r, 'ev_impact_severity', "unknown") for r in results]
        severity_counts = {}
        for sev in set(severities):
            severity_counts[sev] = severities.count(sev)
        
        impact_kpi = {
            "severity_distribution": severity_counts,
            "n_negligible": severity_counts.get("negligible", 0),
            "n_mild": severity_counts.get("mild", 0),
            "n_moderate": severity_counts.get("moderate", 0),
            "n_severe": severity_counts.get("severe", 0),
        }
        
        # Voltage impact KPIs
        delta_v_mins = [getattr(r, 'delta_v_min', None) for r in results]
        delta_v_mins = [d for d in delta_v_mins if d is not None]
        
        voltage_kpi = {
            "mean_delta_v_min": float(np.mean(delta_v_mins)) if delta_v_mins else None,
            "max_delta_v_min": float(np.max(delta_v_mins)) if delta_v_mins else None,
            "min_delta_v_min": float(np.min(delta_v_mins)) if delta_v_mins else None,
        }
        
        # Line loading impact KPIs
        delta_loadings = [getattr(r, 'delta_line_loading', None) for r in results]
        delta_loadings = [d for d in delta_loadings if d is not None]
        
        loading_kpi = {
            "mean_delta_line_loading": float(np.mean(delta_loadings)) if delta_loadings else None,
            "max_delta_line_loading": float(np.max(delta_loadings)) if delta_loadings else None,
        }
        
        # Aggregate KPI summary
        kpi_summary = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "n_scenarios": len(results),
            "path_visibility": path_kpi,
            "baseline_validation": baseline_kpi,
            "label_distribution": label_kpi,
            "ev_impact_severity": impact_kpi,
            "voltage_impact": voltage_kpi,
            "line_loading_impact": loading_kpi,
            "quality_flags": {
                "high_pathA_fraction": path_kpi["pathA_mean_fraction"] >= 0.85,
                "baseline_ok_rate_good": baseline_kpi["baseline_ok_rate"] >= 0.95,
                "label_balance_ok": min(label_kpi["n_safe"], label_kpi["n_near"], label_kpi["n_violation"]) >= len(results) * 0.1,
            },
        }
        
        with open(filepath, 'w') as f:
            json.dump(kpi_summary, f, indent=2, default=str)
        
        self.manifest["files"]["kpi_summary"] = {
            "filename": filename,
            "format": "json",
        }
        
        return filepath
    
    def set_source_metadata(
        self,
        simbench_path: str | Path,
        acn_session_path: str | Path,
        acn_timeseries_path: Optional[str | Path] = None,
    ):
        """
        Record source data metadata for reproducibility.
        
        Args:
            simbench_path: Path to SimBench CSV directory
            acn_session_path: Path to ACN session JSON file
            acn_timeseries_path: Path to ACN time-series directory (optional)
        """
        simbench_path = Path(simbench_path)
        acn_session_path = Path(acn_session_path)
        
        self.manifest["sources"]["simbench"] = {
            "path": str(simbench_path),
            "name": simbench_path.name,
        }
        
        # Hash session JSON
        if acn_session_path.exists():
            self.manifest["sources"]["acn_sessions"] = {
                "path": str(acn_session_path),
                "filename": acn_session_path.name,
                "hash": compute_file_hash(acn_session_path),
            }
        
        if acn_timeseries_path:
            self.manifest["sources"]["acn_timeseries"] = {
                "path": str(acn_timeseries_path),
            }
    
    def set_config(
        self,
        time_resolution_minutes: int = 15,
        timezone: str = "UTC",
        date_range_start: Optional[str] = None,
        date_range_end: Optional[str] = None,
        ev_injection_method: str = "approximated",
        random_seed: Optional[int] = None,
        horizon_steps: int = 96,
        num_scenarios: int = 0,
        **kwargs,
    ):
        """
        Record configuration parameters.
        
        Args:
            time_resolution_minutes: Simulation time step in minutes
            timezone: Timezone for all timestamps
            date_range_start: Start of simulation date range
            date_range_end: End of simulation date range
            ev_injection_method: 'measured' or 'approximated'
            random_seed: Random seed for reproducibility
            horizon_steps: Number of timesteps per scenario
            num_scenarios: Number of scenarios generated
            **kwargs: Additional config parameters
        """
        self.manifest["config"] = {
            "time_resolution_minutes": time_resolution_minutes,
            "timezone": timezone,
            "date_range_start": date_range_start,
            "date_range_end": date_range_end,
            "ev_injection_method": ev_injection_method,
            "random_seed": random_seed,
            "horizon_steps": horizon_steps,
            "num_scenarios": num_scenarios,
            **kwargs,
        }
    
    def set_thresholds(self, thresholds: StressThresholds):
        """
        Record stress thresholds used for labeling.
        
        Args:
            thresholds: StressThresholds object
        """
        self.manifest["thresholds"] = {
            "v_min": thresholds.v_min,
            "v_max": thresholds.v_max,
            "line_loading_max": thresholds.line_loading_max,
            "trafo_loading_max": thresholds.trafo_loading_max,
            "stress_near_threshold": thresholds.stress_near_threshold,
            "stress_unsafe_threshold": thresholds.stress_unsafe_threshold,
            "nonconvergence_penalty": thresholds.nonconvergence_penalty,
        }
    
    def write_manifest(self, filename: str = "manifest.json") -> Path:
        """
        Write the manifest file.
        
        Should be called last, after all other files are written.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to written file
        """
        filepath = self._check_file(filename)
        
        # Update timestamp
        self.manifest["finalized_at"] = datetime.utcnow().isoformat() + "Z"
        
        with open(filepath, 'w') as f:
            json.dump(self.manifest, f, indent=2, default=str)
        
        return filepath
    
    def write_all(
        self,
        net: pp.pandapowerNet,
        grid_index,
        scenarios: List[Dict[str, Any]],
        results: List[ScenarioResult],
        thresholds: Optional[StressThresholds] = None,
        config: Optional[Dict[str, Any]] = None,
        simbench_path: Optional[str | Path] = None,
        acn_session_path: Optional[str | Path] = None,
    ) -> Dict[str, Path]:
        """
        Write complete Phase 1 dataset in one call.
        
        Args:
            net: Pandapower network
            grid_index: GridIndex object
            scenarios: List of scenario specifications
            results: List of ScenarioResult objects
            thresholds: StressThresholds used (optional)
            config: Configuration dict (optional)
            simbench_path: Source SimBench path (optional)
            acn_session_path: Source ACN JSON path (optional)
            
        Returns:
            Dict mapping file type to path
        """
        paths = {}
        
        # Set metadata
        if simbench_path or acn_session_path:
            self.set_source_metadata(
                simbench_path=simbench_path or "",
                acn_session_path=acn_session_path or "",
            )
        
        if config:
            self.set_config(**config)
        
        if thresholds:
            self.set_thresholds(thresholds)
        
        # Write files
        paths["network"] = self.write_network(net)
        paths["grid_index"] = self.write_grid_index(grid_index)
        paths["scenarios"] = self.write_scenarios(scenarios)
        paths["timeseries_inputs"] = self.write_timeseries_inputs(results, scenarios)
        paths["timeseries_outputs"] = self.write_timeseries_outputs(results)
        paths["labels"] = self.write_labels(results)
        paths["manifest"] = self.write_manifest()
        
        print(f"Phase 1 dataset written to: {self.output_dir}")
        print(f"  - {len(scenarios)} scenarios")
        print(f"  - {sum(r.total_steps for r in results)} total timesteps")
        print(f"  - Label distribution: {self.manifest['statistics'].get('label_distribution', {})}")
        
        return paths


def load_phase1_dataset(dataset_dir: str | Path) -> Dict[str, Any]:
    """
    Load a Phase 1 dataset from directory.
    
    Args:
        dataset_dir: Path to dataset directory
        
    Returns:
        Dict with loaded data: manifest, net, grid_index, scenarios, labels, etc.
    """
    dataset_dir = Path(dataset_dir)
    
    result = {}
    
    # Load manifest
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            result["manifest"] = json.load(f)
    
    # Load network
    net_path = dataset_dir / "net.p"
    if net_path.exists():
        result["net"] = pp.from_pickle(net_path)
    
    # Load grid index
    grid_index_path = dataset_dir / "grid_index.json"
    if grid_index_path.exists():
        with open(grid_index_path, 'r') as f:
            result["grid_index"] = json.load(f)
    
    # Load scenarios
    scenarios_path = dataset_dir / "scenarios.parquet"
    if scenarios_path.exists():
        result["scenarios"] = pd.read_parquet(scenarios_path)
    
    scenarios_full_path = dataset_dir / "scenarios_full.json"
    if scenarios_full_path.exists():
        with open(scenarios_full_path, 'r') as f:
            result["scenarios_full"] = json.load(f)
    
    # Load labels
    labels_path = dataset_dir / "labels.parquet"
    if labels_path.exists():
        result["labels"] = pd.read_parquet(labels_path)
    
    # Load time series
    ts_outputs_path = dataset_dir / "timeseries_outputs_pf.parquet"
    if ts_outputs_path.exists():
        result["timeseries_outputs"] = pd.read_parquet(ts_outputs_path)
    
    return result


# ============================================================================
# V2 Dataset Writer with margin-based stress system
# ============================================================================

from offline.stress_score import StressConfig, ScenarioStressResult, TimestepMetrics


class Phase1DatasetWriterV2:
    """
    Enhanced dataset writer for the new margin-based stress system.
    
    Stores:
    - Full margin traces (v_under, v_over, line, trafo)
    - Severity traces
    - Multi-band tier labels
    - Repair information (if OPF was used)
    """
    
    def __init__(
        self,
        output_dir: str | Path,
        overwrite: bool = False,
    ):
        self.output_dir = Path(output_dir)
        self.overwrite = overwrite
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.manifest: Dict[str, Any] = {
            "version": "2.0.0",
            "created_at": datetime.utcnow().isoformat() + "Z",
            "phase": 1,
            "stress_system": "margin-based",
            "files": {},
            "sources": {},
            "config": {},
            "stress_config": {},
            "statistics": {},
        }
    
    def _check_file(self, filename: str) -> Path:
        filepath = self.output_dir / filename
        if filepath.exists() and not self.overwrite:
            raise FileExistsError(f"File {filepath} exists. Set overwrite=True.")
        return filepath
    
    def write_network(
        self,
        net: pp.pandapowerNet,
        filename: str = "net.p",
    ) -> Path:
        """Write pandapower network."""
        filepath = self._check_file(filename)
        pp.to_pickle(net, str(filepath))
        
        self.manifest["files"]["network"] = {
            "filename": filename,
            "format": "pandapower_pickle",
            "n_buses": len(net.bus),
            "n_lines": len(net.line),
            "n_loads": len(net.load),
            "n_sgens": len(net.sgen),
            "n_trafos": len(net.trafo),
        }
        return filepath
    
    def write_grid_index(self, grid_index, filename: str = "grid_index.json") -> Path:
        """Write grid index."""
        filepath = self._check_file(filename)
        
        def convert_types(obj):
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_types(v) for v in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        data = grid_index.to_dict() if hasattr(grid_index, 'to_dict') else dict(grid_index)
        data = convert_types(data)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.manifest["files"]["grid_index"] = {
            "filename": filename,
            "format": "json",
            "hash": compute_dict_hash(data),
        }
        return filepath
    
    def write_scenarios(
        self,
        scenarios: List[Dict[str, Any]],
        filename: str = "scenarios.parquet",
    ) -> Path:
        """Write scenario specifications with alpha values."""
        filepath = self._check_file(filename)
        
        records = []
        for spec in scenarios:
            record = {
                "scenario_id": spec.get("scenario_id"),
                "feeder_id": spec.get("feeder_id", "unknown"),
                "start_step": spec.get("start_step"),
                "horizon_steps": spec.get("horizon_steps"),
                "n_evs": len(spec.get("evs", [])),
                "alpha": spec.get("alpha", 1.0),
                "target_tier": spec.get("target_tier", None),
            }
            
            evs = spec.get("evs", [])
            if evs:
                record["total_ev_scale"] = sum(ev.get("scale", 1.0) for ev in evs)
                record["ev_buses"] = ",".join(str(ev["bus"]) for ev in evs)
                record["ev_sessions"] = ",".join(ev["session_id"] for ev in evs)
            
            records.append(record)
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["scenarios"] = {
            "filename": filename,
            "format": "parquet",
            "n_scenarios": len(scenarios),
            "columns": list(df.columns),
        }
        
        # Full specs as JSON
        specs_path = self._check_file("scenarios_full.json")
        with open(specs_path, 'w') as f:
            json.dump(scenarios, f, indent=2, default=str)
        
        return filepath
    
    def write_timeseries_outputs_v2(
        self,
        results: List[ScenarioStressResult],
        filename: str = "timeseries_margins.parquet",
    ) -> Path:
        """
        Write per-timestep margins and severities.
        
        This is the key output for explainability and debugging.
        """
        filepath = self._check_file(filename)
        
        records = []
        for result in results:
            for t, metrics in enumerate(result.timestep_metrics):
                records.append({
                    "scenario_id": result.scenario_id,
                    "timestep": t,
                    # Raw values
                    "v_min": metrics.v_min,
                    "v_max": metrics.v_max,
                    "line_loading_max": metrics.line_loading_max,
                    "trafo_loading_max": metrics.trafo_loading_max,
                    "converged": metrics.converged,
                    # Margins
                    "margin_v_under": metrics.margins.undervoltage_margin,
                    "margin_v_over": metrics.margins.overvoltage_margin,
                    "margin_line": metrics.margins.line_margin,
                    "margin_trafo": metrics.margins.trafo_margin,
                    # Severities
                    "severity_v_under": metrics.severities.s_v_under,
                    "severity_v_over": metrics.severities.s_v_over,
                    "severity_line": metrics.severities.s_line,
                    "severity_trafo": metrics.severities.s_trafo,
                    # Aggregates
                    "stress_score": metrics.stress_score,
                    # Tiers
                    "voltage_tier": metrics.voltage_tier.value,
                    "line_tier": metrics.line_tier.value,
                    "trafo_tier": metrics.trafo_tier.value,
                    "overall_tier": metrics.overall_tier.value,
                })
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["timeseries_margins"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_records": len(records),
        }
        
        return filepath
    
    def write_labels_v2(
        self,
        results: List[ScenarioStressResult],
        filename: str = "labels.parquet",
    ) -> Path:
        """
        Write scenario-level labels with margins and tiers.
        """
        filepath = self._check_file(filename)
        
        records = []
        for result in results:
            records.append({
                "scenario_id": result.scenario_id,
                # Overall tier (primary label)
                "overall_tier": result.overall_tier,
                # Stress scores
                "stress_max": result.stress_max,
                "stress_mean": result.stress_mean,
                # Voltage
                "v_min_overall": result.v_min_overall,
                "v_max_overall": result.v_max_overall,
                "voltage_tier": result.voltage_tier,
                # Thermal
                "max_line_loading": result.max_line_loading,
                "max_trafo_loading": result.max_trafo_loading,
                "thermal_tier": result.thermal_tier,
                # Worst margins
                "worst_margin_v_under": result.worst_margin_v_under,
                "worst_margin_v_over": result.worst_margin_v_over,
                "worst_margin_line": result.worst_margin_line,
                "worst_margin_trafo": result.worst_margin_trafo,
                # Max severities
                "max_severity_v_under": result.max_severity_v_under,
                "max_severity_v_over": result.max_severity_v_over,
                "max_severity_line": result.max_severity_line,
                "max_severity_trafo": result.max_severity_trafo,
                # Convergence
                "converged_steps": result.converged_steps,
                "total_steps": result.total_steps,
                "convergence_rate": result.converged_steps / result.total_steps if result.total_steps > 0 else 0.0,
                # EV metrics
                "total_ev_energy_mwh": result.ev_energy_mwh,
                "peak_ev_power_mw": result.peak_ev_mw,
            })
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        # Tier distribution
        tier_counts = df['overall_tier'].value_counts().to_dict()
        
        self.manifest["files"]["labels"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_scenarios": len(records),
            "tier_distribution": tier_counts,
        }
        
        self.manifest["statistics"]["tier_distribution"] = tier_counts
        self.manifest["statistics"]["total_scenarios"] = len(records)
        self.manifest["statistics"]["convergence_rate"] = df["convergence_rate"].mean()
        self.manifest["statistics"]["stress_max_mean"] = df["stress_max"].mean()
        self.manifest["statistics"]["stress_max_std"] = df["stress_max"].std()
        
        return filepath
    
    def write_zone_stress(
        self,
        zone_results: List[Dict[str, Any]],
        filename: str = "zone_stress.parquet",
    ) -> Path:
        """
        Write per-zone stress results.
        
        Phase 1 Architecture Section 3.4: Zone-Level Stress
        Each zone is defined by an MV/LV transformer subtree.
        
        Args:
            zone_results: List of dicts with zone stress information
                Each dict should have:
                - scenario_id: str
                - zone_id: str
                - zone_type: str ('transformer_lv', 'feeder', etc.)
                - v_min: float
                - v_max: float
                - max_loading: float
                - stress_score: float
                - tier: str
        """
        if not zone_results:
            return None
        
        filepath = self._check_file(filename)
        
        df = pd.DataFrame(zone_results)
        df.to_parquet(filepath, index=False)
        
        # Statistics by zone
        zone_stats = df.groupby('zone_id').agg({
            'stress_score': ['mean', 'max', 'std'],
            'tier': lambda x: x.value_counts().to_dict(),
        }).to_dict()
        
        self.manifest["files"]["zone_stress"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_zones": df['zone_id'].nunique(),
            "n_records": len(df),
        }
        
        self.manifest["statistics"]["zone_count"] = df['zone_id'].nunique()
        
        return filepath
    
    def write_zone_timeseries(
        self,
        zone_ts_results: List[Dict[str, Any]],
        filename: str = "zone_timeseries.parquet",
    ) -> Path:
        """
        Write per-timestep per-zone stress traces.
        
        This is the detailed zone-level output for debugging and analysis.
        
        Args:
            zone_ts_results: List of dicts with per-timestep zone metrics
                Each dict should have:
                - scenario_id: str
                - zone_id: str
                - timestep: int
                - v_min: float
                - v_max: float
                - max_loading: float
                - stress_score: float
        """
        if not zone_ts_results:
            return None
        
        filepath = self._check_file(filename)
        
        df = pd.DataFrame(zone_ts_results)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["zone_timeseries"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_records": len(df),
        }
        
        return filepath
    
    def write_scenario_metadata(
        self,
        scenarios: List[Dict[str, Any]],
        filename: str = "scenario_metadata.parquet",
    ) -> Path:
        """
        Write enhanced scenario metadata including N_sessions, site_mix, placement_policy.
        
        Phase 1 Architecture Section 3.3: Count-Growth Scenarios
        """
        filepath = self._check_file(filename)
        
        records = []
        for spec in scenarios:
            record = {
                "scenario_id": spec.get("scenario_id"),
                "feeder_id": spec.get("feeder_id", "unknown"),
                "start_step": spec.get("start_step"),
                "horizon_steps": spec.get("horizon_steps"),
                # Count-growth primary knob
                "n_sessions": spec.get("n_sessions", len(spec.get("evs", []))),
                "n_evs": len(spec.get("evs", [])),
                # Alpha fine-tuning
                "alpha": spec.get("alpha", 1.0),
                "target_tier": spec.get("target_tier"),
                # Placement policy
                "placement_policy": spec.get("placement_policy", "uniform"),
            }
            
            # Site mix
            site_mix = spec.get("site_mix", {})
            for site, weight in site_mix.items():
                record[f"site_mix_{site}"] = weight
            
            # Actual site counts
            actual_counts = spec.get("actual_site_counts", {})
            for site, count in actual_counts.items():
                record[f"site_count_{site}"] = count
            
            # EV summary
            evs = spec.get("evs", [])
            if evs:
                record["total_ev_energy_kwh"] = sum(ev.get("energy_kwh", 0) for ev in evs)
                record["avg_ev_duration_hours"] = np.mean([ev.get("duration_hours", 0) for ev in evs]) if evs else 0
                record["ev_buses"] = ",".join(str(ev["bus"]) for ev in evs)
            
            records.append(record)
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["scenario_metadata"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_scenarios": len(records),
            "n_sessions_range": (int(df["n_sessions"].min()), int(df["n_sessions"].max())) if len(df) > 0 else (0, 0),
            "alpha_range": (float(df["alpha"].min()), float(df["alpha"].max())) if len(df) > 0 else (1.0, 1.0),
        }
        
        return filepath
    
    def write_opf_repair_results(
        self,
        repair_results: List['OPFRepairResult'],
        filename: str = "opf_repair.parquet",
    ) -> Path:
        """
        Write detailed OPF repair results (curtailment oracle).
        
        Phase 1 Architecture Section 3.5: OPF Repair Oracle
        """
        if not repair_results:
            return None
        
        filepath = self._check_file(filename)
        
        records = []
        for result in repair_results:
            record = result.to_dict() if hasattr(result, 'to_dict') else dict(result)
            records.append(record)
        
        # Flatten nested dicts for parquet compatibility
        flat_records = []
        for r in records:
            flat = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
            
            # Serialize complex fields as JSON strings
            if 'curtailment_trace' in r:
                flat['curtailment_trace_json'] = json.dumps(r['curtailment_trace'])
            if 'bus_curtailment_mwh' in r:
                flat['bus_curtailment_json'] = json.dumps(r['bus_curtailment_mwh'])
            
            flat_records.append(flat)
        
        df = pd.DataFrame(flat_records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["opf_repair"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_scenarios": len(records),
            "n_scenarios_with_curtailment": sum(1 for r in records if r.get('curtailment_fraction', 0) > 0),
            "avg_curtailment_fraction": np.mean([r.get('curtailment_fraction', 0) for r in records]),
        }
        
        return filepath
    
    def write_repair_info(
        self,
        repair_infos: List[Dict[str, Any]],
        filename: str = "repair_info.parquet",
    ) -> Path:
        """
        Write OPF repair information (curtailment oracle).
        """
        if not repair_infos:
            return None
        
        filepath = self._check_file(filename)
        
        records = []
        for info in repair_infos:
            records.append({
                "scenario_id": info.get("scenario_id"),
                "timesteps_with_violations": info.get("timesteps_with_violations", 0),
                "timesteps_repaired": info.get("timesteps_repaired", 0),
                "total_curtailment_mwh": info.get("total_curtailment_mwh", 0.0),
                "curtailment_fraction": info.get("curtailment_fraction", 0.0),
            })
        
        df = pd.DataFrame(records)
        df.to_parquet(filepath, index=False)
        
        self.manifest["files"]["repair_info"] = {
            "filename": filename,
            "format": "parquet",
            "columns": list(df.columns),
            "n_scenarios_with_repairs": sum(1 for r in records if r["timesteps_repaired"] > 0),
        }
        
        return filepath
    
    def set_stress_config(self, config: StressConfig):
        """Record stress configuration for reproducibility."""
        self.manifest["stress_config"] = {
            "v_min_limit": config.v_min_limit,
            "v_max_limit": config.v_max_limit,
            "v_near_low": config.v_near_low,
            "v_near_high": config.v_near_high,
            "line_loading_limit": config.line_loading_limit,
            "trafo_loading_limit": config.trafo_loading_limit,
            "thermal_near_limit": config.thermal_near_limit,
            "delta_v": config.delta_v,
            "delta_line": config.delta_line,
            "delta_trafo": config.delta_trafo,
            "severity_exponent": config.severity_exponent,
            "w_v_under": config.w_v_under,
            "w_v_over": config.w_v_over,
            "w_line": config.w_line,
            "w_trafo": config.w_trafo,
            "w_nonconv": config.w_nonconv,
            "nonconv_severity": config.nonconv_severity,
            "safe_near_boundary": config.safe_near_boundary,
            "near_violation_boundary": config.near_violation_boundary,
        }
    
    def set_source_metadata(
        self,
        simbench_path: str | Path,
        acn_session_path: str | Path,
        acn_timeseries_path: Optional[str | Path] = None,
    ):
        """Record source data paths."""
        self.manifest["sources"]["simbench"] = {"path": str(simbench_path)}
        if acn_session_path:
            self.manifest["sources"]["acn_sessions"] = {"path": str(acn_session_path)}
        if acn_timeseries_path:
            self.manifest["sources"]["acn_timeseries"] = {"path": str(acn_timeseries_path)}
    
    def set_config(self, **kwargs):
        """Record configuration."""
        self.manifest["config"].update(kwargs)
    
    def write_manifest(self, filename: str = "manifest.json") -> Path:
        """Write the manifest file."""
        filepath = self._check_file(filename)
        self.manifest["finalized_at"] = datetime.utcnow().isoformat() + "Z"
        
        with open(filepath, 'w') as f:
            json.dump(self.manifest, f, indent=2, default=str)
        
        return filepath
    
    def write_all_v2(
        self,
        net: pp.pandapowerNet,
        grid_index,
        scenarios: List[Dict[str, Any]],
        results: List[ScenarioStressResult],
        stress_config: Optional[StressConfig] = None,
        repair_infos: Optional[List[Dict[str, Any]]] = None,
        config: Optional[Dict[str, Any]] = None,
        simbench_path: Optional[str | Path] = None,
        acn_session_path: Optional[str | Path] = None,
    ) -> Dict[str, Path]:
        """
        Write complete Phase 1 V2 dataset.
        """
        paths = {}
        
        # Metadata
        if simbench_path or acn_session_path:
            self.set_source_metadata(
                simbench_path=simbench_path or "",
                acn_session_path=acn_session_path or "",
            )
        
        if config:
            self.set_config(**config)
        
        if stress_config:
            self.set_stress_config(stress_config)
        
        # Write files
        paths["network"] = self.write_network(net)
        paths["grid_index"] = self.write_grid_index(grid_index)
        paths["scenarios"] = self.write_scenarios(scenarios)
        paths["timeseries_margins"] = self.write_timeseries_outputs_v2(results)
        paths["labels"] = self.write_labels_v2(results)
        
        if repair_infos:
            paths["repair_info"] = self.write_repair_info(repair_infos)
        
        paths["manifest"] = self.write_manifest()
        
        # Summary
        print(f"Phase 1 V2 dataset written to: {self.output_dir}")
        print(f"  - {len(scenarios)} scenarios")
        print(f"  - {sum(r.total_steps for r in results)} total timesteps")
        print(f"  - Tier distribution: {self.manifest['statistics'].get('tier_distribution', {})}")
        if repair_infos:
            repaired = sum(1 for r in repair_infos if r.get("timesteps_repaired", 0) > 0)
            print(f"  - Scenarios with OPF repairs: {repaired}")
        
        return paths


def load_phase1_dataset_v2(dataset_dir: str | Path) -> Dict[str, Any]:
    """
    Load a Phase 1 V2 dataset.
    """
    dataset_dir = Path(dataset_dir)
    result = {}
    
    # Manifest
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            result["manifest"] = json.load(f)
    
    # Network
    net_path = dataset_dir / "net.p"
    if net_path.exists():
        result["net"] = pp.from_pickle(net_path)
    
    # Grid index
    grid_index_path = dataset_dir / "grid_index.json"
    if grid_index_path.exists():
        with open(grid_index_path) as f:
            result["grid_index"] = json.load(f)
    
    # Scenarios
    scenarios_path = dataset_dir / "scenarios.parquet"
    if scenarios_path.exists():
        result["scenarios"] = pd.read_parquet(scenarios_path)
    
    scenarios_full_path = dataset_dir / "scenarios_full.json"
    if scenarios_full_path.exists():
        with open(scenarios_full_path) as f:
            result["scenarios_full"] = json.load(f)
    
    # Labels
    labels_path = dataset_dir / "labels.parquet"
    if labels_path.exists():
        result["labels"] = pd.read_parquet(labels_path)
    
    # Timeseries margins
    margins_path = dataset_dir / "timeseries_margins.parquet"
    if margins_path.exists():
        result["timeseries_margins"] = pd.read_parquet(margins_path)
    
    # Repair info
    repair_path = dataset_dir / "repair_info.parquet"
    if repair_path.exists():
        result["repair_info"] = pd.read_parquet(repair_path)
    
    return result


# ============================================================================
# DASHBOARD BUNDLE EXPORT
# ============================================================================

def export_dashboard_bundle(
    phase1_output_dir: str | Path,
    dashboard_bundle_dir: str | Path,
    simbench_path: str | Path,
    results: Optional[List[ScenarioStressResult]] = None,
    overwrite: bool = True,
) -> Dict[str, Path]:
    """
    Export dashboard-ready JSON bundle from Phase 1 output.
    
    Creates a structured bundle for the React dashboard with:
    - nodes.json: Bus geometry (lat/lon)
    - edges.json: Line/trafo connections
    - scenarios.json: Scenario list with headline KPIs
    - manifest.json: Thresholds, orders, metadata
    - kpis_dataset.json: Dataset-level summary
    - demo_scenarios.json: 3 IDs for demo (safe/near/violation)
    - scenario_payloads/<scenario_id>.json: Per-scenario full data
    
    Args:
        phase1_output_dir: Path to Phase 1 dataset output
        dashboard_bundle_dir: Path to write dashboard bundle
        simbench_path: Path to SimBench data (for coordinates)
        results: Optional list of ScenarioStressResult (if None, loads from disk)
        overwrite: Whether to overwrite existing files
    
    Returns:
        Dict mapping file type to path
    """
    from offline.build_net import load_coordinates, export_network_geo
    
    phase1_dir = Path(phase1_output_dir)
    bundle_dir = Path(dashboard_bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    
    paths = {}
    
    # ── Load Phase 1 data ──
    data = load_phase1_dataset_v2(phase1_dir)
    net = data.get("net")
    manifest_src = data.get("manifest", {})
    
    # Load labels (try parquet first, then csv)
    labels_df = None
    if (phase1_dir / "labels.parquet").exists():
        labels_df = pd.read_parquet(phase1_dir / "labels.parquet")
    elif (phase1_dir / "labels.csv").exists():
        labels_df = pd.read_csv(phase1_dir / "labels.csv")
    
    # Load timeseries (try parquet first, then csv)
    timeseries_df = None
    if (phase1_dir / "timeseries_margins.parquet").exists():
        timeseries_df = pd.read_parquet(phase1_dir / "timeseries_margins.parquet")
    elif (phase1_dir / "timeseries_margins.csv").exists():
        timeseries_df = pd.read_csv(phase1_dir / "timeseries_margins.csv")
    
    if net is None:
        raise ValueError(f"Could not load network from {phase1_dir}")
    
    # ── 1. Export nodes.json ──
    coords_df = load_coordinates(str(simbench_path))
    nodes, edges = export_network_geo(net, coords_df)
    
    nodes_path = bundle_dir / "nodes.json"
    with open(nodes_path, 'w') as f:
        json.dump(nodes, f, indent=2)
    paths["nodes"] = nodes_path
    
    # ── 2. Export edges.json ──
    edges_path = bundle_dir / "edges.json"
    with open(edges_path, 'w') as f:
        json.dump(edges, f, indent=2)
    paths["edges"] = edges_path
    
    # ── 3. Build scenario summaries from results or labels ──
    scenarios_summary = []
    demo_scenarios = {"safe": None, "near": None, "violation": None}
    
    # Try to use ScenarioStressResult objects if provided
    if results is not None:
        for r in results:
            scenario_kpi = {
                "scenario_id": r.scenario_id,
                "overall_tier": r.overall_tier,
                "stress_max": float(r.stress_max),
                "stress_mean": float(r.stress_mean),
                "v_min": float(r.v_min_overall),
                "v_max": float(r.v_max_overall),
                "max_line_loading": float(r.max_line_loading),
                "max_trafo_loading": float(r.max_trafo_loading),
                "ev_energy_mwh": float(r.ev_energy_mwh),
                "worst_bus_id": r.worst_bus_id,
                "worst_line_id": r.worst_line_id,
                "worst_trafo_id": r.worst_trafo_id,
                "worst_timestep": r.worst_timestep,
            }
            scenarios_summary.append(scenario_kpi)
            
            # Track demo scenarios
            tier = r.overall_tier.lower()
            if tier in demo_scenarios and demo_scenarios[tier] is None:
                demo_scenarios[tier] = r.scenario_id
    
    # Fall back to labels dataframe
    elif labels_df is not None:
        for _, row in labels_df.iterrows():
            scenario_kpi = {
                "scenario_id": row.get("scenario_id"),
                "overall_tier": row.get("overall_tier", "safe"),
                "stress_max": float(row.get("stress_max", 0)),
                "stress_mean": float(row.get("stress_mean", 0)),
                "v_min": float(row.get("v_min_overall", 1.0)),
                "v_max": float(row.get("v_max_overall", 1.0)),
                "max_line_loading": float(row.get("max_line_loading", 0)),
                "max_trafo_loading": float(row.get("max_trafo_loading", 0)),
                "ev_energy_mwh": float(row.get("total_ev_energy_mwh", 0)),
                "worst_bus_id": None,  # Not available from labels
                "worst_line_id": None,
                "worst_trafo_id": None,
                "worst_timestep": None,
            }
            scenarios_summary.append(scenario_kpi)
            
            tier = str(row.get("overall_tier", "safe")).lower()
            if tier in demo_scenarios and demo_scenarios[tier] is None:
                demo_scenarios[tier] = row.get("scenario_id")
    
    # ── 4. Export scenarios.json ──
    scenarios_path = bundle_dir / "scenarios.json"
    with open(scenarios_path, 'w') as f:
        json.dump(scenarios_summary, f, indent=2)
    paths["scenarios"] = scenarios_path
    
    # ── 5. Export demo_scenarios.json ──
    demo_path = bundle_dir / "demo_scenarios.json"
    with open(demo_path, 'w') as f:
        json.dump(demo_scenarios, f, indent=2)
    paths["demo_scenarios"] = demo_path
    
    # ── 6. Export manifest.json with thresholds and orders ──
    stress_config = manifest_src.get("stress_config", {})
    
    manifest = {
        "version": "1.0.0",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "feeder_id": manifest_src.get("sources", {}).get("simbench", {}).get("path", "unknown"),
        "horizon_steps": manifest_src.get("config", {}).get("horizon_steps", 96),
        "time_resolution_minutes": manifest_src.get("config", {}).get("time_resolution_minutes", 15),
        
        # Element order arrays (for mapping array indices to network elements)
        "bus_order": list(net.bus.index),
        "line_order": list(net.line.index),
        "trafo_order": list(net.trafo.index),
        
        # Thresholds for coloring
        "thresholds": {
            "v_min_limit": stress_config.get("v_min_limit", 0.95),
            "v_max_limit": stress_config.get("v_max_limit", 1.05),
            "v_near_low": stress_config.get("v_near_low", 0.97),
            "v_near_high": stress_config.get("v_near_high", 1.03),
            "line_loading_limit": stress_config.get("line_loading_limit", 100.0),
            "trafo_loading_limit": stress_config.get("trafo_loading_limit", 100.0),
            "thermal_near_limit": stress_config.get("thermal_near_limit", 90.0),
        },
        
        # Statistics
        "n_scenarios": len(scenarios_summary),
        "n_buses": len(net.bus),
        "n_lines": len(net.line),
        "n_trafos": len(net.trafo),
        "tier_distribution": manifest_src.get("statistics", {}).get("tier_distribution", {}),
    }
    
    manifest_path = bundle_dir / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    paths["manifest"] = manifest_path
    
    # ── 7. Export kpis_dataset.json ──
    kpis = {
        "total_scenarios": len(scenarios_summary),
        "tier_distribution": manifest_src.get("statistics", {}).get("tier_distribution", {}),
        "convergence_rate": manifest_src.get("statistics", {}).get("convergence_rate", 1.0),
        "stress_max_mean": manifest_src.get("statistics", {}).get("stress_max_mean", 0.0),
        "stress_max_std": manifest_src.get("statistics", {}).get("stress_max_std", 0.0),
    }
    
    if labels_df is not None:
        # Try different column names for v_min
        v_min_col = None
        for col in ["v_min_overall", "v_min", "vmin"]:
            if col in labels_df.columns:
                v_min_col = col
                break
        if v_min_col:
            kpis["v_min_global"] = float(labels_df[v_min_col].min())
        
        # Try different column names for line loading
        loading_col = None
        for col in ["max_line_loading", "line_loading_max", "line_loading"]:
            if col in labels_df.columns:
                loading_col = col
                break
        if loading_col:
            kpis["max_line_loading_global"] = float(labels_df[loading_col].max())
    
    kpis_path = bundle_dir / "kpis_dataset.json"
    with open(kpis_path, 'w') as f:
        json.dump(kpis, f, indent=2)
    paths["kpis_dataset"] = kpis_path
    
    # ── 8. Export scenario_payloads/<scenario_id>.json ──
    payloads_dir = bundle_dir / "scenario_payloads"
    payloads_dir.mkdir(exist_ok=True)
    
    if results is not None:
        # Export from ScenarioStressResult objects
        for r in results:
            payload = {
                "scenario_id": r.scenario_id,
                # Scenario-level KPIs
                "overall_tier": r.overall_tier,
                "voltage_tier": r.voltage_tier,
                "thermal_tier": r.thermal_tier,
                "stress_max": float(r.stress_max),
                "stress_mean": float(r.stress_mean),
                "v_min": float(r.v_min_overall),
                "v_max": float(r.v_max_overall),
                "max_line_loading": float(r.max_line_loading),
                "max_trafo_loading": float(r.max_trafo_loading),
                "ev_energy_mwh": float(r.ev_energy_mwh),
                "peak_ev_mw": float(r.peak_ev_mw),
                
                # Worst element IDs
                "worst_bus_id": r.worst_bus_id,
                "worst_line_id": r.worst_line_id,
                "worst_trafo_id": r.worst_trafo_id,
                "worst_timestep": r.worst_timestep,
                
                # Timestep series
                "timeseries": {
                    "v_min": r.v_min_trace,
                    "v_max": r.v_max_trace,
                    "line_loading_max": r.line_loading_trace,
                    "trafo_loading_max": r.trafo_loading_trace,
                    "stress": r.stress_trace,
                },
                
                # Per-element worst-case arrays
                "bus_vmin_over_horizon": r.bus_vmin_over_horizon,
                "line_loading_max_over_horizon": r.line_loading_max_over_horizon,
                "trafo_loading_max_over_horizon": r.trafo_loading_max_over_horizon,
                
                # Health percentages (for nuanced grid status display)
                "buses_safe_pct": float(r.buses_safe_pct),
                "buses_near_pct": float(r.buses_near_pct),
                "buses_violation_pct": float(r.buses_violation_pct),
                "lines_safe_pct": float(r.lines_safe_pct),
                "lines_violation_pct": float(r.lines_violation_pct),
                "trafos_safe_pct": float(r.trafos_safe_pct),
                "trafos_violation_pct": float(r.trafos_violation_pct),
                "n_buses_violation": int(r.n_buses_violation),
                "n_lines_violation": int(r.n_lines_violation),
                "n_trafos_violation": int(r.n_trafos_violation),
            }
            
            payload_path = payloads_dir / f"{r.scenario_id}.json"
            with open(payload_path, 'w') as f:
                json.dump(payload, f, indent=2)
    
    elif timeseries_df is not None:
        # Export from timeseries dataframe (less complete but still useful)
        for scenario_id in timeseries_df["scenario_id"].unique():
            ts_data = timeseries_df[timeseries_df["scenario_id"] == scenario_id]
            scenario_kpi = next(
                (s for s in scenarios_summary if s["scenario_id"] == scenario_id),
                {}
            )
            
            payload = {
                "scenario_id": scenario_id,
                "overall_tier": scenario_kpi.get("overall_tier", "safe"),
                "stress_max": scenario_kpi.get("stress_max", 0),
                "v_min": scenario_kpi.get("v_min", 1.0),
                "v_max": scenario_kpi.get("v_max", 1.0),
                "max_line_loading": scenario_kpi.get("max_line_loading", 0),
                "max_trafo_loading": scenario_kpi.get("max_trafo_loading", 0),
                "ev_energy_mwh": scenario_kpi.get("ev_energy_mwh", 0),
                
                # Timestep series from dataframe
                "timeseries": {
                    "v_min": ts_data["v_min"].tolist(),
                    "v_max": ts_data["v_max"].tolist(),
                    "line_loading_max": ts_data["line_loading_max"].tolist(),
                    "trafo_loading_max": ts_data["trafo_loading_max"].tolist(),
                    "stress": ts_data["stress_score"].tolist(),
                },
                
                # Empty arrays - not available from timeseries alone
                "bus_vmin_over_horizon": [],
                "line_loading_max_over_horizon": [],
                "trafo_loading_max_over_horizon": [],
            }
            
            payload_path = payloads_dir / f"{scenario_id}.json"
            with open(payload_path, 'w') as f:
                json.dump(payload, f, indent=2)
    
    paths["scenario_payloads"] = payloads_dir
    
    # ── Summary ──
    print(f"Dashboard bundle exported to: {bundle_dir}")
    print(f"  - {len(nodes)} nodes with coordinates")
    print(f"  - {len(edges)} edges (lines + trafos)")
    print(f"  - {len(scenarios_summary)} scenarios")
    print(f"  - Demo scenarios: {demo_scenarios}")
    
    return paths

