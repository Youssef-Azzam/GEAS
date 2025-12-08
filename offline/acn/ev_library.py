
import numpy as np
import random
import re
import json
from typing import List, Dict, Optional, Set, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
import pandas as pd
from offline.acn.read_acn import LoadSessions, BuildTimeSeriesIndex
from offline.acn.session_to_timeseries import SessionToTimeSeries, SessionQuality


class SessionSource(Enum):
    """Source path for session data."""
    PATH_A = "A"  # Matched sessions with time series
    PATH_B = "B"  # Synthetic/approximated profiles
    PATH_C = "C"  # Orphan time series (no session metadata)


@dataclass
class SiteConfig:
    """Configuration for a single ACN site."""
    sessions_json_path: Union[str, Path]
    timeseries_dir: Union[str, Path]
    timezone: str = "America/Los_Angeles"
    station_rating_kw: Optional[Dict[str, float]] = None  # station_id -> max kW
    
    def __post_init__(self):
        self.sessions_json_path = Path(self.sessions_json_path)
        self.timeseries_dir = Path(self.timeseries_dir)


@dataclass
class EVSessionCurve:
    """Charging session with power curve and metadata."""
    session_id: str
    power_curve: np.ndarray  # kW, 15-min intervals
    energy_kwh: float
    duration: int  # steps (15-min intervals)
    
    # New fields for Path A/B/C tracking
    source_path: SessionSource = SessionSource.PATH_A
    site: str = ""
    quality: Optional[SessionQuality] = None
    has_timeseries: bool = True
    station_id: Optional[str] = None
    
    @property
    def duration_hours(self) -> float:
        return self.duration * 0.25  # 15 min = 0.25 hours


def _normalize_session_id(sid: str) -> str:
    """
    Normalize session ID to match CSV filename format.
    
    JSON sessionID format: "1_1_179_800_2018-09-05 11:04:12.876087"
    CSV filename format:   "1-1-179-800-2018-09-05T11-04-12-876087"
    
    Steps:
    1. Replace underscores with dashes in station part
    2. Replace space with 'T'
    3. Replace colons with dashes
    4. Replace periods with dashes (for microseconds)
    """
    if not sid:
        return sid
    
    # Pattern: station_part_date time.microseconds
    # e.g., "1_1_179_800_2018-09-05 11:04:12.876087"
    
    # Split on the date portion (find YYYY-MM-DD pattern)
    date_match = re.search(r'(\d{4}-\d{2}-\d{2})', sid)
    if not date_match:
        # Can't normalize, return as-is
        return sid.replace('_', '-')
    
    date_start = date_match.start()
    
    # Station part: everything before the date, replace underscores
    station_part = sid[:date_start].rstrip('_').replace('_', '-')
    
    # Date-time part: normalize format
    datetime_part = sid[date_start:]
    
    # Replace space with T, colons with dashes, periods with dashes
    datetime_part = datetime_part.replace(' ', 'T')
    datetime_part = datetime_part.replace(':', '-')
    datetime_part = datetime_part.replace('.', '-')
    
    normalized = f"{station_part}-{datetime_part}"
    return normalized


class EVLibrary:
    """
    Multi-site EV session library with Path A/B/C separation.
    
    Phase 1 Architecture Key Features:
    1. Multi-site support (Caltech, JPL, Office1)
    2. Cache building for efficient reuse
    3. Path A: Matched sessions with time series (primary)
    4. Path B: Synthetic/approximated profiles (fallback)
    5. Path C: Orphan time series as shape library
    6. Quality filtering for Path A sessions
    
    Usage:
        # Multi-site configuration
        site_configs = {
            "caltech": SiteConfig(sessions_json, timeseries_dir),
            "jpl": SiteConfig(sessions_json, timeseries_dir),
        }
        library = EVLibrary(site_configs=site_configs)
        
        # Or legacy single-site
        library = EVLibrary(acn_path=ts_dir, session_json_path=sessions_json)
        
        # Build cache for efficient reuse
        library.build_cache(cache_dir)
        
        # Sample from Path A (matched sessions)
        curves = library.sample_profile_pathA(n=10, quality_filter=True)
    """
    
    def __init__(
        self,
        site_configs: Optional[Dict[str, SiteConfig]] = None,
        acn_path: Optional[str] = None,  # Legacy
        session_json_path: Optional[str] = None,  # Legacy
    ):
        # Multi-site storage
        self.sites: Dict[str, SiteConfig] = {}
        self.ts_indices: Dict[str, Dict[str, str]] = {}  # site -> {normalized_id -> path}
        self.sessions_dfs: Dict[str, pd.DataFrame] = {}  # site -> sessions DataFrame
        
        # Combined indices
        self._sid_to_normalized: Dict[str, str] = {}
        self._normalized_to_sid: Dict[str, str] = {}
        self._valid_session_ids: List[str] = []  # Path A sessions
        self._session_to_site: Dict[str, str] = {}  # session_id -> site
        
        # Orphan time series (Path C)
        self._orphan_timeseries: Dict[str, Dict[str, str]] = {}  # site -> {ts_key -> path}
        
        # Cache
        self.cache: Dict[str, EVSessionCurve] = {}
        self._cache_built = False
        
        # Initialize from configs
        if site_configs:
            for site_name, config in site_configs.items():
                self._add_site(site_name, config)
        elif acn_path and session_json_path:
            # Legacy single-site mode
            legacy_config = SiteConfig(
                sessions_json_path=session_json_path,
                timeseries_dir=acn_path,
            )
            self._add_site("default", legacy_config)
        
        # Build session index
        self._build_session_index()
    
    def _add_site(self, site_name: str, config: SiteConfig):
        """Add a site to the library."""
        self.sites[site_name] = config
        
        # Build time series index
        self.ts_indices[site_name] = self._build_ts_index_for_site(config.timeseries_dir)
        
        # Load sessions
        self.sessions_dfs[site_name] = self._load_sessions_for_site(config.sessions_json_path)
    
    def _build_ts_index_for_site(self, timeseries_dir: Path) -> Dict[str, str]:
        """Build time series index for a single site."""
        ts_index = {}
        ts_dir = Path(timeseries_dir)
        
        if not ts_dir.exists():
            return ts_index
        
        # Handle nested structure (garage subdirectories)
        for item in ts_dir.rglob("*.csv.gz"):
            if item.name.startswith("."):
                continue
            # Extract key from filename (without .csv.gz)
            key = item.stem.replace(".csv", "")
            ts_index[key] = str(item)
        
        return ts_index
    
    def _load_sessions_for_site(self, sessions_json_path: Path) -> pd.DataFrame:
        """Load sessions from JSON file."""
        try:
            with open(sessions_json_path, "r") as f:
                data = json.load(f)
            
            items = data.get("_items", [])
            if not items:
                return pd.DataFrame()
            
            df = pd.DataFrame(items)
            return df
        except Exception as e:
            print(f"Warning: Could not load sessions from {sessions_json_path}: {e}")
            return pd.DataFrame()
    
    def _build_session_index(self):
        """Build unified index across all sites."""
        total_matched = 0
        total_sessions = 0
        
        for site_name in self.sites:
            sessions_df = self.sessions_dfs.get(site_name, pd.DataFrame())
            ts_index = self.ts_indices.get(site_name, {})
            
            if sessions_df.empty:
                continue
            
            matched_count = 0
            for sid in sessions_df['sessionID'].values:
                sid_str = str(sid)
                normalized = _normalize_session_id(sid_str)
                
                self._sid_to_normalized[sid_str] = normalized
                self._normalized_to_sid[normalized] = sid_str
                self._session_to_site[sid_str] = site_name
                
                if normalized in ts_index:
                    self._valid_session_ids.append(sid_str)
                    matched_count += 1
            
            total_matched += matched_count
            total_sessions += len(sessions_df)
            
            # Find orphan time series (files without matching sessions)
            session_keys = set(self._sid_to_normalized.values())
            orphans = {k: v for k, v in ts_index.items() if k not in session_keys}
            if orphans:
                self._orphan_timeseries[site_name] = orphans
            
            print(f"EVLibrary[{site_name}]: Matched {matched_count}/{len(sessions_df)} sessions")
        
        if total_sessions > 0:
            rate = total_matched / total_sessions * 100
            print(f"EVLibrary Total: {total_matched}/{total_sessions} ({rate:.1f}%) matched")
    
    # =========================================================================
    # CACHE BUILDING
    # =========================================================================
    
    def build_cache(self, cache_dir: Path, force: bool = False) -> None:
        """
        Build cache files for efficient reuse.
        
        Creates:
            - sessions.parquet: All sessions with match status
            - profiles_matched.parquet: Path A profiles with quality
            - profiles_orphan.parquet: Path C profiles (optional)
            - cache_meta.json: Schema version, build info
        """
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        meta_file = cache_dir / "cache_meta.json"
        if meta_file.exists() and not force:
            print(f"Cache already exists at {cache_dir}. Use force=True to rebuild.")
            return
        
        # Build sessions DataFrame with match info
        all_sessions = []
        for site_name, sessions_df in self.sessions_dfs.items():
            if sessions_df.empty:
                continue
            
            df = sessions_df.copy()
            df["site"] = site_name
            df["has_timeseries"] = df["sessionID"].apply(
                lambda x: str(x) in self._valid_session_ids
            )
            all_sessions.append(df)
        
        if all_sessions:
            combined_sessions = pd.concat(all_sessions, ignore_index=True)
            combined_sessions.to_parquet(cache_dir / "sessions.parquet")
            print(f"Wrote {len(combined_sessions)} sessions to cache")
        
        # Build matched profiles with quality
        matched_profiles = []
        for sid in self._valid_session_ids[:1000]:  # Limit for performance
            curve = self.get_curve(sid, with_quality=True)
            if curve and curve.quality:
                matched_profiles.append({
                    "session_id": sid,
                    "site": curve.site,
                    "energy_kwh": curve.energy_kwh,
                    "duration": curve.duration,
                    "peak_kw": curve.quality.peak_kw,
                    "gap_fraction": curve.quality.gap_fraction,
                    "has_big_gaps": curve.quality.has_big_gaps,
                    "is_suspicious": curve.quality.is_suspicious,
                })
        
        if matched_profiles:
            pd.DataFrame(matched_profiles).to_parquet(cache_dir / "profiles_matched.parquet")
        
        # Write metadata
        meta = {
            "schema_version": "1.0",
            "n_sites": len(self.sites),
            "n_sessions": sum(len(df) for df in self.sessions_dfs.values()),
            "n_matched": len(self._valid_session_ids),
            "n_orphans": sum(len(o) for o in self._orphan_timeseries.values()),
            "sites": list(self.sites.keys()),
        }
        with open(meta_file, "w") as f:
            json.dump(meta, f, indent=2)
        
        self._cache_built = True
        print(f"Cache built at {cache_dir}")
    
    @classmethod
    def from_cache(cls, cache_dir: Path) -> "EVLibrary":
        """Load library from cache (fast path)."""
        cache_dir = Path(cache_dir)
        
        # Load metadata
        with open(cache_dir / "cache_meta.json", "r") as f:
            meta = json.load(f)
        
        # Create empty library
        library = cls.__new__(cls)
        library.sites = {}
        library.ts_indices = {}
        library.sessions_dfs = {}
        library._sid_to_normalized = {}
        library._normalized_to_sid = {}
        library._valid_session_ids = []
        library._session_to_site = {}
        library._orphan_timeseries = {}
        library.cache = {}
        library._cache_built = True
        
        # Load sessions
        sessions_file = cache_dir / "sessions.parquet"
        if sessions_file.exists():
            sessions_df = pd.read_parquet(sessions_file)
            
            for site in sessions_df["site"].unique():
                library.sessions_dfs[site] = sessions_df[sessions_df["site"] == site]
            
            for _, row in sessions_df.iterrows():
                sid = str(row["sessionID"])
                site = row["site"]
                library._session_to_site[sid] = site
                if row.get("has_timeseries", False):
                    library._valid_session_ids.append(sid)
        
        return library
    
    # =========================================================================
    # PATH A: MATCHED SESSIONS WITH TIME SERIES
    # =========================================================================
    
    def sample_profile_pathA(
        self,
        n: int,
        site_weights: Optional[Dict[str, float]] = None,
        quality_filter: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> List[EVSessionCurve]:
        """
        Sample n profiles from Path A (matched sessions with time series).
        
        Args:
            n: Number of profiles to sample
            site_weights: Optional weights for site sampling (e.g., {"caltech": 0.5, "jpl": 0.5})
            quality_filter: If True, exclude suspicious/gappy sessions
            rng: Random generator
            
        Returns:
            List of EVSessionCurve objects with source_path=PATH_A
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Filter valid sessions by quality if needed
        candidates = self._valid_session_ids.copy()
        
        if quality_filter and self._cache_built:
            # Filter by cached quality
            candidates = [sid for sid in candidates if self._passes_quality_filter(sid)]
        
        if not candidates:
            return []
        
        # Apply site weights if provided
        if site_weights:
            candidates = self._weighted_site_sample(candidates, site_weights, n, rng)
        else:
            # Random sample
            n_sample = min(n, len(candidates))
            candidates = list(rng.choice(candidates, size=n_sample, replace=True))
        
        # Load curves
        curves = []
        for sid in candidates[:n]:
            curve = self.get_curve(sid, with_quality=True)
            if curve:
                curve.source_path = SessionSource.PATH_A
                curves.append(curve)
        
        return curves
    
    def _passes_quality_filter(self, session_id: str) -> bool:
        """Check if session passes quality filter."""
        curve = self.cache.get(session_id)
        if curve and curve.quality:
            return not curve.quality.is_suspicious and not curve.quality.has_big_gaps
        return True  # Assume passes if not cached
    
    def _weighted_site_sample(
        self,
        candidates: List[str],
        site_weights: Dict[str, float],
        n: int,
        rng: np.random.Generator,
    ) -> List[str]:
        """Sample from candidates respecting site weights."""
        # Group by site
        by_site: Dict[str, List[str]] = {}
        for sid in candidates:
            site = self._session_to_site.get(sid, "default")
            if site not in by_site:
                by_site[site] = []
            by_site[site].append(sid)
        
        # Normalize weights
        total_weight = sum(site_weights.values())
        norm_weights = {k: v / total_weight for k, v in site_weights.items()}
        
        # Sample proportionally
        result = []
        for site, weight in norm_weights.items():
            site_n = int(n * weight)
            if site in by_site and site_n > 0:
                sampled = list(rng.choice(by_site[site], size=min(site_n, len(by_site[site])), replace=True))
                result.extend(sampled)
        
        return result
    
    # =========================================================================
    # PATH B: SYNTHETIC/APPROXIMATED PROFILES
    # =========================================================================
    
    def sample_profile_pathB(
        self,
        n: int,
        strategy: str = "constant_power",
        rng: Optional[np.random.Generator] = None,
    ) -> List[EVSessionCurve]:
        """
        Generate n synthetic profiles (Path B fallback).
        
        Args:
            n: Number of profiles
            strategy: "constant_power", "shaped", or "clustered_shapes"
            rng: Random generator
            
        Returns:
            List of EVSessionCurve objects with source_path=PATH_B
        """
        if rng is None:
            rng = np.random.default_rng()
        
        curves = []
        
        # Get session metadata for synthesis
        all_sessions = pd.concat(self.sessions_dfs.values(), ignore_index=True) if self.sessions_dfs else pd.DataFrame()
        
        for i in range(n):
            if strategy == "constant_power":
                # Approximate constant power from session metadata
                if not all_sessions.empty:
                    idx = rng.integers(0, len(all_sessions))
                    session = all_sessions.iloc[idx]
                    energy_kwh = session.get("kWhDelivered", 10.0)
                    
                    # Assume 2-hour session at constant power
                    duration_steps = 8  # 2 hours at 15-min intervals
                    power_kw = energy_kwh / 2.0  # kW = kWh / hours
                    power_curve = np.ones(duration_steps) * power_kw
                else:
                    # Default fallback
                    power_curve = np.ones(8) * 7.2  # 2h at 7.2 kW
                    energy_kwh = 14.4
                    duration_steps = 8
                
                curves.append(EVSessionCurve(
                    session_id=f"synthetic_{i}",
                    power_curve=power_curve,
                    energy_kwh=energy_kwh,
                    duration=duration_steps,
                    source_path=SessionSource.PATH_B,
                    site="synthetic",
                    has_timeseries=False,
                ))
        
        return curves
    
    # =========================================================================
    # LEGACY API COMPATIBILITY
    # =========================================================================
    
    @property
    def sessions(self) -> pd.DataFrame:
        """Legacy: Return combined sessions DataFrame."""
        if self.sessions_dfs:
            return pd.concat(self.sessions_dfs.values(), ignore_index=True)
        return pd.DataFrame()
    
    @property
    def ts_index(self) -> Dict[str, str]:
        """Legacy: Return combined time series index."""
        combined = {}
        for ts_idx in self.ts_indices.values():
            combined.update(ts_idx)
        return combined

    def sample_session_id(self, rng: np.random.Generator) -> Optional[str]:
        """Sample a random session ID that has an available time-series file."""
        if not self._valid_session_ids:
            return None
        
        return str(rng.choice(self._valid_session_ids))

    def get_curve(self, session_id: str, with_quality: bool = True) -> Optional[EVSessionCurve]:
        """
        Get power curve for a session.
        
        Returns EVSessionCurve with power_curve in kW (15-min intervals).
        """
        if session_id in self.cache:
            return self.cache[session_id]
        
        # Normalize session_id to find the time-series file
        normalized = self._sid_to_normalized.get(session_id)
        if not normalized:
            normalized = _normalize_session_id(session_id)
        
        # Find which site this belongs to
        site = self._session_to_site.get(session_id, "default")
        ts_index = self.ts_indices.get(site, {})
        
        path = ts_index.get(normalized)
        if not path:
            # Try combined index
            for site_ts in self.ts_indices.values():
                if normalized in site_ts:
                    path = site_ts[normalized]
                    break
        
        if not path:
            return None
        
        result = SessionToTimeSeries(path)
        power_curve = result.get("power_kw_15min", np.array([]))
        quality = result.get("quality", None)
        
        if len(power_curve) == 0:
            return None
        
        energy_kwh = np.sum(power_curve) * 0.25
        
        obj = EVSessionCurve(
            session_id=session_id,
            power_curve=power_curve,
            energy_kwh=energy_kwh,
            duration=len(power_curve),
            source_path=SessionSource.PATH_A,
            site=site,
            quality=quality if with_quality else None,
            has_timeseries=True,
        )
        self.cache[session_id] = obj
        return obj
    
    def get_valid_session_count(self) -> int:
        """Return number of sessions with available time-series data."""
        return len(self._valid_session_ids)
    
    def get_session_count(self, site: Optional[str] = None) -> int:
        """Return session count for a site or total."""
        if site:
            return len(self.sessions_dfs.get(site, pd.DataFrame()))
        return sum(len(df) for df in self.sessions_dfs.values())
    
    def get_sample_curves(self, n: int = 5, rng: Optional[np.random.Generator] = None) -> List[EVSessionCurve]:
        """Get a sample of curves for debugging/visualization."""
        return self.sample_profile_pathA(n, rng=rng)
