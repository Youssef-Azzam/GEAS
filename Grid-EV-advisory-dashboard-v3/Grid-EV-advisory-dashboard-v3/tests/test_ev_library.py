"""
TDD Tests for ev_library.py - Multi-site caching and Path A/B/C separation.

Tests verify:
1. Multi-site configuration and loading
2. Cache building and persistence
3. Path A/B/C separation
4. Session sampling with quality filters
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from offline.acn.ev_library import (
    EVLibrary,
    EVSessionCurve,
    SiteConfig,
    SessionSource,
)


class TestMultiSiteConfiguration:
    """Tests for multi-site EV library configuration."""
    
    def test_accepts_multiple_site_configs(self, mock_acn_data):
        """Should accept dict of site configurations."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
                timezone="America/Los_Angeles",
            ),
            "jpl": SiteConfig(
                sessions_json_path=mock_acn_data["jpl"]["sessions"],
                timeseries_dir=mock_acn_data["jpl"]["timeseries"],
                timezone="America/Los_Angeles",
            ),
        }
        
        library = EVLibrary(site_configs=site_configs)
        
        assert len(library.sites) == 2
        assert "caltech" in library.sites
        assert "jpl" in library.sites
    
    def test_loads_sessions_per_site(self, mock_acn_data):
        """Should load sessions separately for each site."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        
        library = EVLibrary(site_configs=site_configs)
        
        assert library.get_session_count("caltech") > 0
    
    def test_station_rating_map_optional(self, mock_acn_data):
        """Station rating map should be optional but used if provided."""
        ratings = {"station_001": 7.2, "station_002": 11.0}
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
                station_rating_kw=ratings,
            ),
        }
        
        library = EVLibrary(site_configs=site_configs)
        
        assert library.sites["caltech"].station_rating_kw == ratings


class TestCacheBuilding:
    """Tests for cache building and persistence."""
    
    def test_build_cache_creates_files(self, mock_acn_data, tmp_path):
        """build_cache should create expected files."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        library = EVLibrary(site_configs=site_configs)
        
        cache_dir = tmp_path / "cache"
        library.build_cache(cache_dir)
        
        assert (cache_dir / "sessions.parquet").exists()
        assert (cache_dir / "profiles_matched.parquet").exists() or \
               (cache_dir / "profiles_matched.npz").exists()
        assert (cache_dir / "cache_meta.json").exists()
    
    def test_cache_includes_match_table(self, mock_acn_data, tmp_path):
        """Cache should include matched/orphan classification."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        library = EVLibrary(site_configs=site_configs)
        
        cache_dir = tmp_path / "cache"
        library.build_cache(cache_dir)
        
        sessions_df = pd.read_parquet(cache_dir / "sessions.parquet")
        assert "has_timeseries" in sessions_df.columns
        assert "site" in sessions_df.columns
    
    def test_cache_load_avoids_reparse(self, mock_acn_data, tmp_path):
        """Loading from cache should skip raw file parsing."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        library1 = EVLibrary(site_configs=site_configs)
        cache_dir = tmp_path / "cache"
        library1.build_cache(cache_dir)
        
        # Load from cache
        library2 = EVLibrary.from_cache(cache_dir)
        
        assert library2.get_session_count("caltech") == library1.get_session_count("caltech")
    
    def test_force_rebuild_cache(self, mock_acn_data, tmp_path):
        """force=True should rebuild cache even if exists."""
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        library = EVLibrary(site_configs=site_configs)
        cache_dir = tmp_path / "cache"
        
        library.build_cache(cache_dir)
        first_mtime = (cache_dir / "cache_meta.json").stat().st_mtime
        
        import time
        time.sleep(0.1)
        
        library.build_cache(cache_dir, force=True)
        second_mtime = (cache_dir / "cache_meta.json").stat().st_mtime
        
        assert second_mtime > first_mtime


class TestPathABCSeparation:
    """Tests for Path A/B/C session separation."""
    
    def test_sample_profile_pathA_returns_matched_only(self, populated_library):
        """Path A sampling should only return sessions with time series."""
        samples = populated_library.sample_profile_pathA(n=10)
        
        for sample in samples:
            assert sample.source_path == SessionSource.PATH_A
            assert sample.has_timeseries
    
    def test_sample_profile_pathB_returns_synthetic(self, populated_library):
        """Path B sampling should return synthetic/approximated profiles."""
        samples = populated_library.sample_profile_pathB(n=5, strategy="constant_power")
        
        for sample in samples:
            assert sample.source_path == SessionSource.PATH_B
    
    def test_pathA_respects_quality_filter(self, populated_library):
        """Path A with quality_filter=True should skip suspicious sessions."""
        samples = populated_library.sample_profile_pathA(
            n=20,
            quality_filter=True,
        )
        
        for sample in samples:
            assert not sample.quality.is_suspicious
            assert not sample.quality.has_big_gaps
    
    def test_sample_includes_source_metadata(self, populated_library):
        """All samples should include source tracking metadata."""
        samples = populated_library.sample_profile_pathA(n=5)
        
        for sample in samples:
            assert sample.source_path is not None
            assert sample.site is not None
            assert sample.quality is not None
    
    def test_site_weights_respected(self, populated_library):
        """Sampling should respect site weight distribution."""
        site_weights = {"caltech": 0.8, "jpl": 0.2}
        samples = populated_library.sample_profile_pathA(
            n=100,
            site_weights=site_weights,
        )
        
        site_counts = {"caltech": 0, "jpl": 0}
        for s in samples:
            site_counts[s.site] += 1
        
        # Allow some variance, but caltech should dominate
        assert site_counts["caltech"] > site_counts["jpl"]


class TestOrphanTimeSeriesHandling:
    """Tests for orphan time series (Path C) handling."""
    
    def test_orphans_identified_correctly(self, mock_acn_data, tmp_path):
        """Orphan time series should be identified during cache build."""
        # Create extra time series files not in sessions JSON
        extra_ts = mock_acn_data["caltech"]["timeseries"] / "orphan-session-2023.csv.gz"
        pd.DataFrame({
            "timestamp": ["2023-01-01 10:00"],
            "Power (kW)": [5.0]
        }).to_csv(extra_ts, compression="gzip", index=False)
        
        site_configs = {
            "caltech": SiteConfig(
                sessions_json_path=mock_acn_data["caltech"]["sessions"],
                timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            ),
        }
        library = EVLibrary(site_configs=site_configs)
        cache_dir = tmp_path / "cache"
        library.build_cache(cache_dir)
        
        # Check orphan file exists
        orphan_file = cache_dir / "profiles_orphan.parquet"
        if orphan_file.exists():
            orphans = pd.read_parquet(orphan_file)
            assert len(orphans) >= 1


@pytest.fixture
def mock_acn_data(tmp_path):
    """Create mock ACN data structure for testing."""
    # Create directory structure
    caltech_dir = tmp_path / "caltech"
    caltech_dir.mkdir()
    jpl_dir = tmp_path / "jpl"
    jpl_dir.mkdir()
    
    caltech_ts = caltech_dir / "timeseries"
    caltech_ts.mkdir()
    jpl_ts = jpl_dir / "timeseries"
    jpl_ts.mkdir()
    
    # Create session JSON
    caltech_sessions = {
        "_meta": {"site": "caltech", "start": "2023-01-01", "end": "2023-12-31"},
        "_items": [
            {
                "_id": "abc123",
                "sessionID": "1-1-100-1-2023-01-01 10:00:00.000000",
                "stationID": "1-1-100-1",
                "connectionTime": "2023-01-01 10:00:00",
                "disconnectTime": "2023-01-01 12:00:00",
                "kWhDelivered": 14.4,
            }
        ]
    }
    
    caltech_json = caltech_dir / "sessions.json"
    with open(caltech_json, "w") as f:
        json.dump(caltech_sessions, f)
    
    jpl_sessions = {
        "_meta": {"site": "jpl", "start": "2023-01-01", "end": "2023-12-31"},
        "_items": []
    }
    jpl_json = jpl_dir / "sessions.json"
    with open(jpl_json, "w") as f:
        json.dump(jpl_sessions, f)
    
    # Create matching time series file
    ts_filename = "1-1-100-1-2023-01-01T10-00-00-000000.csv.gz"
    ts_df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01 10:00", periods=120, freq="1min"),
        "Power (kW)": np.ones(120) * 7.2
    })
    ts_df.to_csv(caltech_ts / ts_filename, compression="gzip", index=False)
    
    return {
        "caltech": {
            "sessions": caltech_json,
            "timeseries": caltech_ts,
        },
        "jpl": {
            "sessions": jpl_json,
            "timeseries": jpl_ts,
        },
    }


@pytest.fixture
def populated_library(mock_acn_data):
    """Create a populated EVLibrary for testing."""
    site_configs = {
        "caltech": SiteConfig(
            sessions_json_path=mock_acn_data["caltech"]["sessions"],
            timeseries_dir=mock_acn_data["caltech"]["timeseries"],
            timezone="America/Los_Angeles",
        ),
        "jpl": SiteConfig(
            sessions_json_path=mock_acn_data["jpl"]["sessions"],
            timeseries_dir=mock_acn_data["jpl"]["timeseries"],
            timezone="America/Los_Angeles",
        ),
    }
    return EVLibrary(site_configs=site_configs)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
