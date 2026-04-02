"""
ACN Session Loader - Loads and parses EV charging session data from ACN JSON format.

Provides:
- Session dataclass for structured session representation
- JSON loading with proper timestamp parsing
- Timezone handling (all times normalized to UTC)
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import json
import pandas as pd
from pathlib import Path


@dataclass
class Session:
    """Represents a single EV charging session with normalized timestamps."""
    session_id: str
    station_id: str
    connection_time: pd.Timestamp
    disconnect_time: pd.Timestamp
    done_charging_time: Optional[pd.Timestamp]
    kwh_delivered: float
    
    # Optional metadata
    space_id: Optional[str] = None
    site_id: Optional[str] = None
    cluster_id: Optional[str] = None
    user_id: Optional[str] = None
    timezone: str = "UTC"
    
    @property
    def duration_hours(self) -> float:
        """Total connection duration in hours."""
        return (self.disconnect_time - self.connection_time).total_seconds() / 3600
    
    @property
    def charging_duration_hours(self) -> float:
        """Active charging duration in hours (uses doneChargingTime if available)."""
        end_time = self.done_charging_time if self.done_charging_time else self.disconnect_time
        return (end_time - self.connection_time).total_seconds() / 3600
    
    @property
    def avg_power_kw(self) -> float:
        """Average charging power in kW based on energy delivered and charging duration."""
        duration = self.charging_duration_hours
        if duration <= 0:
            return 0.0
        return self.kwh_delivered / duration
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "session_id": self.session_id,
            "station_id": self.station_id,
            "connection_time": self.connection_time.isoformat(),
            "disconnect_time": self.disconnect_time.isoformat(),
            "done_charging_time": self.done_charging_time.isoformat() if self.done_charging_time else None,
            "kwh_delivered": self.kwh_delivered,
            "space_id": self.space_id,
            "site_id": self.site_id,
            "cluster_id": self.cluster_id,
            "user_id": self.user_id,
            "timezone": self.timezone,
            "duration_hours": self.duration_hours,
            "charging_duration_hours": self.charging_duration_hours,
            "avg_power_kw": self.avg_power_kw,
        }


def _parse_timestamp(ts_str: Optional[str]) -> Optional[pd.Timestamp]:
    """
    Parse ACN timestamp string to pd.Timestamp in UTC.
    
    ACN format example: "Wed, 05 Sep 2018 11:04:13 GMT"
    """
    if ts_str is None or ts_str == "" or pd.isna(ts_str):
        return None
    
    try:
        # Parse with pandas - handles many formats including GMT suffix
        ts = pd.to_datetime(ts_str, utc=True)
        return ts
    except Exception as e:
        print(f"Warning: Could not parse timestamp '{ts_str}': {e}")
        return None


def load_sessions_from_json(json_path: str | Path) -> List[Session]:
    """
    Load ACN session data from JSON file.
    
    Handles the ACN format with "_items" key containing list of sessions.
    All timestamps are normalized to UTC.
    
    Args:
        json_path: Path to the ACN sessions JSON file
        
    Returns:
        List of Session objects
    """
    json_path = Path(json_path)
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle ACN format with _items key
    if isinstance(data, dict) and "_items" in data:
        items = data["_items"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Unexpected JSON format in {json_path}. Expected dict with '_items' or list.")
    
    sessions = []
    parse_errors = 0
    
    for item in items:
        try:
            # Parse timestamps
            conn_time = _parse_timestamp(item.get("connectionTime"))
            disc_time = _parse_timestamp(item.get("disconnectTime"))
            done_time = _parse_timestamp(item.get("doneChargingTime"))
            
            # Skip invalid sessions
            if conn_time is None or disc_time is None:
                parse_errors += 1
                continue
            
            # Get energy delivered
            kwh = item.get("kWhDelivered", 0.0)
            if kwh is None or pd.isna(kwh):
                kwh = 0.0
            
            session = Session(
                session_id=str(item.get("sessionID", item.get("_id", ""))),
                station_id=str(item.get("stationID", "")),
                connection_time=conn_time,
                disconnect_time=disc_time,
                done_charging_time=done_time,
                kwh_delivered=float(kwh),
                space_id=item.get("spaceID"),
                site_id=item.get("siteID"),
                cluster_id=item.get("clusterID"),
                user_id=item.get("userID"),
                timezone=item.get("timezone", "UTC"),
            )
            sessions.append(session)
            
        except Exception as e:
            parse_errors += 1
            continue
    
    if parse_errors > 0:
        print(f"Warning: {parse_errors} sessions could not be parsed.")
    
    print(f"Loaded {len(sessions)} sessions from {json_path.name}")
    return sessions


def sessions_to_dataframe(sessions: List[Session]) -> pd.DataFrame:
    """
    Convert list of Session objects to a pandas DataFrame.
    
    Useful for analysis and filtering.
    """
    if not sessions:
        return pd.DataFrame()
    
    records = [s.to_dict() for s in sessions]
    df = pd.DataFrame(records)
    
    # Convert ISO strings back to timestamps
    for col in ["connection_time", "disconnect_time", "done_charging_time"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    
    return df


def filter_sessions_by_date(
    sessions: List[Session],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp
) -> List[Session]:
    """
    Filter sessions to those that overlap with the given date range.
    
    A session overlaps if its connection_time < end_date AND disconnect_time > start_date.
    """
    filtered = []
    for s in sessions:
        if s.connection_time < end_date and s.disconnect_time > start_date:
            filtered.append(s)
    return filtered


def get_sessions_metadata(sessions: List[Session]) -> Dict[str, Any]:
    """
    Get summary metadata about a collection of sessions.
    """
    if not sessions:
        return {"count": 0}
    
    conn_times = [s.connection_time for s in sessions]
    disc_times = [s.disconnect_time for s in sessions]
    kwh_values = [s.kwh_delivered for s in sessions]
    durations = [s.duration_hours for s in sessions]
    powers = [s.avg_power_kw for s in sessions if s.avg_power_kw > 0]
    
    return {
        "count": len(sessions),
        "date_range_start": min(conn_times).isoformat(),
        "date_range_end": max(disc_times).isoformat(),
        "total_kwh": sum(kwh_values),
        "avg_kwh_per_session": sum(kwh_values) / len(sessions),
        "avg_duration_hours": sum(durations) / len(sessions),
        "avg_power_kw": sum(powers) / len(powers) if powers else 0.0,
        "unique_stations": len(set(s.station_id for s in sessions)),
        "unique_sites": len(set(s.site_id for s in sessions if s.site_id)),
    }
