
import os
import json
import pandas as pd
from typing import Dict

def LoadSessions(json_path: str) -> pd.DataFrame:
    """
    Loads session metadata from JSON (ACN format) into DataFrame.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    if '_items' in data:
        df = pd.DataFrame(data['_items'])
    else:
        # Maybe it's a list
        df = pd.DataFrame(data)
    return df

def BuildTimeSeriesIndex(root_dir: str) -> Dict[str, str]:
    """
    Scans the directory recursively and builds a map: session_id -> absolute file path.
    Assumes filenames start with session_id.
    """
    index = {}
    print(f"Scanning {root_dir}...")
    count = 0
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            # Filename: session_id.csv.gz roughly
            # logic: session_id usually matches the filename without extension (or with complex extension)
            # ACN SessionID example: 2-39-123-23-2018-05-02T13-25-55-840259
            # Filename: 2-39-123-23-2018-05-02T13-25-55-840259.csv.gz
            # So strip .csv.gz
            if f.endswith('.csv.gz'):
                sid = f.replace('.csv.gz', '')
                index[sid] = os.path.join(root, f)
                count += 1
            elif f.endswith('.json'):
                # Ignore metadata jsons if they exist
                pass
                
    print(f"Indexed {count} time series files.")
    return index
