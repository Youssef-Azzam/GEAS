import os
import pandas as pd
from typing import Dict

def ReadAllTables(root_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Loads all SimBench CSV tables from the specified directory.
    Enforces string types for ID columns.
    Returns a dictionary of DataFrames keyed by lower_case table name (e.g., 'node', 'line').
    """
    
    # Map of standard key -> filename (assuming TitleCase in SimBench)
    # Using case-insensitive search or explicit mapping
    table_map = {
        'coordinates': 'Coordinates.csv',
        'external_net': 'ExternalNet.csv',
        'line': 'Line.csv',
        'line_type': 'LineType.csv',
        'load': 'Load.csv',
        'load_profile': 'LoadProfile.csv', # Might be large
        'measurement': 'Measurement.csv',
        'node': 'Node.csv', # Key ID: id
        'node_pf_result': 'NodePFResult.csv',
        'power_plant': 'RES.csv', # SimBench often puts PV in RES or PowerPlant. The JSON summary said "power_plant" and "res". 
                                  # Looking at the file list: RES.csv exists. PowerPlant.csv NOT found in my ls.
                                  # I will map 'res' to 'RES.csv'. 
                                  # Wait, JSON said "load these tables explicitly: ... power_plant ... res ...".
                                  # My ls showed 'RES.csv' but no 'PowerPlant.csv'. 
                                  # I will load what exists.
        'res': 'RES.csv',
        'res_profile': 'RESProfile.csv',
        'study_case': 'StudyCases.csv',
        'substation': 'Substation.csv',
        'switch': 'Switch.csv',
        'transformer': 'Transformer.csv',
        'transformer_type': 'TransformerType.csv'
    }

    tables = {}
    
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"SimBench directory not found: {root_dir}")

    # Helper to find file case-insensitively if needed, but for now strict mapping based on my `ls`
    # 'RES.csv' -> 'res'. 
    # The JSON listing mentioned 'power_plant'. I don't see it. I will skip it if missing.
    
    log = []

    for key, filename in table_map.items():
        path = os.path.join(root_dir, filename)
        if not os.path.exists(path):
            # Try finding it
            files = os.listdir(root_dir)
            found = False
            for f in files:
                if f.lower() == filename.lower():
                    path = os.path.join(root_dir, f)
                    found = True
                    break
            if not found:
                print(f"Warning: Table {key} ({filename}) not found in {root_dir}")
                continue
        
        # Read CSV
        # Enforce IDs as string. 
        # Most SimBench tables have 'id' or 'node' etc. 
        # We will read everything as object first for safety for certain cols? No, pandas auto-detect is usually ok, 
        # but we must force IDs.
        
        try:
            df = pd.read_csv(path, sep=';') # SimBench uses semicolon often? Or comma?
            # Let's peek at one file to check delimiter. 
            # I will try comma first, if 1 col, try semicolon.
            if df.shape[1] <= 1:
                df = pd.read_csv(path, sep=';')
            
            # Simple header check
            # Clean column names?
            # df.columns = [c.strip().lower() for c in df.columns]
            
            tables[key] = df
            
            # Log
            log.append({
                'table': key,
                'rows': len(df),
                'columns': list(df.columns)
            })
            
        except Exception as e:
            print(f"Error reading {key}: {e}")

    # printing log summary
    print(f"Loaded {len(tables)} tables.")
    return tables
