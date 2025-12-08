import pandas as pd
from typing import Dict, List

def ValidateSchema(tables: Dict[str, pd.DataFrame]) -> bool:
    """
    Validates SimBench tables for required columns and foreign key integrity.
    Returns True if valid, raises ValueError or prints errors if invalid.
    """
    errors = []

    # Helper to check columns
    def check_cols(table_name, required):
        if table_name not in tables:
            print(f"Skipping {table_name}: not loaded.")
            return
        df = tables[table_name]
        missing = [c for c in required if c not in df.columns]
        if missing:
            errors.append(f"Table '{table_name}' missing columns: {missing}")

    # Helper to check FK
    def check_fk(source_table, source_col, target_table, target_col):
        if source_table not in tables or target_table not in tables:
            return
        
        src_vals = tables[source_table][source_col].unique()
        tgt_vals = set(tables[target_table][target_col].unique())
        
        # SimBench IDs are strings (enforced in read_tables).
        # Check intersection
        invalid = [v for v in src_vals if v not in tgt_vals]
        if invalid:
            errors.append(f"FK Breakdown: {source_table}.{source_col} has {len(invalid)} values not in {target_table}.{target_col}. Examples: {invalid[:5]}")

    # 1. Column Checks
    check_cols('node', ['id'])
    check_cols('line', ['id', 'nodeA', 'nodeB', 'type'])
    check_cols('line_type', ['id', 'r', 'x', 'b', 'iMax']) # SimBench might differ on 'b' vs 'c' or units, assuming standard here based on log
    check_cols('transformer', ['id', 'nodeHV', 'nodeLV', 'type'])
    check_cols('transformer_type', ['id', 'sR', 'vmHV', 'vmLV'])
    check_cols('load', ['id', 'node', 'profile'])
    check_cols('res', ['id', 'node', 'profile'])
    
    # 2. FK Checks
    # Node existence
    check_fk('line', 'nodeA', 'node', 'id')
    check_fk('line', 'nodeB', 'node', 'id')
    check_fk('transformer', 'nodeHV', 'node', 'id')
    check_fk('transformer', 'nodeLV', 'node', 'id')
    check_fk('switch', 'nodeA', 'node', 'id')
    check_fk('switch', 'nodeB', 'node', 'id')
    check_fk('load', 'node', 'node', 'id')
    check_fk('res', 'node', 'node', 'id')
    check_fk('power_plant', 'node', 'node', 'id')
    check_fk('external_net', 'node', 'node', 'id')

    # Type existence
    check_fk('line', 'type', 'line_type', 'id')
    check_fk('transformer', 'type', 'transformer_type', 'id')

    if errors:
        print("Schema Validation Errors:")
        for e in errors:
            print(f" - {e}")
        # Optionally raise, but for now just return False
        return False
    
    print("Schema Validation Passed.")
    return True
