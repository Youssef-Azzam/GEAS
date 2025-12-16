"""
Phase 1 Output Sample Generator
================================
Creates presentation-ready tables from actual Phase 1 output data.

Run this in the Phase1_Factory.ipynb notebook after generating results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import json

# ============================================================================
# STYLED TABLE GENERATORS
# ============================================================================

def style_tier(tier: str) -> str:
    """Add emoji to tier label."""
    tier_lower = tier.lower() if isinstance(tier, str) else str(tier)
    if 'infeasible' in tier_lower:
        return '⛔ INFEASIBLE'
    elif 'violation' in tier_lower:
        return '🔴 VIOLATION'
    elif 'near' in tier_lower:
        return '⚠️ NEAR'
    elif 'safe' in tier_lower:
        return '✅ SAFE'
    return tier

def style_pct(value: float, thresholds=(90, 95)) -> str:
    """Format percentage with color indicator."""
    if value >= thresholds[1]:
        return f'🔴 {value:.1f}%'
    elif value >= thresholds[0]:
        return f'⚠️ {value:.1f}%'
    else:
        return f'✅ {value:.1f}%'

def style_voltage(v: float) -> str:
    """Format voltage with status indicator."""
    if v < 0.95:
        return f'🔴 {v:.4f}'
    elif v < 0.97:
        return f'⚠️ {v:.4f}'
    else:
        return f'✅ {v:.4f}'


# ============================================================================
# TABLE 1: SCENARIO SUMMARY
# ============================================================================

def generate_scenario_summary(results: List[Any]) -> pd.DataFrame:
    """
    Generate scenario summary table from ScenarioStressResult objects.
    
    Args:
        results: List of ScenarioStressResult objects
        
    Returns:
        Styled DataFrame ready for presentation
    """
    data = []
    for i, r in enumerate(results):
        data.append({
            'Scenario': r.scenario_id[:12] + '...',
            'V_min (p.u.)': f'{r.v_min_overall:.3f}',
            'Max Loading': f'{max(r.max_line_loading, r.max_trafo_loading):.1f}%',
            'Stress Max': f'{r.stress_max:.2f}',
            'Tier': style_tier(r.overall_tier),
            'Grid Health': f'{getattr(r, "buses_safe_pct", 100):.1f}%',
        })
    
    df = pd.DataFrame(data)
    return df


# ============================================================================
# TABLE 2: PER-TIMESTEP METRICS
# ============================================================================

def generate_timestep_table(result: Any, interval: int = 4) -> pd.DataFrame:
    """
    Generate per-timestep metrics table for a single scenario.
    
    Args:
        result: ScenarioStressResult object
        interval: Show every Nth timestep
        
    Returns:
        DataFrame with timestep progression
    """
    data = []
    for t in range(0, len(result.v_min_trace), interval):
        time_str = f'{(t * 15) // 60:02d}:{(t * 15) % 60:02d}'
        
        v_min = result.v_min_trace[t]
        line_load = result.line_loading_trace[t]
        trafo_load = result.trafo_loading_trace[t]
        stress = result.stress_trace[t]
        
        # Determine tier from voltage
        if v_min < 0.95:
            tier = '🔴 violation'
        elif v_min < 0.97:
            tier = '⚠️ near'
        else:
            tier = '✅ safe'
        
        data.append({
            'Step': t,
            'Time': time_str,
            'V_min': f'{v_min:.3f}',
            'Line Load': f'{line_load:.1f}%',
            'Trafo Load': f'{trafo_load:.1f}%',
            'Stress': f'{stress:.2f}',
            'Tier': tier,
        })
    
    return pd.DataFrame(data)


# ============================================================================
# TABLE 3: PER-BUS VOLTAGE DISTRIBUTION
# ============================================================================

def generate_bus_voltage_table(result: Any, net, top_n: int = 10) -> pd.DataFrame:
    """
    Generate per-bus voltage table showing most stressed buses.
    
    Args:
        result: ScenarioStressResult object
        net: Pandapower network
        top_n: Number of worst buses to show
        
    Returns:
        DataFrame with bus voltage distribution
    """
    bus_voltages = np.array(result.bus_vmin_over_horizon)
    bus_order = result.bus_order
    
    # Sort by voltage (ascending = worst first)
    sorted_indices = np.argsort(bus_voltages)
    
    data = []
    for idx in sorted_indices[:top_n]:
        bus_id = bus_order[idx]
        v_min = bus_voltages[idx]
        
        # Get bus info from network
        bus_name = net.bus.at[bus_id, 'name'] if bus_id in net.bus.index else f'bus_{bus_id}'
        vn_kv = net.bus.at[bus_id, 'vn_kv'] if bus_id in net.bus.index else '?'
        
        # Compute stress score
        if v_min < 0.95:
            stress_pct = 50 + ((0.95 - v_min) / 0.05) * 50
            status = '🔴 Violation'
        elif v_min < 0.97:
            stress_pct = ((0.97 - v_min) / 0.02) * 50
            status = '⚠️ Near'
        else:
            stress_pct = 0
            status = '✅ Safe'
        
        data.append({
            'Bus ID': bus_id,
            'Bus Name': bus_name[:20],
            'V_level (kV)': f'{vn_kv}',
            'Min Voltage': f'{v_min:.4f}',
            'Status': status,
            'Stress %': f'{min(stress_pct, 100):.1f}%',
        })
    
    return pd.DataFrame(data)


# ============================================================================
# TABLE 4: THERMAL LOADING
# ============================================================================

def generate_loading_table(result: Any, net) -> pd.DataFrame:
    """
    Generate thermal loading table for lines and transformers.
    
    Args:
        result: ScenarioStressResult object
        net: Pandapower network
        
    Returns:
        DataFrame with element loading
    """
    data = []
    
    # Lines
    line_loading = np.array(result.line_loading_max_over_horizon)
    sorted_lines = np.argsort(line_loading)[::-1]  # Descending
    
    for i, line_idx in enumerate(sorted_lines[:5]):
        loading = line_loading[line_idx]
        if loading >= 100:
            status = '🔴 Overloaded'
        elif loading >= 90:
            status = '⚠️ Near limit'
        else:
            status = '✅ Safe'
        
        from_bus = net.line.at[line_idx, 'from_bus'] if line_idx in net.line.index else '?'
        to_bus = net.line.at[line_idx, 'to_bus'] if line_idx in net.line.index else '?'
        
        data.append({
            'Element': f'line_{line_idx}',
            'Type': 'Line',
            'From': from_bus,
            'To': to_bus,
            'Max Loading': f'{loading:.1f}%',
            'Status': status,
        })
    
    # Transformers
    trafo_loading = np.array(result.trafo_loading_max_over_horizon)
    sorted_trafos = np.argsort(trafo_loading)[::-1]
    
    for i, trafo_idx in enumerate(sorted_trafos[:3]):
        if trafo_idx >= len(trafo_loading):
            continue
        loading = trafo_loading[trafo_idx]
        if loading >= 100:
            status = '🔴 Overloaded'
        elif loading >= 90:
            status = '⚠️ Near limit'
        else:
            status = '✅ Safe'
        
        hv_bus = net.trafo.at[trafo_idx, 'hv_bus'] if trafo_idx in net.trafo.index else '?'
        lv_bus = net.trafo.at[trafo_idx, 'lv_bus'] if trafo_idx in net.trafo.index else '?'
        
        data.append({
            'Element': f'trafo_{trafo_idx}',
            'Type': 'Trafo',
            'From': hv_bus,
            'To': lv_bus,
            'Max Loading': f'{loading:.1f}%',
            'Status': status,
        })
    
    return pd.DataFrame(data)


# ============================================================================
# TABLE 5: TIER DISTRIBUTION
# ============================================================================

def generate_tier_distribution(results: List[Any]) -> pd.DataFrame:
    """
    Generate tier distribution summary.
    
    Args:
        results: List of ScenarioStressResult objects
        
    Returns:
        DataFrame with tier counts and percentages
    """
    tier_counts = {'safe': 0, 'near': 0, 'violation': 0, 'infeasible': 0}
    
    for r in results:
        tier = r.overall_tier.lower() if isinstance(r.overall_tier, str) else 'safe'
        if 'infeasible' in tier:
            tier_counts['infeasible'] += 1
        elif 'violation' in tier:
            tier_counts['violation'] += 1
        elif 'near' in tier:
            tier_counts['near'] += 1
        else:
            tier_counts['safe'] += 1
    
    total = len(results)
    data = [
        {'Tier': '✅ SAFE', 'Count': tier_counts['safe'], 
         'Percentage': f"{tier_counts['safe']/total*100:.1f}%"},
        {'Tier': '⚠️ NEAR', 'Count': tier_counts['near'],
         'Percentage': f"{tier_counts['near']/total*100:.1f}%"},
        {'Tier': '🔴 VIOLATION', 'Count': tier_counts['violation'],
         'Percentage': f"{tier_counts['violation']/total*100:.1f}%"},
        {'Tier': '⛔ INFEASIBLE', 'Count': tier_counts['infeasible'],
         'Percentage': f"{tier_counts['infeasible']/total*100:.1f}%"},
    ]
    
    return pd.DataFrame(data)


# ============================================================================
# TABLE 6: AGGREGATE STATISTICS
# ============================================================================

def generate_statistics_table(results: List[Any], net) -> pd.DataFrame:
    """
    Generate aggregate statistics table.
    
    Args:
        results: List of ScenarioStressResult objects
        net: Pandapower network
        
    Returns:
        DataFrame with key statistics
    """
    n_scenarios = len(results)
    n_timesteps = results[0].total_steps if results else 96
    
    stress_values = [r.stress_max for r in results]
    v_min_values = [r.v_min_overall for r in results]
    
    data = [
        {'Metric': 'Total Scenarios', 'Value': n_scenarios},
        {'Metric': 'Timesteps per Scenario', 'Value': n_timesteps},
        {'Metric': 'Total Simulations', 'Value': n_scenarios * n_timesteps},
        {'Metric': 'Network Buses', 'Value': len(net.bus)},
        {'Metric': 'Network Lines', 'Value': len(net.line)},
        {'Metric': 'Network Transformers', 'Value': len(net.trafo)},
        {'Metric': 'Avg Stress Max', 'Value': f'{np.mean(stress_values):.2f}'},
        {'Metric': 'Max Stress Max', 'Value': f'{np.max(stress_values):.2f}'},
        {'Metric': 'Min V_min', 'Value': f'{np.min(v_min_values):.4f}'},
    ]
    
    return pd.DataFrame(data)


# ============================================================================
# MAIN: GENERATE ALL TABLES
# ============================================================================

def generate_all_presentation_tables(results: List[Any], net) -> Dict[str, pd.DataFrame]:
    """
    Generate all presentation tables from Phase 1 output.
    
    Usage:
        tables = generate_all_presentation_tables(results_v2, net)
        
        # Display in notebook
        for name, df in tables.items():
            print(f"\n### {name}")
            display(df)
    
    Args:
        results: List of ScenarioStressResult objects from PhysicsRunnerV2
        net: Pandapower network
        
    Returns:
        Dictionary of DataFrames keyed by table name
    """
    tables = {}
    
    # 1. Scenario Summary
    tables['Scenario Summary'] = generate_scenario_summary(results)
    
    # 2. Per-Timestep Metrics (first near/violation scenario)
    for r in results:
        if 'near' in r.overall_tier.lower() or 'violation' in r.overall_tier.lower():
            tables['Per-Timestep Metrics'] = generate_timestep_table(r)
            break
    else:
        if results:
            tables['Per-Timestep Metrics'] = generate_timestep_table(results[0])
    
    # 3. Per-Bus Voltage (worst scenario)
    worst_result = max(results, key=lambda r: r.stress_max)
    tables['Per-Bus Voltage (Worst Scenario)'] = generate_bus_voltage_table(worst_result, net)
    
    # 4. Thermal Loading (worst scenario)
    tables['Thermal Loading'] = generate_loading_table(worst_result, net)
    
    # 5. Tier Distribution
    tables['Tier Distribution'] = generate_tier_distribution(results)
    
    # 6. Statistics
    tables['Summary Statistics'] = generate_statistics_table(results, net)
    
    return tables


# ============================================================================
# DISPLAY HELPER
# ============================================================================

def display_tables_for_presentation(tables: Dict[str, pd.DataFrame]):
    """
    Display all tables formatted for presentation.
    
    Usage in notebook:
        tables = generate_all_presentation_tables(results_v2, net)
        display_tables_for_presentation(tables)
    """
    from IPython.display import display, HTML, Markdown
    
    for name, df in tables.items():
        display(Markdown(f"## {name}"))
        display(df.style.set_properties(**{
            'text-align': 'left',
            'font-size': '12px',
        }).set_table_styles([
            {'selector': 'th', 'props': [
                ('background-color', '#1e293b'),
                ('color', 'white'),
                ('font-weight', 'bold'),
                ('text-align', 'left'),
                ('padding', '8px'),
            ]},
            {'selector': 'td', 'props': [
                ('padding', '6px'),
                ('border-bottom', '1px solid #e2e8f0'),
            ]},
        ]))
        print()


# ============================================================================
# EXPORT TO MARKDOWN
# ============================================================================

def export_tables_to_markdown(tables: Dict[str, pd.DataFrame], output_path: str):
    """
    Export all tables to a markdown file.
    
    Args:
        tables: Dictionary of DataFrames
        output_path: Path to output markdown file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# Phase 1 Output Tables\n")
        f.write(f"*Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}*\n\n")
        f.write("---\n\n")
        
        for name, df in tables.items():
            f.write(f"## {name}\n\n")
            f.write(df.to_markdown(index=False))
            f.write("\n\n---\n\n")
    
    print(f"✅ Tables exported to: {output_path}")


# ============================================================================
# QUICK USAGE (copy to notebook)
# ============================================================================

# In Phase1_Factory.ipynb, after running simulations:

from offline.presentation_tables import generate_all_presentation_tables, display_tables_for_presentation

# Generate all tables
tables = generate_all_presentation_tables(results_v2, net)

# Display in notebook
display_tables_for_presentation(tables)

# Or export to markdown
from offline.presentation_tables import export_tables_to_markdown
export_tables_to_markdown(tables, "output/presentation_tables.md")

