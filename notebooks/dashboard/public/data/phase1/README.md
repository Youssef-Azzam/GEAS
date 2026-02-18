# EV Grid Advisory Dashboard Bundle

> Pre-computed simulation scenarios and ML dataset for electric vehicle integration into distribution grids

## 📊 What's Inside

This Hugging Face dataset contains the complete **dashboard bundle** for the [EV Grid Advisory](https://github.com/Youssef-Azzam/Grid-EV-advisory) project:

- **`scenario_payloads/`** – 1,008 pre-computed simulation scenarios (JSON format)
- **`labels.parquet`** – Complete ML dataset with system health metrics and stress scores  
- **Dashboard files** – Pre-built interactive visualization interface

## 🎯 Quick Start

### Option 1: Use with Full Project (Recommended)

```bash
# Clone the main Git repository for full project
git clone https://github.com/Youssef-Azzam/Grid-EV-advisory
cd grid-ev-advisory

# Navigate to dashboard
cd dashboard

# Install dependencies
npm install

# Run the dashboard
npm run dev
# Visit http://localhost:5173/

# OR build and serve
npm run build
http-server dist/
# Visit http://127.0.0.1:8080
```

### Option 2: Load Data Directly in Python

```python
import pandas as pd
import json
from pathlib import Path

# Load pre-computed labels dataset
df = pd.read_parquet('labels.parquet')

# Quick statistics
print(f"Total scenarios: {len(df)}")
print(f"Health distribution:\n{df['health_pct'].describe()}")

# Load a specific scenario
with open('scenario_payloads/scenario_0.json') as f:
    scenario = json.load(f)
    
print(f"Scenario ID: {scenario['scenario_id']}")
print(f"EV Count: {scenario['n_sessions']}")
print(f"Health Score: {scenario['health_pct']}%")
```

### Option 3: Download Bundle

```bash
# Clone just this dataset
git clone https://huggingface.co/datasets/Youssef-Azzam/GEAS_dashboard
cd GEAS_dashboard
```

## 📈 Dataset Overview

| Field | Type | Description |
|-------|------|-------------|
| `scenario_id` | int | Unique scenario identifier (0-1007) |
| `n_sessions` | int | Number of EV charging sessions (50-5000) |
| `health_pct` | float | Grid health percentage (0-100) |
| `stress_tier` | str | Severity classification: SAFE / NEAR / VIOLATION |
| `max_voltage_pu` | float | Peak voltage per unit (p.u.) |
| `max_current_pct` | float | Peak line current percentage (%) |
| `zone_violations` | int | Count of overloaded zones |
| `uncertainty_level` | str | Data uncertainty: deterministic, +/-10%, +/-20%, +/-30%, envelope |

## Links

- **Main Project:** [ev-grid-advisory on GitHub](https://github.com/Youssef-Azzam/Grid-EV-advisory)
- **Live Dashboard:** [Interactive Visualization](https://Youssef-Azzam.github.io/Grid-EV-advisory/)
- **Research & Details:** See GitHub repository README for technical documentation

## Scenario Coverage

### Scale
- **1,008 total scenarios** covering:
  - **EV Counts:** 50, 100, 200, 500, 1K, 2K, 3K, 4K, 5K, 7.5K, 10K, 15K
  - **Uncertainty Levels:** Deterministic, +/-10%, +/-20%, +/-30%, Envelope
  - **Start Times:** ~14 different charging schedules per combination

### Physical Setup
- **Grid:** German distribution feeder (503 buses, 25 transformers)
- **Resolution:** 96 timesteps per scenario (15-minute intervals, 24 hours)
- **Physics:** AC power flow with Newton-Raphson solver (Pandapower)
- **Data Source:** Real EV charging patterns from Caltech/JPL ACN dataset

## Use Cases

1. **Visualization** – Interactive exploration of grid stress patterns across scenarios
2. **ML Training** – Train prediction models using `labels.parquet` 
3. **Research** – Analyze EV integration impact and grid resilience
4. **Planning** – Identify critical thresholds and infrastructure upgrade needs
5. **Benchmarking** – Test algorithms against diverse grid conditions

## Data Structure

```
GEAS_dashboard/
|-- scenario_payloads/
|   |-- scenario_0.json
|   |-- scenario_1.json
|   `-- ... (1,008 total)
|-- labels.parquet          # ML dataset with all metrics
|-- README.md               # This file
`-- [dashboard files]       # Pre-built visualization
```

## Key Statistics

- **System Health (Grid Safety):**
  - SAFE (>90%): 708 scenarios (70.2%)
  - NEAR (60-90%): 214 scenarios (21.2%)
  - VIOLATION (<60%): 86 scenarios (8.5%)

- **Health by EV Count:**
  - 50 EVs: ~95% average health
  - 500 EVs: ~75% average health
  - 5,000 EVs: ~40% average health
  - 15,000 EVs: <20% average health (major upgrade needed)

## License

- **Code & Analysis:** MIT License
- **Data:** CC-BY-4.0 (Creative Commons Attribution)
  - SimBench: CC-BY-4.0
  - ACN/Caltech JPL: CC-BY-4.0
  - Attribution: Fraunhofer IWES, Caltech/JPL, Pandapower team

## Questions & Support

- **Issues/Bugs:** [GitHub Issues](https://github.com/Youssef-Azzam/Grid-EV-advisory/issues)
- **Discussions:** [GitHub Discussions](https://github.com/Youssef-Azzam/Grid-EV-advisory/discussions)
- **Authors:** Raya Fouad Mohamed ElSaid, Youssef Abdelfatah Abdelazeem Azzam

## Citation

```bibtex
@dataset{ev_grid_advisory_2026,
  title={EV Grid Advisory Dashboard Bundle},
  author={Raya Fouad Mohamed ElSaid and Youssef Abdelfatah Abdelazeem Azzam},
  year={2026},
  url={https://huggingface.co/datasets/Youssef-Azzam/GEAS_dashboard},
  publisher={Hugging Face}
}
```

---

Made for the energy transition.

For the full simulation framework and research paper, visit the [main GitHub repository](https://github.com/Youssef-Azzam/Grid-EV-advisory).
