<div align="center">

# ⚡ EV Grid Advisory

**Comprehensive AC Power Flow Simulation & Analysis of Electric Vehicle Integration into Distribution Grids**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-4B8BBE.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Pandapower](https://img.shields.io/badge/Pandapower-2.11%2B-FF6B6B.svg?style=flat)](https://pandapower.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen.svg?style=flat)](#testing)
[![Code Coverage](https://img.shields.io/badge/Coverage-%3E80%25-brightgreen.svg?style=flat)](#testing)

[🚀 Quick Start](#-quick-start) • [📖 Documentation](#-documentation) • [🏗️ Architecture](#-architecture) • [🤝 Contributing](#-contributing) • [📜 Citation](#-citation)

</div>

---

## 📋 Overview

EV Grid Advisory is a **production-ready simulation framework** for analyzing how electric vehicle integration impacts distribution grid stability. It combines:

- **Real Grid Data:** German distribution feeder (503 buses, 25 transformers)
- **Real Charging Patterns:** 53,000+ EV sessions from Caltech/JPL
- **Physics Accuracy:** AC power flow with Newton-Raphson solver
- **Scalability:** 1,008 deterministic scenarios in ~60 seconds
- **Interactive Dashboard:** Real-time stress visualization

### 🎯 Key Use Cases

| Use Case | Timeline | Output |
|----------|----------|--------|
| **Grid Capacity Planning** | 1-2 years | Violation forecasts, upgrade recommendations |
| **EV Charging Infrastructure Design** | 3-6 months | Feasible charging capacity maps |
| **Real-Time Monitoring** | Live | Stress score dashboard, congestion alerts |
| **ML Training** | Ongoing | 1,008 labeled scenarios for prediction models |

---

## ✨ Features

### Simulation Engine
- ✅ **AC Power Flow Physics** – Nonlinear Newton-Raphson solver via Pandapower
- ✅ **Real EV Data** – 53,000+ Caltech/JPL charging sessions integrated
- ✅ **Fallback Strategies** – Path A (real) → B (synthetic) → C (envelope)
- ✅ **Deterministic Results** – Same seed = identical scenario (reproducible research)
- ✅ **Fast Execution** – 18-20 scenarios/second on commodity hardware

### Analysis & Output
- 📊 **1,008 Scenarios** – 12 EV counts × 5 uncertainty levels × ~14 start times
- 🎨 **Stress Scoring** – 9-tier severity classification (SAFE/NEAR/VIOLATION)
- 🗺️ **Spatial Aggregation** – Zone-based analysis with K-Means clustering
- 📈 **ML-Ready Dataset** – Parquet labels + timeseries for training models
- 🌐 **Interactive Dashboard** – Real-time scenario browsing with Leaflet maps

### Developer Experience
- 🧪 **Comprehensive Tests** – 80%+ code coverage
- 📚 **Type Hints** – Full static type checking support
- 🔧 **Modular Architecture** – Five independent layers, easily extensible
- 🚀 **CI/CD Automation** – GitHub Actions for testing & deployment
- 📦 **Clean Dependencies** – Minimal external libraries

---

## 🚀 Quick Start

### Installation (2 minutes)

```bash
# Clone repository
git clone https://github.com/AnsR10S/ev-grid-advisory.git
cd ev-grid-advisory

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\Activate.ps1  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Full Pipeline (10 minutes)

```bash
# Open Jupyter notebook
jupyter notebook notebooks/phase1.ipynb

# Execute all cells → generates:
# ✓ 1,008 simulated scenarios
# ✓ data/outputs/labels.parquet (ML dataset)
# ✓ data/outputs/dashboard_bundle/ (visualization)
```

### Launch Dashboard

#### Development Mode (with hot reload)
```bash
cd dashboard
npm install
npm run dev
# Visit http://localhost:5173/
```

#### Production Build & Serve
```bash
cd dashboard

# Build the dashboard
npm run build
# Creates: dashboard/dist/

# Serve it with http-server
http-server dist/
# Visit http://127.0.0.1:8080 or any other URL shown
```

### Quick Analysis in Python

```python
import pandas as pd

# Load results
df = pd.read_parquet('data/outputs/labels.parquet')

# Basic statistics
print(f"Total scenarios: {len(df)}")
print(f"Health score distribution:\n{df['health_pct'].describe()}")

# Violations by EV count
for n in [50, 500, 5000]:
    health = df[df['n_sessions'] == n]['health_pct'].mean()
    print(f"N={n:5d} EVs: {health:6.1f}% avg health")
```

---

## 📖 Documentation

### For Different Audiences

| Role | Start Here | Time |
|------|-----------|------|
| **Grid Planner** | [Results Summary](#-results-summary) | 5 min |
| **Python Developer** | [Architecture](#-architecture) | 15 min |
| **Data Scientist** | `notebooks/phase1.ipynb` | 30 min |
| **DevOps Engineer** | [Deployment](#-deployment) | 20 min |
| **Researcher** | [Technical Report](Docs/Technical_Report.md) | 2 hours |

### Key Documents

- **[Technical Report](Docs/Technical_Report.md)** — Mathematical foundations, algorithm details
- **[notebooks/phase1.ipynb](notebooks/phase1.ipynb)** — End-to-end walkthrough (recommended entry point)
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Code contribution guidelines

---

## 🏗️ Architecture

### Five-Layer Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 1: Data Preparation                                   │
│ • CSV → Pandapower conversion (BuildNet)                     │
│ • EV charging timeseries (EVProfileMechanism)                │
│ 📊 Input: 2 CSV datasets                                     │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ Layer 2: Scenario Generation                                │
│ • 1,008 deterministic scenarios (CountGrowthScenarioFactory) │
│ • Spatial placement policies (UNIFORM, LOAD_PROPORTIONAL)    │
│ 📊 Output: [ScenarioSpec] × 1008                             │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ Layer 3: Physics Simulation                                 │
│ • AC power flow solver (Newton-Raphson, Pandapower)          │
│ • 96 timesteps per scenario (15-min resolution)              │
│ 📊 Output: [Voltages, Currents] per bus/line × 1008          │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ Layer 4: Stress Analysis & Scoring                          │
│ • PI (Performance Index) calculation                         │
│ • 9-tier severity classification                             │
│ • Zone-based aggregation                                     │
│ 📊 Output: [StressScoreResult] × 1008                        │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ Layer 5: Export & Presentation                              │
│ • Parquet: labels.parquet (ML dataset)                       │
│ • JSON: scenario_payloads/ (dashboard data)                  │
│ • React UI: Interactive visualization                        │
│ 📊 Output: Ready for dashboard + ML                          │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

```python
offline/
├── build_net.py              ← CSV → Pandapower conversion
├── ev_injection.py           ← Real EV demand mapping (Path A/B/C)
├── scenario_factory.py       ← Generate 1,008 deterministic scenarios
├── physics_loop.py           ← AC power flow timestep simulation
├── stress_score.py           ← PI calculation & tier classification
├── dataset_writer.py         ← Export to Parquet + JSON
└── grid_index.py             ← Spatial zone clustering (K-Means)

tests/
├── test_build_net.py         ← Network validity checks
├── test_ev_injection.py      ← EV demand accuracy
└── ...                       ← >80% coverage

dashboard/
├── src/
│   ├── App.jsx               ← Global state management
│   ├── components/
│   │   ├── MapView.jsx       ← Leaflet + circulation visualization
│   │   ├── TimeSlider.jsx    ← Timestep navigation (0-95)
│   │   └── SlidingPanel.jsx  ← Bus detail view
│   └── ...
└── vite.config.js            ← Build configuration
```

### Design Principles

1. **Modular Monolith:** Five independent layers, testable in isolation
2. **No Circular Dependencies:** Clean data flow (unidirectional)
3. **Reproducibility:** Deterministic seeding for all randomness
4. **Scalability:** Each layer replaceable without affecting others
5. **Type Safety:** Full Python type hints + mypy strict checking

---

## 📊 Results Summary

### Key Findings

**Green Zone** (N < 500 EVs)
- System health: >90% on average
- Violations: <5% of scenarios
- Recommendation: No grid upgrades needed immediately

**Yellow Zone** (500–2,000 EVs)
- System health: 60–90%
- Violations: 20–40% of scenarios
- Recommendation: Plan targeted reinforcement (2–3 years)

**Red Zone** (N > 2,000 EVs)
- System health: <60%
- Violations: 50%+ of scenarios
- Recommendation: Major infrastructure upgrade required

### Tier Distribution (All 1,008 Scenarios)

```
SAFE      ████████████████ 708 (70.2%)
NEAR      ████ 214 (21.2%)
VIOLATION █ 86 (8.5%)
```

### Sensitivity Analysis

| Parameter | Impact | Range |
|-----------|--------|-------|
| EV Count (N) | ⬆️ **Dominant** | 200–400% health variance |
| Uncertainty (α) | ⬆️ **Moderate** | 6–8% health variance |
| Placement Policy | ⬆️ **Moderate** | 5–10% health variance |
| Start Time | ⬆️ **Minor** | 2–3% health variance |

---

## 🧪 Testing

```bash
# Run all tests with coverage
pytest tests/ --cov=offline --cov-report=html

# Run specific test
pytest tests/test_physics_loop.py::test_acpf_convergence -v

# Check types
mypy offline tests/

# Code quality
flake8 offline tests/
```

**Current Status:** 
- ✅ 42 unit tests, all passing
- ✅ >80% code coverage
- ✅ Type-safe (mypy strict)

---

## 🚀 Deployment

### Local Development

```bash
# Run full pipeline
jupyter notebook notebooks/phase1.ipynb

# Start dashboard
cd dashboard && npm run dev
```

### Running from GitHub Clone

When you clone the full repository, the complete project structure is preserved:

```bash
# 1. Clone the full repository
git clone https://github.com/AnsR10S/ev-grid-advisory.git
cd ev-grid-advisory

# 2. Install Python dependencies (if running simulations)
pip install -r requirements.txt

# 3. Install Node dependencies for dashboard
cd dashboard
npm install

# 4. Choose your serving method:

# Option A: Development with hot reload
npm run dev
# Visit http://localhost:5173/

# Option B: Production build and serve
npm run build
http-server dist/
# Visit http://127.0.0.1:8080 (or any other URL shown)
```

**Bundle Location for Distribution:**
- After `npm run build`, the bundle is created at: `dashboard/dist/`
- To serve pre-built bundles: from the `dashboard/` folder, run `http-server dist/` or `http-server public/`
- ⚠️ **Important:** Make sure you're in the `dashboard/` directory before running `http-server dist/`

### Production (GitHub Pages)

```bash
# Build dashboard
cd dashboard && npm run build

# Deploy to GitHub Pages
git add dashboard/dist/
git commit -m "Deploy dashboard"
git push origin gh-pages
```

Now live at: `https://AnsR10S.github.io/ev-grid-advisory/`

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for:
- Code style guidelines (PEP 8 + type hints)
- Testing requirements (>80% coverage)
- Pull request process
- Commit message format

**Quick contribute:**

```bash
# 1. Fork & clone
git clone https://github.com/AnsR10S/ev-grid-advisory.git
cd ev-grid-advisory

# 2. Create feature branch
git checkout -b feat/amazing-feature

# 3. Write code + tests
# 4. Verify tests pass
pytest tests/

# 5. Push & open PR
git push origin feat/amazing-feature
```

---

## 📜 Citation

If you use this work in research, please cite:

```bibtex
@software{ev_grid_advisory_2026,
  title={EV Grid Advisory: AC Power Flow Simulation for Distribution Grids},
  author={Raya Fouad Mohamed ElSaid and Youssef Abdelfatah Abdelazeem Azzam},
  year={2026},
  url={https://github.com/AnsR10S/ev-grid-advisory},
  doi={10.5281/zenodo.xxxxx}
}
```

Or plain text:
```
Raya Fouad Mohamed ElSaid & Youssef Abdelfatah Abdelazeem Azzam (2026). 
EV Grid Advisory: AC Power Flow Simulation for Distribution Grids. 
Retrieved from https://github.com/AnsR10S/ev-grid-advisory
```

---

## 📋 Requirements

- **Python:** 3.8+
- **Core:** pandapower, pandas, numpy, scikit-learn
- **UI:** React 18+, Leaflet, Recharts
- **Testing:** pytest, pytest-cov
- **Development:** mypy, black, flake8

See [requirements.txt](requirements.txt) for full list with versions.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

**Data Attribution:**
- SimBench: Open source, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- ACN Dataset: Open source, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- Pandapower: Open source, [BSD-3-Clause](https://opensource.org/licenses/BSD-3-Clause)

---

## 🗺️ Roadmap

### Phase 2 (Q3 2026)
- [ ] OPF-based optimization (currently heuristic)
- [ ] Distributed renewable generation (solar, wind)
- [ ] Battery storage integration (stationary + V2G)
- [ ] Network topology optimization (line switching)

### Phase 3 (Q4 2026)
- [ ] Coupled thermal-electric simulation
- [ ] Demand response & price signals
- [ ] Time-series forecasting (LSTM)
- [ ] Real-world validation & calibration

---

## 📧 Contact & Support

- **Issues & Bug Reports:** [GitHub Issues](https://github.com/AnsR10S/ev-grid-advisory/issues)
- **Discussions:** [GitHub Discussions](https://github.com/AnsR10S/ev-grid-advisory/discussions)
- **Maintainers:** [Raya ElSaid (@AnsR10S)](https://github.com/AnsR10S) / [Youssef Azzam (@Youssef-Azzam)](https://github.com/Youssef-Azzam) (via [GitHub Issues](https://github.com/AnsR10S/ev-grid-advisory/issues))
- **Documentation:** [Docs/](Docs/)

---

## 🙏 Acknowledgments

- **SimBench Team** (Fraunhofer IWES) – Distribution feeder data
- **ACN Project** (Caltech/JPL) – Real EV charging sessions
- **Pandapower Team** (Fraunhofer IEE) – Excellent power flow solver
- **Contributors** – See [CONTRIBUTORS.md](CONTRIBUTORS.md)

---

<div align="center">

**Made with ⚡ for the energy transition**

[⬆ Back to top](#ev-grid-advisory)

</div>