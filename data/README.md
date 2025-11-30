# Data Directory

This directory stores input datasets and generated outputs for the Grid EV Advisory pipeline.

## Required Datasets

Download and place the following datasets in this directory before running the pipeline:

### 1. SimBench Power Grid Data
- **Source:** [SimBench](https://simbench.de/en/datasets/)
- **Dataset:** `1-MVLV-Mixed-all-0-sw` (Medium/Low Voltage Mixed grid)
- **Place in:** `data/1-MVLV-Mixed-all-0-sw/`

### 2. ACN EV Charging Data
- **Source:** [ACN-Data](https://ev.caltech.edu/dataset)
- **Dataset:** Static dataset (Caltech & JPL sites)
- **Place in:** `data/ACN-Data-Static-main/`

### 3. EV Charging Patterns (Optional)
- **Source:** [Kaggle EV Charging Patterns](https://www.kaggle.com/datasets)
- **Place in:** `data/ev_charging_patterns/`

## Generated Outputs

After running the pipeline, outputs will appear in:
- `data/phase1/` — Phase 1 dataset (Parquet + JSON)
- `data/interim/` — Intermediate processing files

## Directory Structure

```
data/
├── 1-MVLV-Mixed-all-0-sw/     ← SimBench grid CSVs
├── ACN-Data-Static-main/       ← ACN charging sessions
├── ev_charging_patterns/       ← Supplementary EV data
├── datasets/                   ← Additional datasets
├── interim/                    ← Intermediate outputs
├── phase1/                     ← Final Phase 1 dataset
└── README.md                   ← This file
```

> **Note:** Data files are excluded from version control due to size (~3 GB total).
> Run `python scripts/build_phase1_dataset.py` to regenerate outputs from source data.
