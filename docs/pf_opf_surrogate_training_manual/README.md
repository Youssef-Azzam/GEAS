# PF/OPF Surrogate V2 Training Manual

This folder contains a long-form LaTeX manual for notebook 30:

`notebooks/30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.ipynb`

The main file is:

`pf_opf_surrogate_training_manual.tex`

To build a PDF, use one of these from this folder:

```powershell
pdflatex pf_opf_surrogate_training_manual.tex
pdflatex pf_opf_surrogate_training_manual.tex
```

or, if `latexmk` is installed:

```powershell
latexmk -pdf pf_opf_surrogate_training_manual.tex
```

The document is intentionally written as lecture notes:

- Part I is a compact executive summary.
- Part II explains the data files and the staged Kaggle/HF campaign.
- Part III explains EDA and how to read the figures.
- Part IV explains canary training, full training, baselines, GNNs, metrics, and outputs.
- Part V explains architecture and training pseudocode.
- Part VI covers troubleshooting, RAM, claim boundaries, and thesis reporting rules.
- The appendix adds data dictionaries, feature policy rules, leakage examples, graph tensor walkthroughs, architecture pyramids, metric examples, OPF proxy notes, calibration/OOD/XAI notes, and report-writing templates.

Current compiled PDF: 81 pages.
