# Digital Twin Evolution Extended Abstract

This folder contains a concise project paper tracing the implementation from:

1. `grid-ev-advisory`
2. `DigitalTwin_final`
3. `DigitalTwin.2.0`

Compile from this directory:

```powershell
latexmk -pdf main.tex
```

Or:

```powershell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The figures are project-generated evidence. Editable Mermaid and PlantUML sources are in `diagrams/`.
