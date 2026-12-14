# Final Deck Sections 6-9 Package

Generated: 2026-06-17

This folder contains slide-ready content and generated assets for slides 28-40 of the final project presentation.

## Files

- `slides_28_40_content.md`: exact slide content, speaker intent, and source references.
- `slides_28_40_spec.json`: structured slide specification for a notebook or presentation builder.
- `slides_28_40_matrix.csv`: compact slide matrix for checking slide order and content.
- `slides_28_40_visual_mockup.html`: quick visual index of the generated assets.
- `assets/`: PNG assets for slides 28-40.
- `assets/_visual_qa_contact_sheet.png`: contact sheet used for quick overlap checks.

## Build Command

From the project root:

```powershell
python scripts\build_final_deck_section_6_9_assets.py
```

The generator reads project evidence from the LaTeX report tables and presentation planning documents, then regenerates this package.

## Notes

- Slide 32 uses measured model results from the model comparison table.
- Slide 36 uses a relative Gantt chart rather than fixed calendar dates.
- Cost Analysis and Timetable remain one agenda section.
