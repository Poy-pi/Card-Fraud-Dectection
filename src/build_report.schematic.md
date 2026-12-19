# Schematic: `src/build_report.py`

## Purpose

Renders `report/report.docx` through LibreOffice's DOCX layout engine, preserving its native pagination, equation layout, images, tables, and paragraph spacing. It appends current model metrics and implementation-comparison summaries without changing the Word document or retraining models.

## Flow

```mermaid
flowchart TD
    A[report/report.docx] --> B[LibreOffice native DOCX to PDF conversion]
    B --> C[base PDF with original layout preserved]
    D[param.config report and model sections] --> E[resolve source, output, and result JSON paths]
    F[available model JSON reports] --> G[extract AP, ROC-AUC, threshold metrics, timings, and settings]
    G --> H[render model-results and comparison appendix PDF]
    K[available comparison JSON reports, including raw/scaled/PCA KNN metrics] --> H
    C --> I[merge source pages then appendix pages]
    H --> I
    I --> J[report.pdf]
```

## Inputs and outputs

Inputs: `report/report.docx`; LibreOffice available on PATH or the configured Flatpak app; `[report]` settings in `param.config`; configured model JSON reports under `figures/`; and comparison JSON reports under `figures/comparisons/` or `figures/scenarios/`. Missing model JSONs are listed in the results appendix. Output: root `report.pdf` by default. The original PDF pages are merged unchanged before the appended results pages; the DOCX is read only.

## How to run and modify parameters

**Run:** `.venv/bin/python src/build_report.py`; from the project menu run `.venv/bin/python run_project.py --report`; or use `make report`.

**Arguments:** `--source-docx PATH` changes the source Word file, `--output PATH` changes the PDF destination, `--include-model-results true|false` controls the results appendix, and `--renderer auto|system|flatpak` selects LibreOffice.

**Modify:** Change the `source_docx` path, output PDF path, result inclusion, and the Flatpak app ID in `[report]` in `param.config`. Model result locations follow the output paths in the respective model sections. Command-line arguments override report settings.
