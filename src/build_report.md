# Report Builder Instructions

`src/build_report.py` converts the existing `report.docx` to PDF, then appends a results appendix from available model JSON reports and implementation-comparison JSON files. The DOCX is an input and is not edited. The configured output is the root `report.pdf`.

Run `.venv/bin/python src/build_report.py` or `.venv/bin/python run_project.py --report`. Use `--source-docx PATH` to choose another Word input and `--output PATH` to select another PDF destination. `--include-model-results true|false` controls the appendix; `--renderer auto|system|flatpak` selects LibreOffice discovery, and `--flatpak-app` changes its Flatpak application ID. Runtime defaults load from `[report]` in `param.config`, and command-line values override them.

The script writes intermediate converted and combined PDFs to a temporary directory, merges the pages, and writes only the final PDF to the configured output path. It reads model result JSONs from their configured figure paths and comparison reports from `figures/comparisons/` and `figures/scenarios/`; it does not retrain models.
