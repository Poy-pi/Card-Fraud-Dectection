# Project Wrapper Instructions

`run_project.py` is the interactive entry point for standalone programs, mathematical examples, implementation comparisons, E0–E6 experiments, graph generation, and report generation.

Run `.venv/bin/python run_project.py` from the repository root to open the menus. Use `--report` to build the root `report.pdf` and exit. At the standalone-script menu, optional command-line arguments can be entered for the selected script.

The mathematical and comparison menu includes an exact linear-system solution with substitution check, fixed eigenproblem and sample-PCA calculations, the synthetic fraud KNN/stump exercise, a bootstrap illustration, direct NumPy/library KNN score comparison, NumPy/library stump comparison, and raw-data train-only PCA preprocessing with neighbor-order diagnostics. All generated comparison artifacts are placed under `figures/scenarios/`.

The E0–E6 experiment menu runs the always-legitimate baseline, raw/PCA KNN, raw/PCA tree and forest, and optional boosting scenarios. Raw-feature scenarios reconstruct train/test rows using `source_row`; PCA-feature scenarios use the prepared archive splits. E3 and E5 use the `[decision_tree]` settings in `param.config`, including whether validation selects the depth. Model artifacts, comparison results, and graphs are written under `figures/`; the report PDF is written to the repository root. Report generation reads the Word report and model JSON results without changing the DOCX.

Paths and scenario defaults are read from `param.config`. Change `[run_project]` for experiment data paths, KNN grid, and scenario output directory. Change `[implementation_comparisons]` for comparison data paths, paired KNN settings, PCA dimension/split/scaling defaults, and direct-run output path. Model, comparison, and graph artifacts are configured under `figures/`; the report PDF path remains at the repository root. Change the wrapper's menu definitions in `run_project.py` to add or alter choices. Each script accepts command-line overrides where defined.
