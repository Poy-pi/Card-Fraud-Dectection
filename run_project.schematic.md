# Schematic: `run_project.py`

## Purpose

Root-level interactive launcher for the standalone project programs, the course's mathematical examples, and the recommended E0–E6 experiment scenarios. It never starts every script automatically; the user selects one action from the menus.

## Flow

```mermaid
flowchart TD
    A[run_project.py from repository root] --> B{top-level menu}
    B -->|standalone script| C[select script and optional CLI arguments]
    C --> D[launch with current Python interpreter]
    B -->|mathematical scenario| E[exact solve with substitution, PCA, synthetic fraud, forest example, or implementation comparison]
    E -->|KNN comparison| E1[matched NumPy and library scores]
    E -->|stump comparison| E2[enumerated stump and depth-one library tree]
    E -->|dataset PCA| E3[chronological split; fit transform on train only]
    B -->|experiment scenario| F{select E0 through E6}
    F -->|E0| G[score always-legitimate baseline on test labels]
    F -->|E1/E3/E4| H[derive raw train/test CSVs using source_row]
    F -->|E2/E5/E6| I[use prepared PCA train/test CSVs]
    H --> J[run selected KNN/tree/forest scripts]
    I --> J
    B -->|graphs| K[run graph_results.py on existing score artifacts]
    B -->|build report| L[combine report.docx and result JSONs into report.pdf]
```

## Inputs and outputs

Default data paths and scenario output paths load from `[run_project]` and `[implementation_comparisons]` in root `param.config`. Raw experiment scenarios preserve the prepared split by matching its `source_row` IDs against the source file; generated raw train/test copies and scenario model artifacts are written under `figures/scenarios/`. E3 and E5 take tree settings, including validation depth selection, from `[decision_tree]`. The exact, synthetic fraud, bootstrap, and E0 examples print their calculations. The toy PCA walkthrough calls `src/PCA_numpy.py`. The implementation comparison scenarios call `src/implementation_comparisons.py`: KNN comparison writes paired score data and a report, stump comparison writes selected split comparisons, and dataset PCA writes chronological transformed splits, neighbor-order diagnostics, and a report under `figures/scenarios/`. Their KNN, stump seed, and PCA parameters load from `[implementation_comparisons]`. Report mode reads `report.docx`, model JSONs, and available comparison JSONs, then writes root `report.pdf`.

## How to run and modify parameters

**Run:** `.venv/bin/python run_project.py` opens the menu; `python run_project.py --report` builds root `report.pdf` and exits; `python run_project.py --help` displays launcher help.

**Arguments:** At the standalone-script menu, enter optional arguments for the selected script, such as `--k-grid 1,3,5,11,21` or `--help`. The comparison script supports `--mode knn|stump|pca` and mode-specific arguments described in `src/implementation_comparisons.md`; wrapper defaults are in `math_scenario_menu`. The report option reads `report.docx` and existing model result JSONs; the scenario menu runs the specified experiment settings and configured data paths.

**Modify:** Change project paths and the KNN grid in `[run_project]`, comparison parameters in `[implementation_comparisons]`, and tree options used by E3/E5 in `[decision_tree]` in `param.config`; change script mappings in `SCRIPTS`, scenario commands in `experiment_scenario`, and displayed labels in `experiment_menu`. Model defaults live in each script's config section; CLI arguments override them.

**Scenario mapping:** The mathematical menu runs exact and toy walkthroughs plus the three direct comparison/preprocessing choices. E0 is the always-legitimate test baseline; E1 uses scaled raw features with both KNN implementations; E2 uses the prepared PCA features with both KNN implementations; E3/E4 run a tree/forest on raw features; E5 runs a tree and forest on prepared PCA features; E6 runs optional boosting on prepared PCA features. The raw-feature copies are derived from the existing split's source-row IDs, so train/test membership is preserved.
