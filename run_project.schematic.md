# Schematic: `run_project.py`

## Purpose

Root-level interactive launcher for standalone programs, required course walkthroughs, the E0–E6 experiment scenarios, graphs, and report creation. It launches selected actions; it does not start every model automatically.

## Flow

```mermaid
flowchart TD
    A[run_project.py] --> B{top-level menu}
    B -->|standalone program| C[choose script and optional CLI arguments]
    B -->|mathematical walkthrough| D{select requirement group}
    D -->|§6.2| E{four required walkthroughs}
    E --> E1[PCA manual and library comparison]
    E --> E2[KNN matched implementations and neighbor geometry]
    E --> E3[enumerated stump and greedy library tree]
    E --> E4[bootstrap example and full Random Forest comparison]
    D -->|§7.3| F{three mathematical regimes}
    F --> F1[exact solution versus floating point]
    F --> F2[PCA fitted to two samples]
    F --> F3[same toy data for KNN and tree]
    D -->|§7.4| G[five-point fraud example and perturbation]
    B -->|E0-E6| H[configured raw/PCA model scenarios]
    B -->|graphs| I[src/graph_results.py]
    B -->|report| J[src/build_report.py]
    H --> K[model and comparison artifacts under figures/]
    I --> K
    J --> L[root report.pdf]
```

## Inputs and outputs

Project paths and scenario defaults load from root `param.config`. `[run_project]` supplies source/prepared data paths, K grid, and scenario artifact root. `[implementation_comparisons]` supplies paired comparison and PCA settings. `[decision_tree]` supplies tree behavior for E3/E5. The comparison workflows call `src/implementation_comparisons.py`; model and report workflows call their separate module scripts. Raw scenarios preserve train/test membership by matching `source_row` IDs.

The §6.2 KNN path writes paired implementation scores and a report, then transformed chronological PCA splits, a per-row KNN comparison CSV, and a report of validation/test metrics for unscaled raw, standardized raw, and PCA-projected features. It uses the same split and sampled reference groups for each representation and selects thresholds on validation data. The PCA report also records neighbor-order changes. The §6.2 stump path writes candidate and library comparison JSON. The Random Forest path writes its model artifacts/report under its configured forest directory; the report contains member-tree and ensemble scores. The §7.3 PCA path writes the two-sample calculations in `figures/pca_numpy_walkthrough.json`; the exact and toy KNN/tree regimes print their calculations, with the stump comparison JSON under `figures/scenarios/`. Scenario outputs go under `figures/`.

Report mode reads `report/report.docx` and available model/comparison JSONs, then writes root `report.pdf`. The Word document is read only.

## How to run and modify parameters

**Run:** `.venv/bin/python run_project.py` opens the menu; `.venv/bin/python run_project.py --report` builds root `report.pdf`; `.venv/bin/python run_project.py --scenario E1` runs one configured experiment scenario; `--help` shows the wrapper options.

**Arguments:** `--report` and `--scenario E0…E6` are mutually exclusive operation selectors. At the standalone-script menu, additional script CLI options can be entered. Mathematical walkthrough inputs such as the specified toy points are fixed exercise data in the source; configurable paths and model settings load from `param.config`.

**Modify:** Change data paths, scenario K values, and output root in `[run_project]`; comparison settings in `[implementation_comparisons]`; and model settings in their named sections. To add or rename menu actions, edit `SCRIPTS`, `math_scenario_menu`, and `experiment_menu` in `run_project.py`.
