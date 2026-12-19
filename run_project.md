# Project Wrapper Instructions

`run_project.py` is the interactive entry point for standalone programs, required mathematical walkthroughs, the §7.3 three-regime experiment, the §7.4 synthetic fraud example, E0–E6 experiments, graph generation, and report generation.

Run `.venv/bin/python run_project.py` from the repository root to open the menus. Use `--report` to build root `report.pdf` from `report/report.docx` and exit. At the standalone-script menu, optional command-line arguments can be entered for the selected script.

## Required mathematical walkthroughs (§6.2)

The menu provides four paths matching the required walkthroughs:

1. **PCA:** manual mean/covariance/eigenpair/projection/reconstruction calculations, NumPy and scikit-learn comparisons, orthogonality, reconstruction error, and changed-sample analysis.
2. **KNN:** matched NumPy/library distance, neighbor, voting and tie behavior with numerical score differences; the train-only dataset PCA comparison also reports validation/test KNN metrics for unscaled raw, standardized raw, and PCA-projected features on the same split and sampled reference groups. It records neighbor order before scaling, after scaling, and after projection.
3. **Decision Tree:** enumerate feasible midpoint stump candidates and weighted Gini gains, then compare with a greedy library depth-one tree.
4. **Random Forest:** illustrate bootstrap sampling and score averaging, run the full library forest, and compare individual-tree and ensemble test metrics. The report includes randomized feature subsets and validation-based tree-prefix/threshold selection.

## Required three-regime experiment (§7.3)

The separate experiment menu covers all three regimes:

1. **Exact solving:** solve the fixed linear system and eigenproblem exactly, check substitution, and compare with floating-point NumPy results.
2. **Data-driven PCA:** fit PCA to two different toy training samples and compare leading subspaces, explained variance, and reconstruction error on shared held-out points.
3. **Toy KNN and tree:** use the same labeled points for exact distance ranking and empirical KNN voting, enumerate local stump candidates, and compare with greedy library tree construction.

The §7.4 five-point fraud example and its perturbation remain a separate menu choice.

## Experiments and settings

The E0–E6 experiment menu runs an always-legitimate baseline, raw/PCA KNN, raw/PCA tree and forest, and optional boosting. Raw-feature scenarios reconstruct train/test rows using `source_row`; PCA-feature scenarios use the prepared archive splits. E3 and E5 use the `[decision_tree]` settings in `param.config`, including validation depth selection.

Paths and scenario defaults are read from `param.config`. `[run_project]` controls experiment data paths, the scenario K grid, and scenario output directory. `[implementation_comparisons]` controls comparison inputs, paired KNN settings, PCA split/scaling defaults, and comparison output paths. `[report]` controls the Word source and combined PDF destination. Model, comparison, and graph outputs are under `figures/`; the combined report PDF is at the repository root. Each script accepts command-line overrides where defined.
