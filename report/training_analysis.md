# Training analysis

This working analysis summarizes the model reports currently stored under `../figures/`. The models use the saved prepared training and testing splits. The held-out test set contains 85,443 rows and 108 fraud cases. Thresholds and candidate settings are selected using validation data; the test set is for final evaluation only.

## Saved model results

| Model | Selected setting | Test AP | ROC-AUC | Precision | Recall | F1 | TP / FP / TN / FN | Fit time (s) | Test inference (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Library KNN | K=21; 5 sampled groups of 1,000; standardized Euclidean features | 0.7391 | 0.8842 | 0.9059 | 0.7130 | 0.7979 | 77 / 8 / 85,327 / 31 | 0.56 | 38.21 |
| NumPy KNN | K=21; same configured sampling and preprocessing | 0.7391 | 0.8842 | 0.9059 | 0.7130 | 0.7979 | 77 / 8 / 85,327 / 31 | 0.58 | 96.12 |
| Decision Tree | depth=8 selected by validation AP | 0.5874 | 0.8253 | 0.8372 | 0.6667 | 0.7423 | 72 / 14 / 85,321 / 36 | 23.20 | 0.0063 |
| Random Forest | 50 trees selected from 10/25/50 candidates; depth 3 | 0.6178 | 0.9430 | 0.9574 | 0.4167 | 0.5806 | 45 / 2 / 85,333 / 63 | 73.02 | 1.23 |
| Optional Gradient Boosted Tree | 50 selected stages; depth 2; learning rate 0.1 | 0.6867 | 0.8749 | 0.9390 | 0.7130 | 0.8105 | 77 / 5 / 85,330 / 31 | 532.28 | 0.34 |

AP is average precision, not trapezoidal PR-AUC. Counts are ordered TP / FP / TN / FN. Timing fields are copied from each model's own report and have not been normalized across different fitting and scoring procedures.

## Training choices and interpretation

- **PCA and KNN ablation:** The preprocessing report records a chronological 70/15/15 split and fits scaling/PCA on training rows only. Ten components explain 42.32% of variance. A matched K=5 KNN comparison on unscaled raw, standardized raw, and PCA-projected features reports test AP values of 0.4524, 0.7288, and 0.7205 respectively. Each representation used five shared reference groups of 1,000 rows, with thresholds selected on validation F1. See `../figures/scenarios/train_only_pca/pca_preprocessing_report.json` and `knn_preprocessing_scores.csv`. The older top-level PCA dimension comparison contains 10- and 27-component rows.
- **KNN:** Both implementations selected K=21 from 1, 3, 5, 11, and 21 using validation AP. The score threshold is selected on validation F1. Equal test scores and confusion counts are consistent with matching distance, ordering, and vote behavior. The NumPy inference time is higher in this saved run; timing is hardware- and implementation-dependent.
- **Decision Tree:** Validation AP selects the depth, and validation F1 selects the threshold. The saved report selected depth 8. The tree uses Gini impurity and balanced class weights.
- **Random Forest:** Each tree uses a bootstrap sample and a randomized square-root feature subset. Validation AP selected the 50-tree prefix, and validation F1 selected the threshold. Individual-tree metrics and ensemble metrics are both in `random_forest_report.json`; see the companion comparison in [`comparative_analysis.md`](comparative_analysis.md).
- **Gradient Boosting:** This optional model fits residual trees to `y-p`, updates logits at the configured learning rate, and tracks training and validation binary log loss. The saved run reached its 50-stage maximum; its loss history and plot are under `../figures/`.

## Curves, costs, and remaining measurements

The precision-recall, metric, and threshold sensitivity plots are under `../figures/`, each with a same-stem CSV. The optional boosting loss plot shows training and validation loss by stage. Reports include fit/inference time and serialized model size. They do not record peak memory; Part 10's computational-cost discussion should include memory measurements if those are collected in a future controlled run.

These are snapshots from the reports currently in the repository, not a claim that every E0–E6 scenario has a fresh saved result. Use `make required` for core modules and comparisons, `make knn-pca-ablation` for E1/E2, and `make graphs` for the graph workflow.
