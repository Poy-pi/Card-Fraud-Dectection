# Reusable Decision Tree script

`Decision_tree.py` reads one labeled CSV, infers the feature matrix from its columns, fits one classification or regression tree, and exports a pickle model plus JSON node table. The lowercase `decision_tree.py` is an executable alias. Features are all numeric columns except the selected target, `Time`, and `source_row`.

## Run

```bash
.venv/bin/python Decision_tree/Decision_tree.py --input archive/training.csv --depth 3
.venv/bin/python Decision_tree/decision_tree.py --input figures/random_forest/current.csv --depth 3 --output-dir figures/random_forest/tree_001
```

Options: `--input` (`--data`) defaults to `archive/training.csv`; `--select-depth` selects from validation AP and refits the selected tree on all input training rows, while `--no-select-depth` disables configured selection for a fixed-depth fit; `--depth-candidates` defaults to `1,2,3,4,5,8`; `--validation-fraction` defaults to 0.15; optional `--validation` supplies validation rows for a fixed-depth tree; `--test` defaults to `archive/testing.csv`; `--target` defaults to `Class`; `--depth` (`--max-depth`) defaults to 3; `--criterion` is `gini`, `entropy`, or `log_loss`; `--min-samples-leaf` defaults to 1; `--class-weight` defaults to `balanced`; `--max-features` is `all`, `sqrt`, or `log2`; `--seed` defaults to 42; `--output-dir` defaults to `figures/decision_tree`. The test CSV is required unless an ensemble invokes the internal `--skip-test` mode. Validation F1 selects the threshold when validation is used.

The project config enables validation-based depth selection by default; use `--no-select-depth` for a fixed-depth fit. The selected depth uses validation AP and its threshold uses validation F1; the test CSV is reserved for final reporting. For larger datasets, `--min-samples-leaf 5` or `10` can reduce overfitting. `--class-weight balanced` compensates for the rare fraud class. The model also exposes `fit_classification_tree`, `fit_regression_tree`, `tree_node_table`, and `save_tree_artifact`; the forest scripts call the fitters and exporter.

Outputs in the selected directory are `decision_tree.pkl`, `decision_tree_structure.json`, `decision_tree_predictions.csv`, and `report.json`. Test predictions and metrics always use `archive/testing.csv` by default. The report records detected matrix dimensions and feature names.
