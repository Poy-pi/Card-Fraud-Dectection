# NumPy Decision Tree stump

`decision_tree_numpy.py` reads `archive/training.csv` by default, infers all feature columns from the schema, enumerates midpoints between each feature's distinct sorted values, and selects the split with the largest weighted Gini decrease. This is a one-split tree: root stump at depth 0, two terminal leaves at depth 1. It uses `src/model_utils.py` helpers `load_labeled_csv`, `impurity`, and `stump_candidates`.

## Run

```bash
.venv/bin/python Decision_tree/decision_tree_numpy.py --input archive/training.csv
```

`--input` defaults to `archive/training.csv`; `--target` defaults to `Class`; `--depth` accepts 0 or 1 and defaults to 0 (the implementation remains one stump); `--output-dir` defaults to `figures/decision_tree_numpy`.

The generated `decision_tree_numpy.json` includes input matrix dimensions, every candidate feature/threshold and Gini gain, the selected root split, and both leaves with class counts and predictions.
