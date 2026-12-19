# Random Forest runner

`Random_forest.py` splits `archive/training.csv` into fitting and validation rows, then bootstraps every candidate tree only from fitting rows. It writes each sample to `figures/random_forest/current.csv` and invokes `Decision_tree/Decision_tree.py` at fixed depth with internal depth selection disabled; this avoids splitting rare-class bootstrap samples into unusable validation partitions. The forest's own validation rows select the tree-count prefix by average precision and the decision threshold by F1. The frozen selected forest is scored on `archive/testing.csv`; model artifacts and reports are written under `figures/random_forest/`.

CLI: `--input`, `--test`, `--target`, `-n` rows per tree (default 1000), `-d` max depth (default 3), `-t` maximum tree count (default 50), `--tree-candidates` (default `10,25,50`), `--validation-fraction` (0.15), `--seed` (42), `--current`, and `--forest-dir`. The base tree uses `max_features=sqrt` to add feature randomness.

Outputs: a forest pickle, JSON report with validation selection, timing and model size, ensemble score CSV, and each selected tree pickle/structure. `current.csv` is a working bootstrap sample written during the run. The `-n` sample is drawn with replacement.
