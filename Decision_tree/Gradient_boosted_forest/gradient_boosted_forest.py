"""Fit logistic gradient-boosted regression trees for binary fraud labels.

Each stage fits a regression tree to sampled negative log-loss gradients
``Class - probability`` and updates the ensemble logit scores. The output CSV
stores one row per node and stage. Defaults are 100 stages and all training
rows per stage.

Examples::

    python Decision_tree/Gradient_boosted_forest/gradient_boosted_forest.py
    python Decision_tree/Gradient_boosted_forest/gradient_boosted_forest.py --n 25 --m 5000
    python Decision_tree/Gradient_boosted_forest/gradient_boosted_forest.py --n 25 --m 5000 --random-state 7
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

DECISION_TREE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DECISION_TREE_DIR.parent
sys.path.insert(0, str(DECISION_TREE_DIR))

from decision_tree import load_training_data


TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "forest.csv"
DEFAULT_TREES = 100
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MAX_DEPTH = 3

CSV_COLUMNS = [
    "model_type",
    "stage_id",
    "node_id",
    "left_child",
    "right_child",
    "feature_index",
    "feature_name",
    "threshold",
    "leaf_value",
    "sample_count",
    "impurity",
    "feature_names_json",
    "initial_logit",
    "learning_rate",
]


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return np.exp(-np.logaddexp(0.0, -logits))


def train_boosted_forest(
    n_trees: int = DEFAULT_TREES,
    rows_per_tree: int | None = None,
    random_state: int | None = None,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_depth: int = DEFAULT_MAX_DEPTH,
    training_path: Path = TRAINING_PATH,
    output_path: Path = OUTPUT_PATH,
) -> tuple[int, int, float]:
    """Fit and export stagewise logistic boosting; return count, sample size, time."""
    if n_trees < 1:
        raise ValueError("--n must be at least 1")
    if learning_rate <= 0 or not np.isfinite(learning_rate):
        raise ValueError("--learning-rate must be a finite number greater than 0")
    if max_depth < 1:
        raise ValueError("--max-depth must be at least 1")

    feature_names, features, labels = load_training_data(Path(training_path))
    if rows_per_tree is None:
        rows_per_tree = len(labels)
    if rows_per_tree < 2:
        raise ValueError("--m must be at least 2")
    if rows_per_tree > len(labels):
        raise ValueError(f"--m ({rows_per_tree}) exceeds the {len(labels)} available training rows")

    prevalence = float(labels.mean())
    epsilon = np.finfo(np.float64).eps
    prevalence = float(np.clip(prevalence, epsilon, 1.0 - epsilon))
    initial_logit = float(np.log(prevalence / (1.0 - prevalence)))
    logits = np.full(len(labels), initial_logit, dtype=np.float64)
    rng = np.random.default_rng(random_state)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_schema = json.dumps(feature_names)

    fit_start = time.perf_counter()
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for stage_id in range(n_trees):
            probabilities = sigmoid(logits)
            residuals = labels.astype(np.float64) - probabilities
            if rows_per_tree == len(labels):
                sampled_indices = np.arange(len(labels))
            else:
                sampled_indices = rng.choice(len(labels), size=rows_per_tree, replace=False)

            stage_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            regressor = DecisionTreeRegressor(max_depth=max_depth, random_state=stage_seed)
            regressor.fit(features[sampled_indices], residuals[sampled_indices])
            logits += learning_rate * regressor.predict(features)

            tree = regressor.tree_
            for node_id in range(tree.node_count):
                left_child = int(tree.children_left[node_id])
                right_child = int(tree.children_right[node_id])
                is_leaf = left_child == right_child
                feature_index = -1 if is_leaf else int(tree.feature[node_id])
                writer.writerow(
                    {
                        "model_type": "gradient_boosted_forest",
                        "stage_id": stage_id,
                        "node_id": node_id,
                        "left_child": -1 if is_leaf else left_child,
                        "right_child": -1 if is_leaf else right_child,
                        "feature_index": feature_index,
                        "feature_name": "" if is_leaf else feature_names[feature_index],
                        "threshold": "" if is_leaf else repr(float(tree.threshold[node_id])),
                        "leaf_value": repr(float(tree.value[node_id][0][0])) if is_leaf else "",
                        "sample_count": int(tree.n_node_samples[node_id]),
                        "impurity": repr(float(tree.impurity[node_id])),
                        "feature_names_json": feature_schema if stage_id == 0 and node_id == 0 else "",
                        "initial_logit": repr(initial_logit) if stage_id == 0 and node_id == 0 else "",
                        "learning_rate": repr(learning_rate) if stage_id == 0 and node_id == 0 else "",
                    }
                )
    fit_seconds = time.perf_counter() - fit_start
    return n_trees, rows_per_tree, fit_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_TREES, help="number of boosting stages (default: 100)")
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help="rows sampled without replacement per stage (default: all training rows)",
    )
    parser.add_argument("--random-state", type=int, default=None, help="optional random seed")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--training", type=Path, default=TRAINING_PATH, help="training CSV path")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="forest CSV output path")
    args = parser.parse_args()
    try:
        tree_count, rows_per_tree, fit_seconds = train_boosted_forest(
            args.n,
            args.m,
            args.random_state,
            args.learning_rate,
            args.max_depth,
            args.training,
            args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Boosting stages: {tree_count}")
    print(f"Rows per stage: {rows_per_tree}")
    print(f"Random state: {args.random_state if args.random_state is not None else 'unseeded'}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Fit seconds: {fit_seconds:.6f}")
    print(f"Boosted forest CSV: {args.output.resolve()}")


if __name__ == "__main__":
    main()
