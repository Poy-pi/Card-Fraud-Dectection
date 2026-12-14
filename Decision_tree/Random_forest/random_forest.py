"""Fit a bootstrap random forest from the shared decision-tree implementation.

The CSV contains one row per node and a ``tree_id`` column. By default, the
forest has 100 trees and each tree draws as many rows as the training set,
with replacement.

Examples::

    python Decision_tree/Random_forest/random_forest.py
    python Decision_tree/Random_forest/random_forest.py --n 25 --m 5000
    python Decision_tree/Random_forest/random_forest.py --n 25 --m 5000 --random-state 7
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import sys

import numpy as np

DECISION_TREE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DECISION_TREE_DIR.parent
sys.path.insert(0, str(DECISION_TREE_DIR))

from decision_tree import TREE_COLUMNS, fit_tree_from_data, load_training_data, tree_node_rows


TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "forest.csv"
DEFAULT_TREES = 100


def train_forest(
    n_trees: int = DEFAULT_TREES,
    rows_per_tree: int | None = None,
    random_state: int | None = None,
    training_path: Path = TRAINING_PATH,
    output_path: Path = OUTPUT_PATH,
) -> tuple[int, int, float]:
    """Fit and export a bootstrap forest; return tree count, rows/tree, fit time."""
    if n_trees < 1:
        raise ValueError("--n must be at least 1")
    feature_names, features, labels = load_training_data(Path(training_path))
    if rows_per_tree is None:
        rows_per_tree = len(labels)
    if rows_per_tree < 2:
        raise ValueError("--m must be at least 2")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["model_type", "tree_id", *TREE_COLUMNS]
    rng = np.random.default_rng(random_state)
    fit_start = time.perf_counter()
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for tree_id in range(n_trees):
            tree_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            classifier, _ = fit_tree_from_data(
                features,
                labels,
                feature_names,
                rows_per_tree,
                mode="forest",
                random_state=tree_seed,
                max_features="sqrt",
            )
            rows = tree_node_rows(classifier, feature_names, tree_id=tree_id)
            for row in rows:
                writer.writerow({"model_type": "random_forest", **row})
    fit_seconds = time.perf_counter() - fit_start
    return n_trees, rows_per_tree, fit_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_TREES, help="number of trees (default: 100)")
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help="bootstrap draws per tree (default: number of training rows)",
    )
    parser.add_argument("--random-state", type=int, default=None, help="optional random seed")
    parser.add_argument("--training", type=Path, default=TRAINING_PATH, help="training CSV path")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="forest CSV output path")
    args = parser.parse_args()
    try:
        tree_count, rows_per_tree, fit_seconds = train_forest(
            args.n, args.m, args.random_state, args.training, args.output
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Trees: {tree_count}")
    print(f"Bootstrap rows per tree: {rows_per_tree}")
    print(f"Random state: {args.random_state if args.random_state is not None else 'unseeded'}")
    print(f"Fit seconds: {fit_seconds:.6f}")
    print(f"Forest CSV: {args.output.resolve()}")


if __name__ == "__main__":
    main()
