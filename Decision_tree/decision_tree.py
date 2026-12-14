"""Fit and export a decision tree for the prepared fraud data.

By default, all rows from ``archive/training.csv`` are used. In standalone
mode, ``--n`` selects distinct rows without replacement. Forest mode samples
with replacement for bootstrap training. ``--mode`` also selects a separate
default CSV output path for each use.

Examples (run from any working directory)::

    python Decision_tree/decision_tree.py
    python Decision_tree/decision_tree.py --n 10000
    python Decision_tree/decision_tree.py --n 10000 --random-state 7
    python Decision_tree/decision_tree.py --n 10000 --mode forest
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
TESTING_PATH = PROJECT_ROOT / "archive" / "testing.csv"
STANDALONE_TREE_PATH = Path(__file__).resolve().parent / "standalone_tree.csv"
FOREST_TREE_PATH = Path(__file__).resolve().parent / "forest_tree.csv"
TREE_PATH = STANDALONE_TREE_PATH
TREE_COLUMNS = [
    "node_id",
    "left_child",
    "right_child",
    "feature_index",
    "feature_name",
    "threshold",
    "sample_count",
    "impurity",
    "predicted_class",
    "probability_0",
    "probability_1",
    "feature_names_json",
]


def load_training_data(path: Path = TRAINING_PATH) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load numeric features and binary labels, inferring the feature width."""
    data = pd.read_csv(path)
    if "Class" not in data.columns:
        raise ValueError("Training data must contain a 'Class' label column")

    feature_names = [str(column) for column in data.columns if column != "Class"]
    if not feature_names:
        raise ValueError("Training data must contain at least one feature besides 'Class'")

    try:
        features = data[feature_names].to_numpy(dtype=np.float64)
        labels = pd.to_numeric(data["Class"], errors="raise").to_numpy()
    except (TypeError, ValueError) as exc:
        raise ValueError("Training features and labels must be numeric") from exc

    if not len(data):
        raise ValueError("Training data contains no rows")
    if not np.isfinite(features).all():
        raise ValueError("Training features contain missing or non-finite values")
    if not np.isfinite(labels).all() or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Training 'Class' labels must be finite binary values 0 and 1")
    return feature_names, features, labels.astype(np.int8)


def select_rows(
    features: np.ndarray,
    labels: np.ndarray,
    n: int | None,
    random_state: int | None,
    replace: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample N rows; forest mode uses replacement, standalone mode does not."""
    if n is None:
        n = len(labels)
    if n < 2:
        raise ValueError("--n must be at least 2")
    if n > len(labels) and not replace:
        raise ValueError(f"--n ({n}) exceeds the {len(labels)} available training rows")

    if n == len(labels) and not replace:
        return features, labels
    indices = np.sort(
        np.random.default_rng(random_state).choice(len(labels), size=n, replace=replace)
    )
    return features[indices], labels[indices]


def tree_node_rows(
    classifier: DecisionTreeClassifier,
    feature_names: list[str],
    tree_id: int | None = None,
) -> list[dict[str, object]]:
    """Return a CSV-ready representation of a fitted classification tree."""
    tree = classifier.tree_
    class_names = [int(value) for value in classifier.classes_]
    if class_names != [0, 1]:
        # A random sample can contain only one class. Such a fitted tree still
        # needs an unambiguous two-class score representation in the CSV.
        if not set(class_names).issubset({0, 1}):
            raise ValueError("Tree classes must be binary labels 0 and 1")

    rows: list[dict[str, object]] = []
    feature_schema = json.dumps(feature_names)
    for node_id in range(tree.node_count):
        left_child = int(tree.children_left[node_id])
        right_child = int(tree.children_right[node_id])
        is_leaf = left_child == right_child
        values = np.asarray(tree.value[node_id][0], dtype=np.float64)
        total = float(values.sum())
        proportions = values / total if total else np.zeros_like(values)
        probabilities = {0: 0.0, 1: 0.0}
        for label, probability in zip(class_names, proportions):
            probabilities[label] = float(probability)
        predicted_class = int(class_names[int(np.argmax(values))])
        feature_index = -1 if is_leaf else int(tree.feature[node_id])

        row = {
            "node_id": node_id,
            "left_child": -1 if is_leaf else left_child,
            "right_child": -1 if is_leaf else right_child,
            "feature_index": feature_index,
            "feature_name": "" if is_leaf else feature_names[feature_index],
            "threshold": "" if is_leaf else repr(float(tree.threshold[node_id])),
            "sample_count": int(tree.n_node_samples[node_id]),
            "impurity": repr(float(tree.impurity[node_id])),
            "predicted_class": predicted_class,
            "probability_0": repr(probabilities[0]),
            "probability_1": repr(probabilities[1]),
            "feature_names_json": feature_schema if node_id == 0 else "",
        }
        if tree_id is not None:
            row = {"tree_id": tree_id, **row}
        rows.append(row)
    return rows


def export_tree(
    classifier: DecisionTreeClassifier,
    feature_names: list[str],
    output_path: Path = TREE_PATH,
) -> None:
    """Write one row per tree node, including the full input feature schema.

    Internal nodes refer to child node IDs and split on ``feature_index`` and
    ``threshold`` (left when feature <= threshold). Leaves have child IDs -1.
    ``probability_0`` and ``probability_1`` are class proportions at the node.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = tree_node_rows(classifier, feature_names)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TREE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    random_state: int | None = None,
    max_features: str | int | float | None = None,
) -> DecisionTreeClassifier:
    """Fit the Gini classifier used by standalone trees and random forests."""
    classifier = DecisionTreeClassifier(
        criterion="gini",
        random_state=random_state,
        max_features=max_features,
    )
    classifier.fit(features, labels)
    return classifier


def output_path_for_mode(mode: str) -> Path:
    """Return the default tree CSV path for the requested use mode."""
    if mode == "standalone":
        return STANDALONE_TREE_PATH
    if mode == "forest":
        return FOREST_TREE_PATH
    raise ValueError("mode must be 'standalone' or 'forest'")


def fit_tree_from_data(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    n: int | None,
    mode: str,
    random_state: int | None = None,
    max_features: str | int | float | None = None,
) -> tuple[DecisionTreeClassifier, int]:
    """Sample and fit a tree according to standalone or forest mode."""
    if mode not in {"standalone", "forest"}:
        raise ValueError("mode must be 'standalone' or 'forest'")
    if features.ndim != 2 or features.shape[1] != len(feature_names):
        raise ValueError("Feature matrix width does not match its feature names")
    if len(features) != len(labels):
        raise ValueError("Feature rows and labels must have the same length")
    sampled_features, sampled_labels = select_rows(
        features,
        labels,
        n,
        random_state,
        replace=(mode == "forest"),
    )
    classifier = fit_classifier(
        sampled_features,
        sampled_labels,
        random_state=random_state,
        max_features=max_features,
    )
    return classifier, len(sampled_labels)


def train(
    n: int | None = None,
    random_state: int | None = None,
    training_path: Path = TRAINING_PATH,
    tree_path: Path | None = None,
    mode: str = "standalone",
) -> tuple[DecisionTreeClassifier, int, float]:
    """Fit and export the Gini tree; return the model, sampled row count and fit time."""
    if mode not in {"standalone", "forest"}:
        raise ValueError("mode must be 'standalone' or 'forest'")
    if tree_path is None:
        tree_path = output_path_for_mode(mode)
    feature_names, features, labels = load_training_data(Path(training_path))

    start = time.perf_counter()
    classifier, rows_used = fit_tree_from_data(
        features,
        labels,
        feature_names,
        n,
        mode,
        random_state=random_state,
    )
    fit_seconds = time.perf_counter() - start
    export_tree(classifier, feature_names, Path(tree_path))
    return classifier, rows_used, fit_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="number of distinct training rows to sample (default: all rows)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="optional seed for reproducible row sampling and split tie-breaking",
    )
    parser.add_argument(
        "--mode",
        choices=("standalone", "forest"),
        default="standalone",
        help="select standalone or forest-related tree generation (default: standalone)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="tree CSV output path (default depends on --mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        classifier, rows_used, fit_seconds = train(
            n=args.n,
            random_state=args.random_state,
            tree_path=args.output,
            mode=args.mode,
        )
    except ValueError as exc:
        argparse.ArgumentParser().error(str(exc))
    print(f"Training rows used: {rows_used}")
    print(f"Random state: {args.random_state if args.random_state is not None else 'unseeded'}")
    output_path = args.output or output_path_for_mode(args.mode)
    print(f"Feature columns: {classifier.n_features_in_}")
    print(f"Tree nodes: {classifier.tree_.node_count}")
    print(f"Fit seconds: {fit_seconds:.6f}")
    print(f"Mode: {args.mode}")
    print(f"Tree CSV: {output_path.resolve()}")


if __name__ == "__main__":
    main()
