"""Run direct NumPy/library comparisons and fit train-only dataset PCA.

The ``knn`` mode compares matched NumPy and scikit-learn neighbor scores on
shared sampled groups. ``stump`` compares the enumerated toy-data Gini stump
with a depth-one scikit-learn tree. ``pca`` creates chronological train,
validation, and test files after fitting scaling and PCA on training rows only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_utils import (  # noqa: E402
    knn_scores, load_labeled_csv, score_metrics, select_f1_threshold,
    stump_candidates, threshold_metrics, validation_indices,
)
from param_config import apply_config_defaults  # noqa: E402


TOY_X = np.array([[0., 0.], [1., 0.], [0., 1.], [3., 3.], [4., 3.]])
TOY_Y = np.array([0, 0, 0, 1, 1], dtype=np.int8)


def compare_knn(args: argparse.Namespace) -> dict:
    """Compare exact score arrays using identical preprocessing and row groups."""
    frame, X, y, names = load_labeled_csv(args.input, args.target)
    _, Xt, yt, test_names = load_labeled_csv(args.test, args.target)
    if names != test_names:
        raise ValueError("training and test feature schemas differ")
    if not np.isin(y, [0, 1]).all() or not np.isin(yt, [0, 1]).all():
        raise ValueError("KNN comparison requires binary 0/1 labels")
    fit_ids, val_ids, split_method = validation_indices(
        frame, y, args.validation_fraction, args.seed)
    Xfit, Xval, yfit, yval = X[fit_ids], X[val_ids], y[fit_ids], y[val_ids]
    if args.scale == "standard":
        scaler = StandardScaler().fit(Xfit)
        Xfit, Xval, Xt = scaler.transform(Xfit), scaler.transform(Xval), scaler.transform(Xt)
    group_size = min(args.group_size, len(Xfit))
    if args.k > group_size:
        raise ValueError(f"K ({args.k}) exceeds reference group size ({group_size})")
    p = {"euclidean": 2., "manhattan": 1., "minkowski": args.p}[args.mode_distance]
    rng = np.random.default_rng(args.seed)
    groups = [rng.choice(len(Xfit), size=group_size, replace=False)
              for _ in range(args.rounds)]

    def library_scores(query: np.ndarray, reference: np.ndarray,
                       labels: np.ndarray) -> np.ndarray:
        metric = "minkowski" if args.mode_distance == "minkowski" else args.mode_distance
        distances = pairwise_distances(
            query, reference, metric=metric,
            **({"p": p} if args.mode_distance == "minkowski" else {}))
        row_ids = np.arange(len(reference))
        order = np.lexsort((np.broadcast_to(row_ids, distances.shape), distances), axis=1)[:, :args.k]
        nearest_d = np.take_along_axis(distances, order, axis=1)
        nearest_y = labels[order]
        if args.weights == "uniform":
            return nearest_y.mean(axis=1)
        weights = 1. / (nearest_d + np.finfo(float).eps)
        return (weights * nearest_y).sum(axis=1) / weights.sum(axis=1)

    def paired(query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        numpy_runs, library_runs = [], []
        for ids in groups:
            numpy_runs.append(knn_scores(Xfit[ids], yfit[ids].astype(np.int8), query,
                (args.k,), p=p, weights=args.weights, epsilon=np.finfo(float).eps)[args.k])
            library_runs.append(library_scores(query, Xfit[ids], yfit[ids]))
        return np.mean(numpy_runs, axis=0), np.mean(library_runs, axis=0)

    validation_numpy, validation_library = paired(Xval)
    test_numpy, test_library = paired(Xt)
    difference = np.abs(test_numpy - test_library)
    report = {
        "comparison": "NumPy versus scikit-learn pairwise-distance KNN",
        "input": str(args.input.resolve()), "test_input": str(args.test.resolve()),
        "feature_names": names, "split_method": split_method,
        "validation_rows": len(yval), "test_rows": len(yt),
        "settings": {"k": args.k, "group_size": group_size, "rounds": args.rounds,
            "mode": args.mode_distance, "minkowski_p": p, "weights": args.weights,
            "scaling": args.scale, "seed": args.seed,
            "tie_rule": "distance, then original row within each reference group"},
        "validation": {"numpy_average_precision": score_metrics(yval, validation_numpy)["average_precision"],
            "library_average_precision": score_metrics(yval, validation_library)["average_precision"],
            "max_absolute_score_difference": float(np.max(np.abs(validation_numpy-validation_library)))},
        "test": {"numpy_average_precision": score_metrics(yt, test_numpy)["average_precision"],
            "library_average_precision": score_metrics(yt, test_library)["average_precision"],
            "max_absolute_score_difference": float(difference.max()),
            "mean_absolute_score_difference": float(difference.mean()),
            "identical_scores": bool(np.array_equal(test_numpy, test_library))},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "knn_implementation_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({"numpy_score": test_numpy, "library_score": test_library,
        "absolute_difference": difference, "Class": yt}).to_csv(
            args.output_dir / "knn_score_comparison.csv", index=False)
    return report


def compare_stump(args: argparse.Namespace) -> dict:
    """Compare every toy midpoint candidate with a library depth-one tree."""
    candidates = stump_candidates(TOY_X, TOY_Y, "gini")
    best_gain = max(row["gain"] for row in candidates)
    best = [row for row in candidates if np.isclose(row["gain"], best_gain, rtol=0, atol=1e-12)]
    model = DecisionTreeClassifier(max_depth=1, criterion="gini", random_state=args.seed)
    model.fit(TOY_X, TOY_Y)
    tree = model.tree_
    feature = int(tree.feature[0])
    threshold = float(tree.threshold[0])
    left = TOY_X[:, feature] <= threshold
    lib_gain = float(tree.impurity[0] - (
        left.mean() * tree.impurity[tree.children_left[0]] +
        (~left).mean() * tree.impurity[tree.children_right[0]]))
    equivalent = any(row["feature"] == feature and
        np.array_equal(TOY_X[:, feature] <= row["threshold"], left) for row in best)
    report = {"comparison": "NumPy enumerated stump versus scikit-learn depth-one tree",
        "toy_points": [{"x1": float(x[0]), "x2": float(x[1]), "Class": int(y)}
                       for x, y in zip(TOY_X, TOY_Y)],
        "criterion": "gini", "numpy_candidates": candidates,
        "numpy_best_splits": best,
        "library_split": {"feature_index": feature, "feature_name": f"x{feature+1}",
            "threshold": threshold, "gini_gain": lib_gain},
        "same_partition_as_numpy_best": equivalent,
        "gain_absolute_difference": float(abs(best_gain-lib_gain)),
        "seed": args.seed}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "stump_implementation_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def split_chronologically(frame: pd.DataFrame, train_fraction: float,
                          validation_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sorted rows, moving boundaries forward so equal times stay together."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction+validation_fraction >= 1:
        raise ValueError("train and validation fractions must be positive and sum to less than 1")
    if "Time" not in frame:
        raise ValueError("raw PCA workflow requires a Time column for chronological splitting")
    times = pd.to_numeric(frame["Time"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("Time values must be finite")
    order = np.argsort(times, kind="stable")
    first = int(train_fraction * len(order))
    second = int((train_fraction+validation_fraction) * len(order))
    while 0 < first < len(order) and times[order[first]] == times[order[first-1]]:
        first += 1
    while first < second < len(order) and times[order[second]] == times[order[second-1]]:
        second += 1
    ids = order[:first], order[first:second], order[second:]
    if any(len(part) == 0 for part in ids):
        raise ValueError("chronological boundaries produced an empty split")
    return ids


def fit_dataset_pca(args: argparse.Namespace) -> dict:
    """Fit scaler/PCA on chronological training rows and transform all splits."""
    frame = pd.read_csv(args.raw_source)
    if frame.empty or "Class" not in frame or "Time" not in frame:
        raise ValueError("raw dataset must contain rows and Time and Class columns")
    y = pd.to_numeric(frame["Class"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Class values must be finite binary labels")
    excluded = {"Class", "Time", "source_row"}
    names = [name for name in frame.columns if name not in excluded]
    X = frame[names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("PCA features must be finite; handle missing values before this workflow")
    train_ids, val_ids, test_ids = split_chronologically(
        frame, args.train_fraction, args.validation_fraction)
    maximum = min(len(train_ids), X.shape[1])
    if not 1 <= args.components <= maximum:
        raise ValueError(f"--components must be between 1 and {maximum}")
    raw_train_X, raw_val_X, raw_test_X = X[train_ids], X[val_ids], X[test_ids]
    standard_scaler = StandardScaler().fit(raw_train_X)
    scaled_train_X = standard_scaler.transform(raw_train_X)
    scaled_val_X = standard_scaler.transform(raw_val_X)
    scaled_test_X = standard_scaler.transform(raw_test_X)
    pca_train_X = scaled_train_X if args.scale == "standard" else raw_train_X
    pca_val_X = scaled_val_X if args.scale == "standard" else raw_val_X
    pca_test_X = scaled_test_X if args.scale == "standard" else raw_test_X
    pca = PCA(n_components=args.components, svd_solver="full").fit(pca_train_X)
    transformed = [pca.transform(part) for part in (pca_train_X, pca_val_X, pca_test_X)]

    group_size = min(args.group_size, len(train_ids))
    if args.k > group_size:
        raise ValueError(f"K ({args.k}) exceeds reference group size ({group_size})")
    rng = np.random.default_rng(args.seed)
    reference_groups = [rng.choice(len(train_ids), size=group_size, replace=False)
                        for _ in range(args.rounds)]
    distance_p = {"euclidean": 2.0, "manhattan": 1.0,
                  "minkowski": args.p}[args.mode_distance]

    def sampled_scores(train_features: np.ndarray, query_features: np.ndarray) -> np.ndarray:
        """Score queries over shared sampled training groups with stable tie handling."""
        total = np.zeros(len(query_features), dtype=float)
        metric = "minkowski" if args.mode_distance == "minkowski" else args.mode_distance
        metric_options = {"p": distance_p} if args.mode_distance == "minkowski" else {}
        for group in reference_groups:
            reference = train_features[group]
            labels = y[train_ids[group]].astype(np.int8)
            group_scores = np.empty(len(query_features), dtype=float)
            reference_order = np.arange(len(group))
            for start in range(0, len(query_features), 1024):
                stop = min(start + 1024, len(query_features))
                distances = pairwise_distances(query_features[start:stop], reference,
                    metric=metric, **metric_options)
                order = np.lexsort((np.broadcast_to(reference_order, distances.shape), distances), axis=1)[:, :args.k]
                nearest_distances = np.take_along_axis(distances, order, axis=1)
                nearest_labels = labels[order]
                if args.weights == "uniform":
                    scores = nearest_labels.mean(axis=1)
                else:
                    weights = 1.0 / (nearest_distances + np.finfo(float).eps)
                    scores = (weights * nearest_labels).sum(axis=1) / weights.sum(axis=1)
                group_scores[start:stop] = scores
            total += group_scores
        return total / len(reference_groups)

    representations = {
        "raw_unscaled": (raw_train_X, raw_val_X, raw_test_X),
        "raw_standard_scaled": (scaled_train_X, scaled_val_X, scaled_test_X),
        "pca_projected": (transformed[0], transformed[1], transformed[2]),
    }
    knn_results = {}
    for name, (fit_features, validation_features, test_features) in representations.items():
        scoring_started = time.perf_counter()
        validation_scores = sampled_scores(fit_features, validation_features)
        test_scores = sampled_scores(fit_features, test_features)
        scoring_seconds = time.perf_counter() - scoring_started
        threshold_selection = select_f1_threshold(y[val_ids].astype(int), validation_scores)
        threshold = threshold_selection["threshold"]
        validation_metrics = score_metrics(y[val_ids], validation_scores)
        validation_metrics.update(threshold_metrics(y[val_ids], validation_scores, threshold))
        test_metrics = score_metrics(y[test_ids], test_scores)
        test_metrics.update(threshold_metrics(y[test_ids], test_scores, threshold))
        knn_results[name] = {"validation_metrics": validation_metrics,
            "threshold_selection": threshold_selection, "test_metrics": test_metrics,
            "scoring_seconds": scoring_seconds,
            "validation_scores": validation_scores, "test_scores": test_scores}
    reference_count = min(5000, len(train_ids))
    geometry_k = min(5, reference_count)
    reference_rows = train_ids[:reference_count]

    def nearest_rows(reference: np.ndarray, query: np.ndarray) -> list[int]:
        distances = np.linalg.norm(reference - query, axis=1)
        order = np.argsort(distances, kind="stable")[:geometry_k]
        return [int(value) for value in reference_rows[order]]

    raw_neighbors = nearest_rows(X[reference_rows], X[val_ids[0]])
    scaled_neighbors = nearest_rows(scaled_train_X[:reference_count], scaled_val_X[0])
    projected_neighbors = nearest_rows(transformed[0][:reference_count], transformed[1][0])
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    split_ids = (train_ids, val_ids, test_ids)
    files = {}
    for name, ids, values in zip(("training", "validation", "testing"), split_ids, transformed):
        result = pd.DataFrame(values, columns=[f"PC{i+1}" for i in range(args.components)])
        result["Class"] = y[ids].astype(int)
        if "Time" in frame:
            result["Time"] = frame.iloc[ids]["Time"].to_numpy()
        result.to_csv(output / f"{name}.csv", index=False)
        files[name] = {"path": str((output / f"{name}.csv").resolve()), "rows": len(ids),
            "fraud_rows": int(y[ids].sum())}
    score_frames = []
    # Store per-row held-out scores so the three preprocessing choices can be
    # inspected directly, not only through their aggregate metrics.
    for split_name, ids, label_values, score_key in (("validation", val_ids, y[val_ids], "validation_scores"),
                                                      ("testing", test_ids, y[test_ids], "test_scores")):
        score_frame = pd.DataFrame({"split": split_name, "row_index": ids,
                                    "Class": label_values.astype(int)})
        for name in representations:
            result = knn_results[name]
            scores = result[score_key]
            threshold = result["threshold_selection"]["threshold"]
            score_frame[f"{name}_score"] = scores
            score_frame[f"{name}_prediction"] = (scores >= threshold).astype(int)
        score_frames.append(score_frame)
    score_csv = output / "knn_preprocessing_scores.csv"
    pd.concat(score_frames[-2:], ignore_index=True).to_csv(score_csv, index=False)
    for result in knn_results.values():
        result.pop("validation_scores", None)
        result.pop("test_scores", None)
    report = {"workflow": "chronological train-only PCA preprocessing",
        "source": str(args.raw_source.resolve()), "feature_names": names,
        "split_fractions_requested": {"training": args.train_fraction,
            "validation": args.validation_fraction,
            "testing": 1-args.train_fraction-args.validation_fraction},
        "split_rows": files, "preprocessing_fit_rows": len(train_ids),
        "scaling": args.scale, "components": args.components,
        "explained_variance": pca.explained_variance_.tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "knn_performance_comparison": {"method": "same chronological split, sampled reference groups, K, distance, weights, and validation-selected F1 threshold for each feature representation",
            "settings": {"k": args.k, "group_size": group_size, "rounds": args.rounds,
                "distance": args.mode_distance, "minkowski_p": distance_p,
                "weights": args.weights, "seed": args.seed,
                "pca_input_scaling": args.scale,
                "threshold_selection": "maximum validation F1; ties choose higher threshold"},
            "representations": knn_results,
            "score_csv": str(score_csv.resolve())},
        "neighbor_geometry_example": {"validation_row": int(val_ids[0]),
            "reference_training_rows": reference_count, "k": geometry_k,
            "tie_rule": "distance, then training-reference order",
            "unscaled_neighbor_rows": raw_neighbors,
            "scaled_neighbor_rows": scaled_neighbors,
            "pca_neighbor_rows": projected_neighbors,
            "scaling_changed_neighbor_order": raw_neighbors != scaled_neighbors,
            "projection_changed_neighbor_order": scaled_neighbors != projected_neighbors},
        "outputs": files}
    (output / "pca_preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("knn", "stump", "pca"), required=True)
    parser.add_argument("--input", type=Path, default=ROOT / "archive" / "training.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "archive" / "testing.csv")
    parser.add_argument("--raw-source", type=Path, default=ROOT / "archive" / "creditcard.csv")
    parser.add_argument("--target", default="Class")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures" / "comparisons")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("-g", "--group-size", type=int, default=1000)
    parser.add_argument("-r", "--rounds", type=int, default=5)
    parser.add_argument("--mode-distance", choices=("euclidean", "manhattan", "minkowski"), default="euclidean")
    parser.add_argument("--p", type=float, default=3.0)
    parser.add_argument("--weights", choices=("uniform", "distance"), default="uniform")
    parser.add_argument("--scale", choices=("standard", "none"), default="standard")
    parser.add_argument("--validation-fraction", type=float, default=.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--components", type=int, default=10)
    parser.add_argument("--train-fraction", type=float, default=.70)
    parser.add_argument("--pca-validation-fraction", type=float, default=.15)
    apply_config_defaults(parser, "implementation_comparisons")
    args = parser.parse_args()
    if args.k < 1 or args.group_size < 1 or args.rounds < 1:
        parser.error("K, group size, and rounds must be positive")
    if not np.isfinite(args.p) or args.p < 1:
        parser.error("--p must be finite and at least 1")
    if args.mode == "knn":
        result = compare_knn(args)
    elif args.mode == "stump":
        result = compare_stump(args)
    else:
        args.validation_fraction = args.pca_validation_fraction
        result = fit_dataset_pca(args)
    if args.mode == "pca":
        comparison = result.get("knn_performance_comparison", {})
        print("KNN preprocessing performance (thresholds selected on validation data):")
        for name, values in comparison.get("representations", {}).items():
            validation = values["validation_metrics"]
            test = values["test_metrics"]
            print(f"  {name}: validation AP={validation['average_precision']:.6f}; "
                  f"test AP={test['average_precision']:.6f}; ROC-AUC={test['roc_auc']:.6f}; "
                  f"F1={test['f1']:.6f}; TP/FP/TN/FN="
                  f"{test['TP']}/{test['FP']}/{test['TN']}/{test['FN']}; "
                  f"scoring seconds={values['scoring_seconds']:.2f}")
        print(f"Per-row validation/test scores: {comparison.get('score_csv')}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
