"""Manual PCA walkthrough with NumPy and scikit-learn comparisons.

Calculates a small covariance matrix and its eigenpairs explicitly, projects and
reconstructs the supplied toy points, checks NumPy/SVD/scikit-learn agreement,
and measures how one added observation changes the fitted subspace.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from param_config import apply_config_defaults

ROOT = Path(__file__).resolve().parents[1]
TOY = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
ADDED = np.array([[3.0, -2.0]])


def manual_eigenpairs_2x2(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve a real symmetric 2x2 eigenproblem from its entries."""
    a, b = float(covariance[0, 0]), float(covariance[0, 1])
    d = float(covariance[1, 1])
    gap = float(np.hypot(a - d, 2.0 * b))
    values = np.array([(a + d + gap) / 2.0, (a + d - gap) / 2.0])
    theta = 0.5 * np.arctan2(2.0 * b, a - d)
    vectors = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
    return values, vectors


def fit_manual(X: np.ndarray) -> dict:
    """Compute sample PCA using explicit centering, covariance, and projection."""
    mean = X.mean(axis=0)
    centered = X - mean
    covariance = centered.T @ centered / (len(X) - 1)
    values, vectors = manual_eigenpairs_2x2(covariance)
    coordinates = centered @ vectors
    reconstruction = mean + coordinates[:, :1] @ vectors[:, :1].T
    reconstruction_sse = float(np.square(X - reconstruction).sum())
    ratios = values / values.sum() if values.sum() else np.zeros_like(values)
    return {"mean": mean, "covariance": covariance, "eigenvalues": values,
            "eigenvectors_columns": vectors, "explained_variance_ratio": ratios,
            "leading_projection": coordinates[:, :1], "leading_reconstruction": reconstruction,
            "leading_reconstruction_sse": reconstruction_sse}


def as_list(value) -> list:
    return np.asarray(value).tolist()


def walkthrough() -> dict:
    """Run all required small-sample calculations and implementation checks."""
    base = fit_manual(TOY)
    np_values, np_vectors = np.linalg.eigh(base["covariance"])
    np_order = np.argsort(np_values)[::-1]
    np_values, np_vectors = np_values[np_order], np_vectors[:, np_order]

    _, singular_values, right = np.linalg.svd(TOY - base["mean"], full_matrices=False)
    svd_values = singular_values**2 / (len(TOY) - 1)
    sklearn_model = PCA(n_components=2, svd_solver="full").fit(TOY)
    sklearn_values = sklearn_model.explained_variance_
    manual_projector = base["eigenvectors_columns"][:, :1] @ base["eigenvectors_columns"][:, :1].T
    np_projector = np_vectors[:, :1] @ np_vectors[:, :1].T
    sklearn_projector = sklearn_model.components_[:1].T @ sklearn_model.components_[:1]
    projector_symmetry_error = float(np.linalg.norm(manual_projector - manual_projector.T, ord="fro"))
    projector_idempotence_error = float(np.linalg.norm(manual_projector @ manual_projector - manual_projector, ord="fro"))

    augmented = fit_manual(np.vstack([TOY, ADDED]))
    # Keep the same held-out observations while changing only the training sample.
    train_a = fit_manual(TOY[:3])
    train_b = fit_manual(np.vstack([TOY[:3], ADDED]))
    held_out = np.vstack([TOY[3:], ADDED])

    def held_out_error(model: dict) -> float:
        basis = model["eigenvectors_columns"][:, :1]
        centered = held_out - model["mean"]
        restored = model["mean"] + (centered @ basis) @ basis.T
        return float(np.square(held_out - restored).sum())

    return {
        "toy_points": as_list(TOY),
        "manual_pca": {"mean": as_list(base["mean"]),
            "sample_covariance": as_list(base["covariance"]),
            "eigenvalues_descending": as_list(base["eigenvalues"]),
            "eigenvectors_columns": as_list(base["eigenvectors_columns"]),
            "explained_variance_ratio": as_list(base["explained_variance_ratio"]),
            "leading_component_projection": as_list(base["leading_projection"]),
            "leading_component_reconstruction": as_list(base["leading_reconstruction"]),
            "leading_component_reconstruction_sse": base["leading_reconstruction_sse"],
            "leading_projector_symmetry_error": projector_symmetry_error,
            "leading_projector_idempotence_error": projector_idempotence_error,
            "orthogonality_max_abs_error": float(np.max(np.abs(base["eigenvectors_columns"].T @ base["eigenvectors_columns"] - np.eye(2))))},
        "implementation_comparison": {
            "numpy_eigh_eigenvalues_descending": as_list(np_values),
            "numpy_svd_covariance_eigenvalues": as_list(svd_values),
            "sklearn_pca_eigenvalues": as_list(sklearn_values),
            "max_eigenvalue_abs_difference_numpy_eigh": float(np.max(np.abs(base["eigenvalues"] - np_values))),
            "max_eigenvalue_abs_difference_numpy_svd": float(np.max(np.abs(base["eigenvalues"] - svd_values))),
            "max_eigenvalue_abs_difference_sklearn": float(np.max(np.abs(base["eigenvalues"] - sklearn_values))),
            "leading_subspace_projector_frobenius_difference_numpy": float(np.linalg.norm(manual_projector - np_projector, ord="fro")),
            "leading_subspace_projector_frobenius_difference_sklearn": float(np.linalg.norm(manual_projector - sklearn_projector, ord="fro")),
            "singular_vectors_right_transpose": as_list(right)},
        "added_observation": {"point": as_list(ADDED[0]), "new_mean": as_list(augmented["mean"]),
            "new_sample_covariance": as_list(augmented["covariance"]),
            "new_eigenvalues_descending": as_list(augmented["eigenvalues"]),
            "leading_subspace_projector_frobenius_change": float(np.linalg.norm(
                manual_projector - augmented["eigenvectors_columns"][:, :1] @ augmented["eigenvectors_columns"][:, :1].T, ord="fro"))},
        "two_training_sample_comparison": {"training_sample_a": as_list(TOY[:3]),
            "training_sample_b": as_list(np.vstack([TOY[:3], ADDED])),
            "held_out_points_shared": as_list(held_out),
            "sample_a_explained_variance_ratio_pc1": float(train_a["explained_variance_ratio"][0]),
            "sample_b_explained_variance_ratio_pc1": float(train_b["explained_variance_ratio"][0]),
            "leading_subspace_projector_frobenius_difference": float(np.linalg.norm(
                train_a["eigenvectors_columns"][:, :1] @ train_a["eigenvectors_columns"][:, :1].T -
                train_b["eigenvectors_columns"][:, :1] @ train_b["eigenvectors_columns"][:, :1].T, ord="fro")),
            "held_out_reconstruction_sse_sample_a": held_out_error(train_a),
            "held_out_reconstruction_sse_sample_b": held_out_error(train_b)}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=ROOT / "figures" / "pca_numpy_walkthrough.json",
        help="JSON file for the calculation results")
    apply_config_defaults(parser, "pca_numpy")
    args = parser.parse_args()
    result = walkthrough()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Walkthrough results saved to {args.output}")


if __name__ == "__main__":
    main()
