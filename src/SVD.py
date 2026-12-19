"""Small-matrix singular value decomposition and rank-truncation walkthrough.

Uses NumPy's SVD solver to expose the factors, verify reconstruction and
orthogonality, and measure the approximation made by retaining a chosen rank.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from param_config import apply_config_defaults

ROOT = Path(__file__).resolve().parents[1]
MATRIX = np.array([[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]])


def calculate(rank: int) -> dict:
    """Return full and truncated SVD calculations for the fixed toy matrix."""
    u, singular_values, vt = np.linalg.svd(MATRIX, full_matrices=False)
    reconstructed = u @ np.diag(singular_values) @ vt
    truncated = u[:, :rank] @ np.diag(singular_values[:rank]) @ vt[:rank, :]
    total_energy = float(np.square(singular_values).sum())
    retained_energy = float(np.square(singular_values[:rank]).sum())
    return {
        "matrix": MATRIX.tolist(),
        "matrix_shape": list(MATRIX.shape),
        "rank_retained": rank,
        "U": u.tolist(),
        "singular_values": singular_values.tolist(),
        "V_transpose": vt.tolist(),
        "full_reconstruction": reconstructed.tolist(),
        "full_reconstruction_frobenius_error": float(np.linalg.norm(MATRIX - reconstructed, ord="fro")),
        "U_column_orthogonality_error": float(np.linalg.norm(u.T @ u - np.eye(u.shape[1]), ord="fro")),
        "V_row_orthogonality_error": float(np.linalg.norm(vt @ vt.T - np.eye(vt.shape[0]), ord="fro")),
        "rank_truncated_reconstruction": truncated.tolist(),
        "rank_truncated_frobenius_error": float(np.linalg.norm(MATRIX - truncated, ord="fro")),
        "discarded_squared_singular_value_sum": float(total_energy - retained_energy),
        "retained_squared_singular_value_fraction": retained_energy / total_energy if total_energy else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=1,
                        help="number of leading singular values to retain (default: 1)")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "figures" / "svd_walkthrough.json",
                        help="JSON output path")
    apply_config_defaults(parser, "svd")
    args = parser.parse_args()
    maximum_rank = min(MATRIX.shape)
    if not 1 <= args.rank <= maximum_rank:
        parser.error(f"--rank must be between 1 and {maximum_rank}")
    result = calculate(args.rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"SVD walkthrough saved to {args.output}")


if __name__ == "__main__":
    main()
