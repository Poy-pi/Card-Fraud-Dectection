# SVD walkthrough

`SVD.py` presents a fixed small matrix and uses NumPy's singular value decomposition to expose `A = U Σ Vᵀ`. It checks reconstruction and orthogonality, then forms a rank-truncated approximation and reports its Frobenius error and retained squared-singular-value fraction. This is a mathematical walkthrough; it does not read or rewrite the transaction CSVs.

Run it with:

```bash
.venv/bin/python src/SVD.py
.venv/bin/python src/SVD.py --rank 2 --output figures/svd_full_rank.json
```

Options: `--rank` chooses the retained rank (default 1; valid range 1–2); `--output` selects the JSON path (default `figures/svd_walkthrough.json`).
