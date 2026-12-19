# Dataset and prepared splits

## Source and schema

The source is the ULB Machine Learning Group **Credit Card Fraud Detection** dataset ([Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)), stored locally as `archive/creditcard.csv`. It has 284,807 transactions and 31 columns: `Time`, `V1`–`V28`, `Amount`, and `Class`. `Class=1` marks fraud and `Class=0` marks legitimate transactions. `Time` is elapsed time in the release, not a wall-clock timestamp. `V1`–`V28` are already upstream PCA features; their original meanings and upstream fit details are unavailable.

The local source has 492 frauds and 284,315 legitimate transactions. It has no missing values and 1,081 exact duplicate rows; duplicates are retained. The data spans `Time=0` through `Time=172,792`, approximately two days, limiting temporal generalization.

## Prepared training and testing data

The workspace includes `archive/training.csv` and `archive/testing.csv`, prepared as a chronological 70/30 split. Equal timestamps were kept together at the split boundary. The preprocessing scripts were removed per project direction; the source file, prepared CSVs, fitted transformation archive, and preprocessing report remain available. The raw CSV was not modified.

| Split | Rows | Legitimate | Fraud | Fraud prevalence |
| --- | ---: | ---: | ---: | ---: |
| Training | 199,364 | 198,980 | 384 | 0.1926% |
| Testing | 85,443 | 85,335 | 108 | 0.1264% |

The recorded transformation excludes `Time` and `Class` from the PCA inputs, standardizes the 29 numeric features using training-only statistics, applies SVD denoising retaining 0.95 energy (rank 27; measured energy 0.973374), then fits a 27-component PCA on training rows. Test rows are transformed with those training-fitted values. Output files retain `source_row`, `Time`, and `Class` alongside `PC1`–`PC27`. This is an additional PCA over features that were already PCA-transformed upstream; it does not recover original transaction features.

The transformation metadata is retained as `archive/preprocessing_report.json` and `archive/preprocessing_model.npz`. The mathematical walkthroughs are `src/PCA_numpy.py` and `src/SVD.py`; neither reads or alters the transaction CSVs.

## Limitations

The latest test period contains only 108 fraud examples and covers a later portion of a short two-day sample. The shift in fraud prevalence across the chronological split and the unknown upstream feature provenance limit generalization claims. These are educational benchmark results, not an estimate of production performance.
