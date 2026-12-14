# Run the first N named config lines for each model. Add or edit numbered
# config lines below, then set the corresponding CONFIG_COUNT.

# KNN runs directly and makes its own multi-config graph.
KNN_CONFIG_COUNT ?= 2
KNN_CONFIG_1 ?= name=knn_default;neighbours=1,3,5,11,21;groups=8;steps=10;max_training_rows=25000;random_seed=42;query_batch_size=256
KNN_CONFIG_2 ?= name=knn_smaller_sample;neighbours=1,3,5,11,21;groups=8;steps=10;max_training_rows=10000;random_seed=42;query_batch_size=256
KNN_CONFIG_3 ?= name=knn_more_clusters;neighbours=1,3,5,11,21;groups=12;steps=10;max_training_rows=25000;random_seed=42;query_batch_size=256
KNN_RESULTS_PATH ?= KNN/results.csv
KNN_FIGURE_PATH ?= figures/knn.pdf

# Standalone tree configs: rows is the training sample size.
STANDALONE_TREE_CONFIG_COUNT ?= 3
STANDALONE_TREE_CONFIG_1 ?= name=tree_2000;rows=2000;random_state=42
STANDALONE_TREE_CONFIG_2 ?= name=tree_10000;rows=10000;random_state=42
STANDALONE_TREE_CONFIG_3 ?= name=tree_25000;rows=25000;random_state=42

# Random forest configs: n is tree count and m is bootstrap draws per tree.
RANDOM_FOREST_CONFIG_COUNT ?= 3
RANDOM_FOREST_CONFIG_1 ?= name=rf_5x5000;n=5;m=5000;random_state=42
RANDOM_FOREST_CONFIG_2 ?= name=rf_10x10000;n=10;m=10000;random_state=42
RANDOM_FOREST_CONFIG_3 ?= name=rf_25x10000;n=25;m=10000;random_state=42

# Gradient-boosted forest configs: n is stage count; m is rows per stage.
GRADIENT_BOOSTED_FOREST_CONFIG_COUNT ?= 3
GRADIENT_BOOSTED_FOREST_CONFIG_1 ?= name=gb_5x5000_lr0.1_d2;n=5;m=5000;random_state=42;learning_rate=0.1;max_depth=2
GRADIENT_BOOSTED_FOREST_CONFIG_2 ?= name=gb_10x10000_lr0.1_d3;n=10;m=10000;random_state=42;learning_rate=0.1;max_depth=3
GRADIENT_BOOSTED_FOREST_CONFIG_3 ?= name=gb_25x10000_lr0.05_d3;n=25;m=10000;random_state=42;learning_rate=0.05;max_depth=3

# Shared input and output locations for experiment sweeps.
EXPERIMENT_TRAINING_CSV ?= archive/training.csv
EXPERIMENT_TESTING_CSV ?= archive/testing.csv
EXPERIMENT_RESULTS_DIR ?= Decision_tree/experiment_results
EXPERIMENT_FIGURES_DIR ?= figures
STANDALONE_TREE_GRAPH_NAME ?= standalone_tree_sweep
RANDOM_FOREST_GRAPH_NAME ?= random_forest_sweep
GRADIENT_BOOSTED_FOREST_GRAPH_NAME ?= gradient_boosted_forest_sweep
