VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(PYTHON) -m pip

include config.mk

.PHONY: setup install clean knn standalone-tree random-forest gradient-boosted-forest

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(MAKE) install

install:
	@test -x "$(PYTHON)" || (echo "Virtual environment not found; run 'make setup' first." && exit 1)
	$(PIP) install numpy pandas scipy scikit-learn matplotlib

knn:
	$(PYTHON) KNN/knn.py --config-count $(KNN_CONFIG_COUNT) --results-path $(KNN_RESULTS_PATH) --figure-path $(KNN_FIGURE_PATH) $(foreach i,$(shell seq 1 $(KNN_CONFIG_COUNT)),--config-line '$(KNN_CONFIG_$(i))')

standalone-tree:
	$(PYTHON) Decision_tree/experiment_wrapper.py --model standalone-tree --config-count $(STANDALONE_TREE_CONFIG_COUNT) --output-name $(STANDALONE_TREE_GRAPH_NAME) --training $(EXPERIMENT_TRAINING_CSV) --testing $(EXPERIMENT_TESTING_CSV) --results-dir $(EXPERIMENT_RESULTS_DIR) --figures-dir $(EXPERIMENT_FIGURES_DIR) $(foreach i,$(shell seq 1 $(STANDALONE_TREE_CONFIG_COUNT)),--config-line '$(STANDALONE_TREE_CONFIG_$(i))')

random-forest:
	$(PYTHON) Decision_tree/experiment_wrapper.py --model random-forest --config-count $(RANDOM_FOREST_CONFIG_COUNT) --output-name $(RANDOM_FOREST_GRAPH_NAME) --training $(EXPERIMENT_TRAINING_CSV) --testing $(EXPERIMENT_TESTING_CSV) --results-dir $(EXPERIMENT_RESULTS_DIR) --figures-dir $(EXPERIMENT_FIGURES_DIR) $(foreach i,$(shell seq 1 $(RANDOM_FOREST_CONFIG_COUNT)),--config-line '$(RANDOM_FOREST_CONFIG_$(i))')

gradient-boosted-forest:
	$(PYTHON) Decision_tree/experiment_wrapper.py --model gradient-boosted-forest --config-count $(GRADIENT_BOOSTED_FOREST_CONFIG_COUNT) --output-name $(GRADIENT_BOOSTED_FOREST_GRAPH_NAME) --training $(EXPERIMENT_TRAINING_CSV) --testing $(EXPERIMENT_TESTING_CSV) --results-dir $(EXPERIMENT_RESULTS_DIR) --figures-dir $(EXPERIMENT_FIGURES_DIR) $(foreach i,$(shell seq 1 $(GRADIENT_BOOSTED_FOREST_CONFIG_COUNT)),--config-line '$(GRADIENT_BOOSTED_FOREST_CONFIG_$(i))')

clean:
	rm -rf $(VENV)
