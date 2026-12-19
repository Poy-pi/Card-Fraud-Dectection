# Schematic: `Decision_tree/decision_tree.py`

## Purpose

Lowercase executable alias for the reusable `Decision_tree.py` program. It imports and calls that module's `main`; model fitting and artifact generation remain in the canonical script.

## Flow

```mermaid
flowchart TD
    A[execute lowercase alias] --> B[import Decision_tree.Decision_tree.main]
    B --> C[parse arguments and infer input matrix]
    C --> D[fit tree and write model artifacts]
```

## Inputs and outputs

Accepts the same CLI as `Decision_tree.py`: input/test CSVs, target, task, depth and selection toggles (`--select-depth`/`--no-select-depth`), criterion, leaf size, feature subset, class weighting, seed, and output directory. It produces exactly the canonical program's pickle, JSON structure, and report. It performs no independent fitting.

## How to run and modify parameters

**Run:** `python Decision_tree/decision_tree.py [same options as Decision_tree/Decision_tree.py]` or append `--help` for the full argument list.

**Modify:** Pass CLI overrides through this alias; persistent defaults come from `[decision_tree]` in `param.config`. The alias forwards execution to the canonical runner.

Runtime defaults load from root `param.config` section `[decision_tree]`; command-line values override them. Edit that section to change persistent defaults.
