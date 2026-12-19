# Schematic: `src/param_config.py`

## Purpose

Reads the repository-root `param.config` file and converts each runnable script's section into typed `argparse` defaults. Explicit command-line values override those defaults.

## Flow

```mermaid
flowchart TD
    A[script creates its argument parser] --> B[apply_config_defaults with section name]
    C[param.config section] --> D[read string values]
    D --> E[match keys to parser destinations]
    E --> F[convert paths, numbers, booleans, and choices]
    F --> G[set parser defaults]
    G --> H[parse command-line arguments; CLI values take precedence]
```

## Inputs and outputs

Input is the root `param.config` file and a section name supplied by the importing script. `read_config_section` returns strings for the interactive wrapper; `resolve_project_path` resolves relative paths from the repository root; `apply_config_defaults` sets validated typed parser defaults, including true/false values for `argparse.BooleanOptionalAction` flags such as `--select-depth`/`--no-select-depth`. The module has no command-line interface and writes no files.

## How to run and modify parameters

**Run:** Imported by scripts; it is not a standalone runner.

**Arguments:** `apply_config_defaults(parser, section)` takes an existing `argparse.ArgumentParser` and a matching config section name.

**Modify:** Change script defaults and explanatory comments in root `param.config`. Add a config key only when its name matches an argument parser destination. Keep CLI arguments available as per-run overrides.
