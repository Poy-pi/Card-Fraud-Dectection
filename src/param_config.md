# Shared Parameter Configuration

`src/param_config.py` loads script defaults from the repository-root `param.config`. It converts values to each `argparse` action's type, validates choices, resolves configured paths relative to the repository, and applies them as parser defaults. Explicit CLI arguments take precedence.

The wrapper uses `read_config_section()` for settings that it passes to a selected script. `resolve_project_path()` resolves relative paths from the repository root. `apply_config_defaults()` maps each setting to an argument destination and reports unknown or invalid keys as parser errors. Boolean settings support regular store-true/store-false actions and `argparse.BooleanOptionalAction`, which enables paired flags such as `--select-depth` and `--no-select-depth`.

The module is imported by runnable scripts and has no standalone command. To change a script's persistent defaults, edit the matching section and comments in root `param.config`; to override a value for one run, use its CLI option.
