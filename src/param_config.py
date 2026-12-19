"""Load shared project defaults from the root ``param.config`` file."""
from __future__ import annotations

import argparse
import configparser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "param.config"


def read_config_section(section: str) -> dict[str, str]:
    """Return a section as strings for callers that build scenario commands."""
    config = configparser.ConfigParser(interpolation=None)
    loaded = config.read(CONFIG_FILE, encoding="utf-8")
    if not loaded:
        raise FileNotFoundError(f"parameter file not found: {CONFIG_FILE}")
    if not config.has_section(section):
        raise ValueError(f"section [{section}] is missing from {CONFIG_FILE}")
    return dict(config.items(section))


def resolve_project_path(value: str | Path) -> Path:
    """Resolve relative config paths from the project root, not the shell cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _convert_value(action: argparse.Action, raw: str, key: str):
    if raw == "" and action.default is None:
        return None
    if isinstance(action, argparse.BooleanOptionalAction):
        lowered = raw.strip().lower()
        if lowered not in {"true", "false", "yes", "no", "1", "0", "on", "off"}:
            raise ValueError(f"{key} must be a boolean (true/false)")
        return lowered in {"true", "yes", "1", "on"}
    if isinstance(action, argparse._StoreTrueAction):
        lowered = raw.strip().lower()
        if lowered not in {"true", "false", "yes", "no", "1", "0", "on", "off"}:
            raise ValueError(f"{key} must be a boolean (true/false)")
        return lowered in {"true", "yes", "1", "on"}
    if isinstance(action, argparse._StoreFalseAction):
        lowered = raw.strip().lower()
        if lowered not in {"true", "false", "yes", "no", "1", "0", "on", "off"}:
            raise ValueError(f"{key} must be a boolean (true/false)")
        return lowered not in {"true", "yes", "1", "on"}
    value = action.type(raw) if action.type is not None else raw
    if action.type is Path:
        value = resolve_project_path(value)
    if action.choices is not None and value not in action.choices:
        allowed = ", ".join(map(str, action.choices))
        raise ValueError(f"{key} must be one of: {allowed}")
    return value


def apply_config_defaults(parser: argparse.ArgumentParser, section: str) -> None:
    """Apply one config section as parser defaults; CLI values override them."""
    try:
        values = read_config_section(section)
        actions = {action.dest: action for action in parser._actions
                   if action.dest not in {argparse.SUPPRESS, "help"}}
        unknown = sorted(set(values) - set(actions))
        if unknown:
            raise ValueError(f"unknown setting(s) in [{section}]: {', '.join(unknown)}")
        converted = {key: _convert_value(actions[key], raw, key)
                     for key, raw in values.items()}
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"invalid parameter config: {exc}")
    parser.set_defaults(**converted)
