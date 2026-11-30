"""Load SmartRoute configuration from YAML."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from smartroute.config.schemas import SmartRouteConfig
from smartroute.exceptions import ConfigurationError


def load_config(path: str | Path) -> SmartRouteConfig:
    """Read and validate a YAML configuration, reporting actionable errors."""
    config_path = Path(path)
    try:
        with config_path.open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigurationError(
            f"Cannot read configuration {config_path}: invalid YAML{location}"
        ) from None
    except (OSError, UnicodeError) as exc:
        raise ConfigurationError(
            f"Cannot read configuration {config_path}: {exc}"
        ) from exc
    try:
        return SmartRouteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Invalid configuration {config_path}: "
            f"{exc.errors(include_url=False, include_input=False)}"
        ) from None
