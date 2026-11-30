"""Configuration validation tests."""

from pathlib import Path
from traceback import format_exception

import pytest

from smartroute.config import load_config
from smartroute.exceptions import ConfigurationError


def test_example_config_loads() -> None:
    config = load_config(Path(__file__).resolve().parents[2] / "configs/example.yaml")
    assert [model.name for model in config.models] == ["fast", "balanced", "powerful"]
    assert config.router.complexity.to_engine_config().simple_threshold == 0.35


@pytest.mark.parametrize(
    "content, error",
    [
        ("models: [", "Cannot read configuration"),
        ("models: []\nproviders: {}", "Invalid configuration"),
        (
            """
models:
  - name: sample
    provider: missing
    model: example
    tier: simple
    input_price_per_million: 0
    output_price_per_million: 0
    context_window: 1000
providers: {}
""",
            "undeclared providers",
        ),
        (
            """
models:
  - name: sample
    provider: mock
    model: example
    tier: simple
    input_price_per_million: 0
    output_price_per_million: 0
    context_window: 1000
providers:
  mock:
    api_key: should-not-be-allowed
""",
            "Invalid configuration",
        ),
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, content: str, error: str) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=error) as exc_info:
        load_config(config_file)
    assert "should-not-be-allowed" not in str(exc_info.value)


def test_missing_config_reports_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Cannot read configuration"):
        load_config(tmp_path / "missing.yaml")


def test_invalid_yaml_does_not_expose_input_in_traceback(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("api_key: secret-value\nmodels: [", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(config_file)
    assert "secret-value" not in "".join(format_exception(exc_info.value))
