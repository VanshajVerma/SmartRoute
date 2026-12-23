"""Provider execution and fallback integration tests."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartroute import SmartRouter
from smartroute.config import load_config
from smartroute.config.schemas import FallbackSettings
from smartroute.core import router as router_module
from smartroute.core.schemas import ChatMessage
from smartroute.exceptions import ConfigurationError
from smartroute.models import ModelMetadata
from smartroute.providers.base import (
    AuthenticationProviderError,
    BaseProvider,
    ProviderResponse,
    RecoverableProviderError,
)

EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"


class ScriptedProvider(BaseProvider):
    """Return scripted outcomes and record the attempted model names."""

    def __init__(self, outcomes: list[ProviderResponse | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []
        self.options: list[tuple[int, float, bool]] = []
        self.messages: list[list[ChatMessage]] = []

    def supports_model(self, model: ModelMetadata) -> bool:
        return model.provider == "mock"

    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
    ) -> ProviderResponse:
        self.calls.append(model.name)
        self.options.append((max_output_tokens, timeout, requires_structured_output))
        self.messages.append(messages)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def response() -> ProviderResponse:
    return ProviderResponse(
        content="done", input_tokens=12, output_tokens=3, latency_ms=10
    )


def configured_router(provider: ScriptedProvider, *, attempts: int = 2) -> SmartRouter:
    config = load_config(EXAMPLE_CONFIG)
    config.router.fallback.enabled = True
    config.router.fallback.max_attempts = attempts
    return SmartRouter(config, providers={"mock": provider})


def test_mock_completion_returns_normalized_usage() -> None:
    router = SmartRouter.from_config(EXAMPLE_CONFIG)
    result = router.completion([{"role": "user", "content": "Hello"}])
    assert result.content
    assert result.provider == "mock"
    assert result.model == result.routing.selected_model
    assert result.usage.estimated_cost == result.routing.estimated_cost
    assert result.usage.actual_cost is None
    assert len(result.attempts) == 1
    assert result.attempts[0].success


def test_recoverable_error_falls_back_without_logging_sensitive_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = ScriptedProvider([RecoverableProviderError("private data"), response()])
    router = configured_router(provider)
    with caplog.at_level(logging.INFO):
        result = router.completion([{"role": "user", "content": "Hello"}])
    assert len(provider.calls) == 2
    assert provider.calls[0] != provider.calls[1]
    assert [attempt.success for attempt in result.attempts] == [False, True]
    assert result.usage.total_tokens == 15
    assert result.execution_metadata["provider_latency_ms"] == 10
    assert "private data" not in caplog.text


def test_fallback_count_is_persisted(tmp_path: Path) -> None:
    provider = ScriptedProvider([RecoverableProviderError("temporary"), response()])
    router = configured_router(provider)
    router.config.logging.enabled = True
    router.config.logging.database_path = str(tmp_path / "usage.db")
    result = router.completion([{"role": "user", "content": "Hello"}])
    record = router.usage_records()[0]
    assert record.request_id == result.request_id
    assert record.fallback_count == 1


def test_authentication_errors_are_not_retried() -> None:
    provider = ScriptedProvider([AuthenticationProviderError("bad credentials")])
    with pytest.raises(AuthenticationProviderError):
        configured_router(provider).completion([{"role": "user", "content": "Hello"}])
    assert len(provider.calls) == 1


def test_fallback_does_not_ignore_policy_constraints() -> None:
    provider = ScriptedProvider([RecoverableProviderError("unavailable"), response()])
    router = configured_router(provider)
    router.config.router.constraints.max_cost_per_request = 0.00006
    with pytest.raises(RecoverableProviderError):
        router.completion([{"role": "user", "content": "Hello"}])
    assert provider.calls == ["fast"]


def test_unsupported_tool_execution_fails_without_provider_calls() -> None:
    provider = ScriptedProvider([response()])
    router = configured_router(provider)
    with pytest.raises(NotImplementedError, match="Tool execution"):
        router.completion(
            [{"role": "user", "content": "Hello"}], requires_tool_use=True
        )
    assert not provider.calls


def test_tool_capability_constraint_does_not_require_tool_execution() -> None:
    provider = ScriptedProvider([response()])
    router = configured_router(provider)
    router.config.router.constraints.require_tool_support = True
    result = router.completion([{"role": "user", "content": "Hello"}])
    assert result.model == "balanced"
    assert provider.calls == ["balanced"]


def test_json_requirement_is_forwarded_to_provider() -> None:
    provider = ScriptedProvider([response()])
    configured_router(provider).completion(
        [{"role": "user", "content": "Hello"}], requires_structured_output=True
    )
    max_output_tokens, timeout, structured = provider.options[0]
    assert max_output_tokens == 256
    assert 0 < timeout <= 30
    assert structured
    assert provider.messages[0][0].role == "system"
    assert "JSON" in provider.messages[0][0].content


def test_mock_structured_output_is_a_json_object() -> None:
    router = SmartRouter.from_config(EXAMPLE_CONFIG)
    result = router.completion(
        [{"role": "user", "content": "Return JSON."}],
        requires_structured_output=True,
    )
    assert isinstance(json.loads(result.content), dict)


@pytest.mark.parametrize("output_format", ["YAML", "XML", "CSV"])
def test_explicit_non_json_structured_output_is_refused(output_format: str) -> None:
    provider = ScriptedProvider([response()])
    router = configured_router(provider)
    with pytest.raises(NotImplementedError, match="Only JSON-object"):
        router.completion(
            [{"role": "user", "content": f"Return the result in {output_format}."}],
            requires_structured_output=True,
        )
    assert not provider.calls


@pytest.mark.parametrize(
    "prompt",
    [
        "Return the result in YAML.",
        "Explain how to use the API for pagination.",
        "Describe how image compression works.",
        "How do I run the script at boot on Linux?",
        "Generate a database schema for a blog.",
    ],
)
def test_inferred_signals_do_not_block_plain_text_execution(prompt: str) -> None:
    provider = ScriptedProvider([response()])
    configured_router(provider).completion([{"role": "user", "content": prompt}])
    assert len(provider.calls) == 1
    _, _, structured = provider.options[0]
    assert not structured
    assert all(m.role != "system" for m in provider.messages[0])


def test_inferred_json_request_uses_json_mode() -> None:
    provider = ScriptedProvider([response()])
    configured_router(provider).completion(
        [{"role": "user", "content": "Return the answer as JSON."}]
    )
    assert provider.options[0][2]


def test_fallback_stops_when_request_deadline_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = iter([0.0, 0.0, 31.0])
    monkeypatch.setattr(
        router_module, "time", SimpleNamespace(monotonic=lambda: next(times))
    )
    provider = ScriptedProvider([RecoverableProviderError("temporary"), response()])
    with pytest.raises(RecoverableProviderError, match="deadline"):
        configured_router(provider).completion([{"role": "user", "content": "Hello"}])
    assert len(provider.calls) == 1


def test_models_without_a_provider_adapter_fail_at_construction() -> None:
    config = load_config(EXAMPLE_CONFIG)
    config.providers["anthropic"] = config.providers["mock"]
    config.models[0] = config.models[0].model_copy(update={"provider": "anthropic"})
    with pytest.raises(ConfigurationError, match="anthropic"):
        SmartRouter(config)
    SmartRouter(config, providers={"anthropic": ScriptedProvider([response()])})


def test_enabling_fallback_alone_allows_a_second_attempt() -> None:
    config = load_config(EXAMPLE_CONFIG)
    config.router.fallback = FallbackSettings(enabled=True)
    provider = ScriptedProvider([RecoverableProviderError("down"), response()])
    router = SmartRouter(config, providers={"mock": provider})
    assert router.completion([{"role": "user", "content": "Hello"}]).content == "done"
    assert len(provider.calls) == 2


def test_attempt_timeout_leaves_time_for_fallback() -> None:
    provider = ScriptedProvider([RecoverableProviderError("timed out"), response()])
    router = configured_router(provider)
    router.config.router.fallback.attempt_timeout_seconds = 5
    router.completion([{"role": "user", "content": "Hello"}])
    assert [options[1] for options in provider.options] == [5, 5]
    router.config.router.fallback.enabled = False
    provider.outcomes = [response()]
    router.completion([{"role": "user", "content": "Hello"}])
    assert provider.options[-1][1] > 5
