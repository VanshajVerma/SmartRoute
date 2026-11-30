"""Provider-independent entry point for routing and execution."""

import logging
import time
from collections.abc import Mapping
from pathlib import Path

from pydantic import TypeAdapter

from smartroute.config import SmartRouteConfig, load_config
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import (
    ChatMessage,
    CompletionResponse,
    ExecutionAttempt,
    RequestAnalysis,
    RoutingDecision,
    Usage,
)
from smartroute.core.selector import select_model
from smartroute.exceptions import ConfigurationError, NoEligibleModelError
from smartroute.models.registry import ModelRegistry
from smartroute.providers.base import BaseProvider, RecoverableProviderError
from smartroute.providers.mock import MockProvider
from smartroute.providers.ollama import OllamaProvider
from smartroute.providers.openai import OpenAIProvider

_messages_adapter = TypeAdapter(list[ChatMessage])
logger = logging.getLogger(__name__)


class SmartRouter:
    """Analyze requests and execute them through configured providers."""

    def __init__(
        self,
        config: SmartRouteConfig,
        *,
        providers: Mapping[str, BaseProvider] | None = None,
    ) -> None:
        """Create a router from validated configuration."""
        self.config = config
        self.registry = ModelRegistry(config.models)
        self._providers = dict(providers or {})

    @classmethod
    def from_config(cls, path: str | Path) -> "SmartRouter":
        """Load a router from a YAML configuration file."""
        return cls(load_config(path))

    def route(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        *,
        requires_tool_use: bool = False,
        requires_structured_output: bool = False,
        requires_multimodal: bool = False,
    ) -> RoutingDecision:
        """Return an explainable decision without calling any provider."""
        _, analysis = self._analyze(
            messages,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        return self._select(analysis, self.registry)

    def _analyze(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        *,
        requires_tool_use: bool,
        requires_structured_output: bool,
        requires_multimodal: bool,
    ) -> tuple[list[ChatMessage], RequestAnalysis]:
        validated = _messages_adapter.validate_python(messages)
        if not validated:
            raise ValueError("messages must not be empty")
        context_window = max(model.context_window for model in self.config.models)
        analysis = analyze(
            validated,
            self.config.router.complexity.to_engine_config(),
            context_window=context_window,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        if (
            analysis.requires_structured_output
            and analysis.structured_format is None
            and not any("json" in message.content.lower() for message in validated)
        ):
            validated.insert(
                0, ChatMessage(role="system", content="Respond with a JSON object.")
            )
            analysis = analyze(
                validated,
                self.config.router.complexity.to_engine_config(),
                context_window=context_window,
                requires_tool_use=requires_tool_use,
                requires_structured_output=True,
                requires_multimodal=requires_multimodal,
            )
        return validated, analysis

    def _select(
        self, analysis: RequestAnalysis, registry: ModelRegistry
    ) -> RoutingDecision:
        return select_model(
            analysis,
            registry,
            self.config.router.constraints,
            objective=self.config.router.objective,
        )

    def _provider(self, name: str) -> BaseProvider:
        if name in self._providers:
            return self._providers[name]
        settings = self.config.providers[name]
        if name == "mock":
            provider: BaseProvider = MockProvider()
        elif name == "openai":
            provider = OpenAIProvider(
                api_key_env=settings.api_key_env or "OPENAI_API_KEY",
                base_url=settings.base_url,
            )
        elif name == "ollama":
            provider = OllamaProvider(
                base_url=settings.base_url or "http://localhost:11434/v1"
            )
        else:
            raise ConfigurationError(f"Unknown provider adapter: {name}")
        self._providers[name] = provider
        return provider

    def completion(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        *,
        requires_tool_use: bool = False,
        requires_structured_output: bool = False,
        requires_multimodal: bool = False,
    ) -> CompletionResponse:
        """Route and execute a text completion within the configured deadline."""
        started = time.monotonic()
        validated, analysis = self._analyze(
            messages,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        if analysis.requires_tool_use:
            raise NotImplementedError("Tool execution is not yet supported")
        if analysis.requires_multimodal:
            raise NotImplementedError("Multimodal execution is not yet supported")
        if analysis.structured_format not in {None, "json"}:
            raise NotImplementedError(
                "Only JSON-object structured output is supported for execution"
            )
        max_output = self.config.router.constraints.expected_output_tokens
        if max_output == 0:
            raise ValueError("expected_output_tokens must be positive for execution")

        fallback = self.config.router.fallback
        max_attempts = fallback.max_attempts if fallback.enabled else 1
        deadline = started + self.config.router.request_timeout_seconds
        attempts: list[ExecutionAttempt] = []
        attempted: set[str] = set()
        last_error: RecoverableProviderError | None = None
        for _ in range(max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RecoverableProviderError(
                    "Request deadline exceeded"
                ) from last_error
            available = ModelRegistry(
                [model for model in self.registry.models if model.name not in attempted]
            )
            try:
                decision = self._select(analysis, available)
            except NoEligibleModelError:
                if last_error is None:
                    raise
                raise last_error
            model = self.registry.get(decision.selected_model)
            provider = self._provider(model.provider)
            if not provider.supports_model(model):
                raise ConfigurationError(
                    f"Provider {model.provider!r} does not support model {model.name!r}"
                )
            logger.info(
                "Provider attempt: model=%s provider=%s attempt=%d",
                model.name,
                model.provider,
                len(attempts) + 1,
            )
            try:
                result = provider.completion(
                    model,
                    validated,
                    max_output_tokens=max_output,
                    timeout=remaining,
                    requires_structured_output=analysis.requires_structured_output,
                )
            except RecoverableProviderError as exc:
                attempted.add(model.name)
                last_error = exc
                error_type = type(exc).__name__
                attempts.append(
                    ExecutionAttempt(
                        model=model.name,
                        provider=model.provider,
                        success=False,
                        error_type=error_type,
                    )
                )
                logger.warning(
                    "Provider attempt failed: model=%s provider=%s error_type=%s",
                    model.name,
                    model.provider,
                    error_type,
                )
                continue
            attempts.append(
                ExecutionAttempt(
                    model=model.name, provider=model.provider, success=True
                )
            )
            total = (
                result.input_tokens + result.output_tokens
                if result.input_tokens is not None and result.output_tokens is not None
                else None
            )
            return CompletionResponse(
                content=result.content,
                model=model.name,
                provider=model.provider,
                routing=decision,
                usage=Usage(
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=total,
                    estimated_cost=decision.estimated_cost,
                ),
                latency_ms=(time.monotonic() - started) * 1000,
                attempts=attempts,
                execution_metadata={
                    **result.raw_metadata,
                    "provider_latency_ms": result.latency_ms,
                },
            )
        if last_error is not None:
            raise last_error
        raise RuntimeError("No provider execution was attempted")
