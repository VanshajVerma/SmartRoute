"""Provider-independent entry point for routing and execution."""

import json
import logging
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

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
from smartroute.providers.base import (
    BaseProvider,
    ProviderError,
    RecoverableProviderError,
)
from smartroute.providers.mock import MockProvider
from smartroute.providers.ollama import OllamaProvider
from smartroute.providers.openai import OpenAIProvider
from smartroute.tracking.cost import estimate_usage_cost
from smartroute.tracking.storage import SQLiteStorage
from smartroute.tracking.usage import RequestRecord

_messages_adapter = TypeAdapter(list[ChatMessage])
logger = logging.getLogger(__name__)


@dataclass
class _ExecutionState:
    request_id: str
    timestamp: datetime
    started: float
    analysis: RequestAnalysis | None = None
    decision: RoutingDecision | None = None
    messages: list[ChatMessage] | None = None
    attempts: list[ExecutionAttempt] = field(default_factory=list)
    response: CompletionResponse | None = None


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
        self._storage: SQLiteStorage | None = None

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
        """Route and execute a text completion with optional SQLite tracking."""
        state = _ExecutionState(
            request_id=str(uuid4()),
            timestamp=datetime.now(timezone.utc),
            started=time.monotonic(),
        )
        storage = self._get_storage() if self.config.logging.enabled else None
        try:
            response = self._completion(
                state,
                messages,
                requires_tool_use=requires_tool_use,
                requires_structured_output=requires_structured_output,
                requires_multimodal=requires_multimodal,
            )
            state.response = response
            return response
        finally:
            if storage is not None:
                error = sys.exception() if state.response is None else None
                self._record_execution(storage, state, error)

    def _get_storage(self) -> SQLiteStorage:
        if self._storage is None:
            self._storage = SQLiteStorage(self.config.logging.database_path)
        return self._storage

    def usage_records(self) -> list[RequestRecord]:
        """Return persisted request records when tracking is enabled."""
        if not self.config.logging.enabled:
            raise ConfigurationError("Usage tracking is not enabled")
        return self._get_storage().list_records()

    def _record_execution(
        self,
        storage: SQLiteStorage,
        state: _ExecutionState,
        error: BaseException | None,
    ) -> None:
        response = state.response
        usage = response.usage if response else None
        analysis = state.analysis
        decision = state.decision
        prompt = (
            json.dumps([message.model_dump() for message in state.messages])
            if self.config.logging.log_prompts and state.messages is not None
            else None
        )
        storage.record(
            RequestRecord(
                request_id=state.request_id,
                timestamp=state.timestamp,
                task_type=analysis.task_type if analysis else None,
                complexity_score=analysis.complexity_score if analysis else None,
                complexity_tier=analysis.complexity_tier if analysis else None,
                selected_model=decision.selected_model if decision else None,
                provider=decision.selected_provider if decision else None,
                strategy=decision.strategy if decision else None,
                estimated_cost=decision.estimated_cost if decision else None,
                usage_based_cost=usage.usage_based_cost if usage else None,
                actual_cost=usage.actual_cost if usage else None,
                simulated_cost=None,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                latency_ms=(
                    response.latency_ms
                    if response
                    else (time.monotonic() - state.started) * 1000
                ),
                success=response is not None,
                fallback_count=max(0, len(state.attempts) - 1),
                error_type=type(error).__name__ if error is not None else None,
                prompt=prompt,
            )
        )
        if self.config.logging.retention_days is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(
                days=self.config.logging.retention_days
            )
            storage.prune_before(cutoff)

    def _completion(
        self,
        state: _ExecutionState,
        messages: list[ChatMessage] | list[dict[str, str]],
        *,
        requires_tool_use: bool,
        requires_structured_output: bool,
        requires_multimodal: bool,
    ) -> CompletionResponse:
        validated, analysis = self._analyze(
            messages,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        state.messages = validated
        state.analysis = analysis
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
        deadline = state.started + self.config.router.request_timeout_seconds
        attempts = state.attempts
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
            state.decision = decision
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
            except ProviderError as exc:
                attempts.append(
                    ExecutionAttempt(
                        model=model.name,
                        provider=model.provider,
                        success=False,
                        error_type=type(exc).__name__,
                    )
                )
                raise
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
                request_id=state.request_id,
                content=result.content,
                model=model.name,
                provider=model.provider,
                routing=decision,
                usage=Usage(
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=total,
                    estimated_cost=decision.estimated_cost,
                    usage_based_cost=estimate_usage_cost(
                        model, result.input_tokens, result.output_tokens
                    ),
                ),
                latency_ms=(time.monotonic() - state.started) * 1000,
                attempts=attempts,
                execution_metadata={
                    **result.raw_metadata,
                    "provider_latency_ms": result.latency_ms,
                },
            )
        if last_error is not None:
            raise last_error
        raise RuntimeError("No provider execution was attempted")
