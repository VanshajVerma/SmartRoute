"""Provider-independent entry point for routing and execution."""

import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import TypeAdapter

from smartroute.config import SmartRouteConfig, load_config
from smartroute.config.schemas import RouterSettings
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import (
    ChatMessage,
    CompletionResponse,
    ExecutionAttempt,
    RequestAnalysis,
    RoutingConstraints,
    RoutingDecision,
    Usage,
)
from smartroute.core.selector import QualitySummaryLike, select_model
from smartroute.exceptions import (
    ConfigurationError,
    NoEligibleModelError,
    ValidationFailedError,
)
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

if TYPE_CHECKING:
    from smartroute.tracking.history import SQLiteQualityHistory

_messages_adapter = TypeAdapter(list[ChatMessage])
logger = logging.getLogger(__name__)
_TIERS = {"simple": 0, "medium": 1, "complex": 2}
_BUILTIN_PROVIDERS = frozenset({"mock", "openai", "ollama"})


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
    validation_status: str = "not_validated"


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
        unknown = sorted(
            {model.provider for model in config.models}
            - _BUILTIN_PROVIDERS
            - self._providers.keys()
        )
        if unknown:
            raise ConfigurationError(
                f"No provider adapter for: {', '.join(unknown)}. Built-in adapters "
                f"are {', '.join(sorted(_BUILTIN_PROVIDERS))}; pass others via "
                "SmartRouter(config, providers={...})."
            )
        self._storage: SQLiteStorage | None = None
        self._history_store: SQLiteQualityHistory | None = None
        self._lock = threading.Lock()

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
        model_override: str | None = None,
    ) -> RoutingDecision:
        """Return an explainable decision without calling any provider."""
        _, analysis = self._analyze(
            messages,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        policy = RouterSettings.model_validate(self.config.router.model_dump())
        return self._select(
            analysis,
            self.registry,
            history=self._history(analysis, policy),
            model_override=model_override,
            policy=policy,
            explicit=(
                requires_tool_use,
                requires_structured_output,
                requires_multimodal,
            ),
        )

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
            requires_structured_output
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
        self,
        analysis: RequestAnalysis,
        registry: ModelRegistry,
        *,
        history: Mapping[tuple[str, str], QualitySummaryLike] | None = None,
        model_override: str | None = None,
        constraints: RoutingConstraints | None = None,
        policy: RouterSettings | None = None,
        explicit: tuple[bool, bool, bool] | None = None,
    ) -> RoutingDecision:
        policy = policy or self.config.router
        active = constraints if constraints is not None else policy.constraints

        def select(candidate: RequestAnalysis) -> RoutingDecision:
            return select_model(
                candidate,
                registry,
                active,
                objective=policy.objective,
                weights=(policy.weights if policy.objective == "balanced" else None),
                quality_history=history,
                model_override=model_override,
            )

        try:
            return select(analysis)
        except NoEligibleModelError:
            if explicit is None:
                raise
            # Keyword-inferred capabilities are hints. If they eliminate every
            # model, retry with only the requirements the caller set explicitly.
            tool, structured, multimodal = explicit
            relaxed = analysis.model_copy(
                update={
                    "requires_tool_use": tool,
                    "requires_structured_output": structured,
                    "requires_multimodal": multimodal,
                }
            )
            if relaxed == analysis:
                raise
            decision = select(relaxed)
            return decision.model_copy(
                update={
                    "reason": decision.reason
                    + " Inferred capability hints were ignored because no model"
                    " satisfied them."
                }
            )

    def _history(
        self, analysis: RequestAnalysis, policy: RouterSettings
    ) -> Mapping[tuple[str, str], QualitySummaryLike] | None:
        settings = policy.quality_history
        if not settings.enabled:
            return None
        from smartroute.tracking.history import SQLiteQualityHistory

        # Reuse the store so schema setup (which takes a write lock) runs once.
        with self._lock:
            store = self._history_store
            if store is None or store.path != Path(settings.database_path).expanduser():
                store = SQLiteQualityHistory(settings.database_path)
                self._history_store = store
        return store.lookup(analysis.task_type)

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
        model_override: str | None = None,
        validator: Callable[[str], float] | None = None,
    ) -> CompletionResponse:
        """Execute, with optional trusted ``validator(content) -> score``.

        ``usage`` describes the final call; ``aggregate_usage`` covers every
        attempt and is unknown where any usage is missing. Cost limits reserve
        estimated costs, not charges; actual spending may exceed estimates.
        A model override forbids fallback or escalation to a different model.
        """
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
                model_override=model_override,
                validator=validator,
            )
            state.response = response
            return response
        finally:
            if storage is not None:
                error = sys.exception() if state.response is None else None
                try:
                    self._record_execution(storage, state, error)
                except Exception as exc:
                    # Never replace a paid response or the original error.
                    logger.warning(
                        "Request record was not saved: %s", type(exc).__name__
                    )

    def _get_storage(self) -> SQLiteStorage:
        with self._lock:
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
        usage = self._aggregate_usage(state.attempts) if state.attempts else None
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
                fallback_count=sum(a.trigger == "fallback" for a in state.attempts),
                error_type=type(error).__name__ if error is not None else None,
                prompt=prompt,
                attempts=state.attempts,
                total_estimated_cost=(
                    sum(a.estimated_cost or 0 for a in state.attempts)
                    if state.attempts
                    else None
                ),
                total_usage_based_cost=(
                    sum(a.usage_based_cost or 0 for a in state.attempts)
                    if state.attempts
                    and all(a.usage_based_cost is not None for a in state.attempts)
                    else None
                ),
                validation_status=state.validation_status,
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
        model_override: str | None,
        validator: Callable[[str], float] | None,
    ) -> CompletionResponse:
        policy = RouterSettings.model_validate(self.config.router.model_dump())
        validation = policy.validation
        if validation.enabled and not callable(validator):
            raise ConfigurationError(
                "Enabled validation requires a trusted validator callback"
            )
        if not validation.enabled and validator is not None:
            raise ConfigurationError("Validation is not enabled")
        validated, analysis = self._analyze(
            messages,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        state.messages = validated
        state.analysis = analysis
        # Analyzer keyword signals guide routing only; a text prompt that mentions
        # tools, images, or XML is still answerable as text. Refuse only explicit
        # requirements that execution cannot honor.
        if requires_tool_use:
            raise NotImplementedError("Tool execution is not yet supported")
        if requires_multimodal:
            raise NotImplementedError("Multimodal execution is not yet supported")
        if requires_structured_output and analysis.structured_format not in {
            None,
            "json",
        }:
            raise NotImplementedError(
                "Only JSON-object structured output is supported for execution"
            )
        json_mode = requires_structured_output or analysis.structured_format == "json"
        max_output = policy.constraints.expected_output_tokens
        if max_output == 0:
            raise ValueError("expected_output_tokens must be positive for execution")

        fallback = policy.fallback
        max_attempts = policy.max_total_attempts
        deadline = state.started + policy.request_timeout_seconds
        attempts = state.attempts
        attempted: set[str] = set()
        attempted_identities: set[tuple[str, str]] = set()
        last_error: RecoverableProviderError | None = None
        history = self._history(analysis, policy)
        min_tier = -1
        validation_attempts = 0
        trigger: Literal["initial", "fallback", "validation"] = "initial"
        for _ in range(max_attempts):
            available = ModelRegistry(
                [
                    model
                    for model in self.registry.models
                    if model.name not in attempted
                    and (model.provider, model.model_id) not in attempted_identities
                    and _TIERS[model.tier] > min_tier
                ]
            )
            constraints = policy.constraints
            if constraints.max_cost_per_request is not None:
                spent = sum(a.estimated_cost or 0 for a in attempts)
                constraints = constraints.model_copy(
                    update={
                        "max_cost_per_request": max(
                            0.0, constraints.max_cost_per_request - spent
                        )
                    }
                )
            try:
                decision = self._select(
                    analysis,
                    available,
                    history=history,
                    model_override=model_override,
                    constraints=constraints,
                    policy=policy,
                    explicit=(
                        requires_tool_use,
                        requires_structured_output,
                        requires_multimodal,
                    ),
                )
            except NoEligibleModelError:
                if last_error is not None:
                    raise last_error
                if state.validation_status == "failed":
                    raise self._validation_failure(
                        state, "No stronger eligible model remains"
                    )
                raise
            state.decision = decision
            if not math.isfinite(
                sum(a.estimated_cost or 0 for a in attempts) + decision.estimated_cost
            ):
                raise ConfigurationError("Cumulative estimated cost is not finite")
            model = self.registry.get(decision.selected_model)
            provider = self._provider(model.provider)
            if not provider.supports_model(model):
                raise ConfigurationError(
                    f"Provider {model.provider!r} does not support model {model.name!r}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RecoverableProviderError(
                    "Request deadline exceeded"
                ) from last_error
            attempt_timeout = remaining
            if fallback.enabled and fallback.attempt_timeout_seconds is not None:
                attempt_timeout = min(remaining, fallback.attempt_timeout_seconds)
            logger.info(
                "Provider attempt: model=%s provider=%s attempt=%d",
                model.name,
                model.provider,
                len(attempts) + 1,
            )
            attempt = ExecutionAttempt(
                model=model.name,
                provider=model.provider,
                model_id=model.model_id,
                success=False,
                estimated_cost=decision.estimated_cost,
                trigger=trigger,
                model_tier=model.tier,
                validation_threshold=validation.threshold
                if validation.enabled
                else None,
                routing_metadata=decision.decision_metadata,
            )
            attempts.append(attempt)
            attempted.add(model.name)
            attempted_identities.add((model.provider, model.model_id))
            returned = False
            try:
                result = provider.completion(
                    model,
                    validated,
                    max_output_tokens=max_output,
                    timeout=attempt_timeout,
                    requires_structured_output=json_mode
                    and (
                        requires_structured_output
                        or "structured_output" in model.capabilities
                    ),
                )
                returned = True
            except RecoverableProviderError as exc:
                last_error = exc
                error_type = type(exc).__name__
                attempt.error_type = error_type
                logger.warning(
                    "Provider attempt failed: model=%s provider=%s error_type=%s",
                    model.name,
                    model.provider,
                    error_type,
                )
                if (
                    model_override is not None
                    or not fallback.enabled
                    or len(attempts) >= fallback.max_attempts
                ):
                    raise
                trigger = "fallback"
                continue
            except ProviderError as exc:
                attempt.error_type = type(exc).__name__
                raise
            finally:
                active_error = sys.exception()
                if (
                    not returned
                    and active_error is not None
                    and attempt.error_type is None
                ):
                    attempt.error_type = type(active_error).__name__
            attempt.success = True
            attempt.input_tokens = result.input_tokens
            attempt.output_tokens = result.output_tokens
            attempt.provider_latency_ms = result.latency_ms
            attempt.usage_based_cost = estimate_usage_cost(
                model, result.input_tokens, result.output_tokens
            )
            last_error = None
            if time.monotonic() >= deadline:
                raise RecoverableProviderError("Request deadline exceeded")
            if validation.enabled:
                validation_attempts += 1
                state.validation_status = "error"
                attempt.validation_status = "error"
                assert validator is not None
                score = validator(result.content)
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError(
                        "Validator must return a finite score between 0 and 1"
                    )
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(
                        "Validator must return a finite score between 0 and 1"
                    )
                attempt.validation_score = float(score)
                attempt.validation_status = (
                    "passed" if score >= validation.threshold else "failed"
                )
                state.validation_status = attempt.validation_status
                if time.monotonic() >= deadline:
                    raise RecoverableProviderError("Request deadline exceeded")
                if score < validation.threshold:
                    if model_override is not None:
                        raise self._validation_failure(
                            state,
                            "Validation threshold not met; model override prevents "
                            "escalation",
                        )
                    if (
                        validation_attempts >= validation.max_attempts
                        or len(attempts) >= max_attempts
                    ):
                        raise self._validation_failure(
                            state, "Validation threshold not met"
                        )
                    min_tier = _TIERS[model.tier]
                    trigger = "validation"
                    continue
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
                aggregate_usage=self._aggregate_usage(attempts),
                execution_metadata={
                    **result.raw_metadata,
                    "provider_latency_ms": result.latency_ms,
                },
            )
        if last_error is not None:
            raise last_error
        if state.validation_status == "failed":
            raise self._validation_failure(state, "Validation threshold not met")
        raise RuntimeError("No provider execution was attempted")

    @staticmethod
    def _validation_failure(
        state: _ExecutionState, message: str
    ) -> ValidationFailedError:
        return ValidationFailedError(message, state.request_id, list(state.attempts))

    @staticmethod
    def _aggregate_usage(attempts: list[ExecutionAttempt]) -> Usage:
        known_inputs = all(a.input_tokens is not None for a in attempts)
        known_outputs = all(a.output_tokens is not None for a in attempts)
        inputs = sum(a.input_tokens or 0 for a in attempts) if known_inputs else None
        outputs = sum(a.output_tokens or 0 for a in attempts) if known_outputs else None
        known_cost = all(a.usage_based_cost is not None for a in attempts)
        return Usage(
            input_tokens=inputs,
            output_tokens=outputs,
            total_tokens=inputs + outputs
            if inputs is not None and outputs is not None
            else None,
            estimated_cost=sum(a.estimated_cost or 0 for a in attempts),
            usage_based_cost=sum(a.usage_based_cost or 0 for a in attempts)
            if known_cost
            else None,
        )
