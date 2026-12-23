"""Validated configuration for the routing engine."""

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from smartroute.core.schemas import (
    DEFAULT_WEIGHTS,
    ComplexityConfig,
    RoutingConstraints,
)
from smartroute.models.metadata import ModelMetadata


class Thresholds(BaseModel):
    """Complexity tier boundaries."""

    model_config = ConfigDict(extra="forbid")

    simple: float = Field(default=0.35, ge=0, le=1, allow_inf_nan=False)
    medium: float = Field(default=0.70, ge=0, le=1, allow_inf_nan=False)


class ComplexitySettings(BaseModel):
    """Settings for deterministic complexity analysis."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["heuristic"] = "heuristic"
    thresholds: Thresholds = Field(default_factory=Thresholds)
    weights: dict[str, float] = Field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    @model_validator(mode="after")
    def validate_complexity(self) -> "ComplexitySettings":
        """Validate thresholds and weights together."""
        self.to_engine_config()
        return self

    def to_engine_config(self) -> ComplexityConfig:
        """Return the configuration consumed by the analysis engine."""
        return ComplexityConfig(
            simple_threshold=self.thresholds.simple,
            medium_threshold=self.thresholds.medium,
            weights=self.weights,
        )


class FallbackSettings(BaseModel):
    """Limits for recoverable provider fallback execution.

    ``max_attempts`` counts the first call. Set ``attempt_timeout_seconds`` so a
    hung provider cannot use the whole request deadline and prevent a fallback.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_attempts: int = Field(default=2, ge=1, le=10)
    attempt_timeout_seconds: float | None = Field(
        default=None, gt=0, le=600, allow_inf_nan=False
    )


class RetrySettings(BaseModel):
    """Opt-in retries of the same model after a rate limit or server error."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=0, ge=0, le=5)
    max_delay_seconds: float = Field(default=8, gt=0, le=60, allow_inf_nan=False)


class ValidationSettings(BaseModel):
    """Explicit opt-in validation and escalation limits."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    threshold: float = Field(default=0.8, ge=0, le=1, allow_inf_nan=False)
    max_attempts: int = Field(default=2, ge=1, le=10)


class QualityHistorySettings(BaseModel):
    """Opt-in task-specific observations stored locally."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    database_path: str = Field(default=".smartroute/quality.db", min_length=1)


class RouterSettings(BaseModel):
    """Routing policy and request constraints."""

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["complexity"] = "complexity"
    objective: Literal["cost", "balanced", "quality", "latency"] = "balanced"
    request_timeout_seconds: float = Field(
        default=30, gt=0, le=600, allow_inf_nan=False
    )
    max_total_attempts: int = Field(default=10, ge=1, le=10)
    weights: dict[str, float] = Field(
        default_factory=lambda: {"quality": 1.0, "cost": 1.0, "latency": 1.0}
    )
    complexity: ComplexitySettings = Field(default_factory=ComplexitySettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    fallback: FallbackSettings = Field(default_factory=FallbackSettings)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    quality_history: QualityHistorySettings = Field(
        default_factory=QualityHistorySettings
    )
    constraints: RoutingConstraints = Field(default_factory=RoutingConstraints)

    @model_validator(mode="after")
    def validate_weights(self) -> "RouterSettings":
        if (
            self.weights.keys() != {"quality", "cost", "latency"}
            or any(not math.isfinite(w) or w < 0 for w in self.weights.values())
            or not any(self.weights.values())
        ):
            raise ValueError(
                "weights must contain non-negative quality, cost and latency values"
            )
        return self


class ProviderSettings(BaseModel):
    """Provider connection settings, excluding credential values."""

    model_config = ConfigDict(extra="forbid")

    api_key_env: str | None = None
    base_url: str | None = None

    @model_validator(mode="after")
    def validate_env_name(self) -> "ProviderSettings":
        """Only accept environment-variable names, not credential values."""
        if self.api_key_env is not None and not re.fullmatch(
            r"[A-Z_][A-Z0-9_]*", self.api_key_env
        ):
            raise ValueError(
                "api_key_env must be an uppercase environment variable name"
            )
        return self


class LoggingSettings(BaseModel):
    """Privacy-conscious SQLite storage settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    backend: Literal["sqlite"] = "sqlite"
    database_path: str = ".smartroute/data.db"
    log_prompts: bool = False
    retention_days: int | None = Field(default=None, gt=0)


class SmartRouteConfig(BaseModel):
    """Validated configuration shared across SDK entry points."""

    model_config = ConfigDict(extra="forbid")

    router: RouterSettings = Field(default_factory=RouterSettings)
    models: list[ModelMetadata] = Field(min_length=1)
    providers: dict[str, ProviderSettings]
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @model_validator(mode="after")
    def validate_references(self) -> "SmartRouteConfig":
        """Require unique model names and declared providers."""
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        missing = sorted(
            {model.provider for model in self.models} - self.providers.keys()
        )
        if missing:
            raise ValueError(
                f"models reference undeclared providers: {', '.join(missing)}"
            )
        return self
