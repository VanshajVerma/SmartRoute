"""Public request analysis and routing contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Tier = Literal["simple", "medium", "complex"]
# Relative importance; the heaviest signal can reach a score of 1 on its own.
DEFAULT_WEIGHTS = {
    "reasoning": 0.40,
    "coding": 0.18,
    "task": 0.12,
    "context": 0.08,
    "dependency": 0.14,
    "structural": 0.08,
}


class ChatMessage(BaseModel):
    """A provider-independent text message."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ComplexityConfig(BaseModel):
    """Controls the deterministic heuristic and its tier boundaries."""

    model_config = ConfigDict(extra="forbid")

    simple_threshold: float = Field(default=0.35, ge=0, le=1, allow_inf_nan=False)
    medium_threshold: float = Field(default=0.70, ge=0, le=1, allow_inf_nan=False)
    weights: dict[str, float] = Field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    @model_validator(mode="after")
    def validate_settings(self) -> "ComplexityConfig":
        """Reject invalid thresholds or incomplete scoring weights."""
        if self.simple_threshold >= self.medium_threshold:
            raise ValueError("simple_threshold must be less than medium_threshold")
        if self.weights.keys() != DEFAULT_WEIGHTS.keys():
            raise ValueError(f"weights must contain exactly {sorted(DEFAULT_WEIGHTS)}")
        if any(not 0 <= weight <= 1 for weight in self.weights.values()):
            raise ValueError("weights must be finite values between 0 and 1")
        if abs(sum(self.weights.values()) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1")
        return self


class RequestAnalysis(BaseModel):
    """Analysis signals and normalized complexity for a request."""

    task_type: str
    input_tokens: int = Field(ge=0)
    context_tokens: int = Field(ge=0)
    contains_code: bool
    requires_reasoning: bool
    requires_tool_use: bool
    requires_structured_output: bool
    structured_format: Literal["json", "yaml", "xml", "csv"] | None = None
    requires_multimodal: bool
    complexity_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    complexity_tier: Tier
    signals: dict[str, float]
    follow_up: bool = False


class RoutingConstraints(BaseModel):
    """Hard limits used to exclude ineligible candidates."""

    model_config = ConfigDict(extra="forbid")

    max_cost_per_request: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_latency_ms: int | None = Field(default=None, gt=0)
    require_tool_support: bool = False
    allowed_providers: list[str] | None = None
    expected_output_tokens: int = Field(default=256, ge=0)


class RoutingDecision(BaseModel):
    """A transparent, provider-independent dry-run decision."""

    selected_model: str
    selected_provider: str
    complexity_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    complexity_tier: Tier
    strategy: str
    estimated_cost: float = Field(ge=0, allow_inf_nan=False)
    estimated_latency_ms: float | None = None
    reason: str
    rejected_candidates: list[dict[str, str]]
    decision_metadata: dict[str, object]


class Usage(BaseModel):
    """Provider-reported usage and the pre-execution cost estimate."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated_cost: float = Field(ge=0, allow_inf_nan=False)
    usage_based_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    actual_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ExecutionAttempt(BaseModel):
    """One execution attempt without prompt or credential content."""

    model: str
    provider: str
    success: bool
    error_type: str | None = None
    model_id: str | None = None
    estimated_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    usage_based_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    provider_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    validation_status: Literal["not_validated", "passed", "failed", "error"] = (
        "not_validated"
    )
    validation_score: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    trigger: Literal["initial", "retry", "fallback", "validation"] = "initial"
    model_tier: Tier | None = None
    validation_threshold: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    routing_metadata: dict[str, object] = Field(default_factory=dict)


class CompletionResponse(BaseModel):
    """A normalized completion and its routing and execution metadata."""

    request_id: str
    content: str
    model: str
    provider: str
    routing: RoutingDecision
    usage: Usage
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    attempts: list[ExecutionAttempt]
    aggregate_usage: Usage | None = None
    execution_metadata: dict[str, object] = Field(default_factory=dict)
