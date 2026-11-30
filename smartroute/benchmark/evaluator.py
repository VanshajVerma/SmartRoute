"""Explicit evaluation inputs and small, opt-in evaluation helpers."""

from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ReplayObservation(BaseModel):
    """Recorded execution, bound to dataset, model version and output budget.

    ``success`` describes execution, while ``passed`` is an evaluation outcome.
    A missing field is unknown, not a failure. No scores are inferred.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    expected_output_tokens: int = Field(ge=0)
    success: bool | None = None
    passed: bool | None = None
    quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    actual_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_outcome(self) -> "ReplayObservation":
        if self.success is False and (self.passed is True or self.quality is not None):
            raise ValueError(
                "failed executions cannot have passing or quality outcomes"
            )
        return self


class HistoricalQuality(BaseModel):
    """Independent historical task/model quality; not derived from replay data."""

    model_config = ConfigDict(extra="forbid")

    task_type: str = Field(min_length=1)
    model: str = Field(min_length=1)
    quality: float = Field(ge=0, le=1, allow_inf_nan=False)


def exact_match(output: str, expected_output: str) -> bool:
    """Compare exact strings; callers decide when and how this is appropriate."""
    return output == expected_output


class EvaluationResult(BaseModel):
    """Evaluator-derived outcome; it is not automatically ground truth."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[
        "exact_match",
        "json_schema",
        "reference_similarity",
        "human",
        "rubric",
        "llm_judge",
        "code_tests",
    ]
    passed: bool | None = None
    quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    limitation: str


def evaluate_exact_match(output: str, expected_output: str) -> EvaluationResult:
    """Evaluate exact equality with no whitespace or case normalization."""
    passed = exact_match(output, expected_output)
    return EvaluationResult(
        method="exact_match",
        passed=passed,
        quality=float(passed),
        limitation="Exact string equality only; semantically equivalent text may fail.",
    )


def evaluate_json_schema(output: str, schema: type[BaseModel]) -> EvaluationResult:
    """Validate JSON with a trusted Pydantic schema, including its validators."""
    try:
        schema.model_validate_json(output)
    except ValidationError:
        passed = False
    else:
        passed = True
    return EvaluationResult(
        method="json_schema",
        passed=passed,
        limitation=(
            "Schema validity only, not factual correctness; trusted schema "
            "validators execute locally."
        ),
    )


def evaluate_reference_similarity(output: str, reference: str) -> EvaluationResult:
    """Score character-sequence overlap, not semantics or factuality."""
    score = SequenceMatcher(None, output, reference, autojunk=False).ratio()
    return EvaluationResult(
        method="reference_similarity",
        quality=score,
        limitation="Character sequence similarity, not semantic or factual quality.",
    )


def record_review(
    method: Literal["human", "rubric", "llm_judge", "code_tests"],
    *,
    quality: float | None = None,
    passed: bool | None = None,
) -> EvaluationResult:
    """Record a caller-supplied outcome; never execute code or call a judge."""
    if quality is None and passed is None:
        raise ValueError("review requires a supplied quality score or pass outcome")
    return EvaluationResult(
        method=method,
        quality=quality,
        passed=passed,
        limitation="Caller-supplied evaluator outcome; not independently verified.",
    )
