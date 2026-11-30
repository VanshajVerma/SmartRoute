"""Validated request records without implicit prompt or exception logging."""

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator

from smartroute.core.schemas import ExecutionAttempt

_SQLITE_INT_MAX = 2**63 - 1


def _utc_datetime(value: datetime) -> datetime:
    """Require an aware datetime and normalize it for storage and comparison."""
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("A timezone-aware datetime is required")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Datetime cannot be represented in UTC") from exc


class RequestRecord(BaseModel):
    """One request's metadata; prompt collection requires explicit opt-in.

    ``usage_based_cost`` is an estimate using reported token counts and model
    prices. ``actual_cost`` is reserved for known invoiced or reported cost.
    ``error_type`` must be an identifier or dotted class name, not a message.
    Never put exception messages or credentials in record fields.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    timestamp: datetime
    task_type: str | None = None
    complexity_score: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False, strict=True
    )
    complexity_tier: str | None = None
    selected_model: str | None = None
    provider: str | None = None
    strategy: str | None = None
    estimated_cost: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=True
    )
    usage_based_cost: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=True
    )
    actual_cost: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=True
    )
    simulated_cost: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=True
    )
    input_tokens: int | None = Field(
        default=None, ge=0, le=_SQLITE_INT_MAX, strict=True
    )
    output_tokens: int | None = Field(
        default=None, ge=0, le=_SQLITE_INT_MAX, strict=True
    )
    latency_ms: float = Field(ge=0, allow_inf_nan=False, strict=True)
    success: bool = Field(strict=True)
    fallback_count: int = Field(ge=0, le=_SQLITE_INT_MAX, strict=True)
    error_type: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_.]*\z")
    prompt: str | None = None
    attempts: list[ExecutionAttempt] = Field(default_factory=list)
    total_estimated_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    total_usage_based_cost: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    validation_status: str | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def reject_numeric_timestamp(cls, value: object) -> object:
        """Do not interpret numbers as implicit Unix timestamps."""
        if not isinstance(value, (datetime, str)):
            raise ValueError("A timezone-aware datetime is required")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Store all valid timestamps in UTC."""
        return _utc_datetime(value)
