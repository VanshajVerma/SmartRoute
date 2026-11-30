"""Provider-independent model metadata used for routing estimates."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelMetadata(BaseModel):
    """A model's advertised capabilities, prices and optional observations.

    Capabilities use ``tool_use``, ``structured_output`` and ``multimodal``.
    Prices must use the same currency across the registry. Quality is a
    normalized historical score, not a guarantee of response quality.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)

    name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model_id: str = Field(alias="model", min_length=1)
    tier: Literal["simple", "medium", "complex"]
    input_price_per_million: float = Field(ge=0, allow_inf_nan=False)
    output_price_per_million: float = Field(ge=0, allow_inf_nan=False)
    context_window: int = Field(gt=0)
    capabilities: list[str] = Field(default_factory=list)
    enabled: bool = True
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
