"""Registry of configured models, independent of provider execution."""

import math
from collections.abc import Sequence

from smartroute.models.metadata import ModelMetadata


class ModelRegistry:
    """Register uniquely named models; inspect them via ``models`` or ``get``."""

    def __init__(self, models: Sequence[ModelMetadata]) -> None:
        self._models: dict[str, ModelMetadata] = {}
        for model in models:
            self.register(model)

    @property
    def models(self) -> tuple[ModelMetadata, ...]:
        """Return a snapshot in registration order."""
        return tuple(self._models.values())

    def get(self, name: str) -> ModelMetadata:
        """Retrieve a model by name, raising KeyError if it is not registered."""
        return self._models[name]

    def register(self, model: ModelMetadata) -> None:
        """Register a model; duplicate names are ambiguous and rejected."""
        if model.name in self._models:
            raise ValueError(f"Model {model.name!r} is already registered")
        self._models[model.name] = model

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable a registered model."""
        self._models[name] = self.get(name).model_copy(update={"enabled": enabled})

    def estimate_cost(self, name: str, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost from configured per-million-token prices."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative")
        model = self.get(name)
        try:
            cost = (
                input_tokens / 1_000_000 * model.input_price_per_million
                + output_tokens / 1_000_000 * model.output_price_per_million
            )
        except OverflowError as exc:
            raise ValueError("Cost estimate is not finite") from exc
        if not math.isfinite(cost):
            raise ValueError("Cost estimate is not finite")
        return cost
