"""Estimate usage cost independently from actual provider charges."""

from smartroute.models.metadata import ModelMetadata
from smartroute.models.registry import ModelRegistry


def estimate_usage_cost(
    model: ModelMetadata, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    """Price reported usage, or return None if either token count is unknown."""
    for count in (input_tokens, output_tokens):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("Token counts must be non-negative integers")
    if input_tokens is None or output_tokens is None:
        return None
    return ModelRegistry([model]).estimate_cost(model.name, input_tokens, output_tokens)
