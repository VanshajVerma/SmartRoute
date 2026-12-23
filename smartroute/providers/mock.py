"""Deterministic offline provider."""

import json
from time import perf_counter

from smartroute.core.schemas import ChatMessage
from smartroute.models.metadata import ModelMetadata
from smartroute.providers.base import BaseProvider, ProviderError, ProviderResponse


class MockProvider(BaseProvider):
    """Return configured text, wrapped as a JSON object's content in JSON mode."""

    def __init__(
        self, response: str = "Mock response", *, error: ProviderError | None = None
    ) -> None:
        self.response = response
        self.error = error

    def supports_model(self, model: ModelMetadata) -> bool:
        return model.provider == "mock"

    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
        temperature: float | None = None,
    ) -> ProviderResponse:
        self._validate_request(
            model, messages, max_output_tokens, timeout, requires_structured_output
        )
        start = perf_counter()
        if self.error is not None:
            raise self.error
        return ProviderResponse(
            content=(
                json.dumps({"content": self.response})
                if requires_structured_output
                else self.response
            ),
            latency_ms=(perf_counter() - start) * 1000,
        )
