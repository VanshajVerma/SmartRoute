"""Provider-independent completion contracts and request validation."""

import math
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from smartroute.core.schemas import ChatMessage
from smartroute.exceptions import SmartRouteError
from smartroute.models.metadata import ModelMetadata


class ProviderError(SmartRouteError):
    """A provider failed in a way that should not trigger fallback."""


class RecoverableProviderError(ProviderError):
    """A transient or model-availability failure eligible for fallback."""


class AuthenticationProviderError(ProviderError):
    """Credentials are missing or have been rejected."""


class InvalidRequestProviderError(ProviderError):
    """A request cannot be executed as supplied."""


class ProviderResponse(BaseModel):
    """A text response and usage reported by a provider, when available."""

    content: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    raw_metadata: dict[str, object] = Field(default_factory=dict)


class BaseProvider(ABC):
    """Synchronous text completion adapter."""

    @abstractmethod
    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
    ) -> ProviderResponse:
        """Execute a text-only completion."""

    @abstractmethod
    def supports_model(self, model: ModelMetadata) -> bool:
        """Return whether this adapter can execute the model."""

    def _validate_request(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool,
    ) -> None:
        if not self.supports_model(model):
            raise InvalidRequestProviderError("Model is not supported by this provider")
        if not messages or not isinstance(messages, list):
            raise InvalidRequestProviderError("messages must be a nonempty list")
        for message in messages:
            if (
                not isinstance(message, ChatMessage)
                or message.role not in {"system", "user", "assistant"}
                or not isinstance(message.content, str)
            ):
                raise InvalidRequestProviderError(
                    "Only system, user and assistant text messages are supported"
                )
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or not 0 < max_output_tokens <= model.context_window
        ):
            raise InvalidRequestProviderError(
                "max_output_tokens must be positive and within the model context window"
            )
        try:
            valid_timeout = (
                not isinstance(timeout, bool)
                and isinstance(timeout, (int, float))
                and math.isfinite(timeout)
                and timeout > 0
            )
        except OverflowError:
            valid_timeout = False
        if not valid_timeout:
            raise InvalidRequestProviderError("timeout must be positive and finite")
        if not isinstance(requires_structured_output, bool):
            raise InvalidRequestProviderError(
                "requires_structured_output must be a bool"
            )
