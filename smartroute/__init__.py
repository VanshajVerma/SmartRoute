"""Explainable, provider-independent model routing."""

from importlib.metadata import version

from smartroute.config import SmartRouteConfig, load_config
from smartroute.core.router import SmartRouter
from smartroute.core.schemas import (
    ChatMessage,
    CompletionResponse,
    RoutingConstraints,
    RoutingDecision,
)
from smartroute.core.streaming import AsyncCompletionStream, CompletionStream
from smartroute.exceptions import (
    ConfigurationError,
    NoEligibleModelError,
    SmartRouteError,
    ValidationFailedError,
)
from smartroute.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderResponse,
    RecoverableProviderError,
    StreamChunk,
)

__version__ = version("smartroute")

__all__ = [
    "AsyncCompletionStream",
    "BaseProvider",
    "ChatMessage",
    "CompletionResponse",
    "CompletionStream",
    "ConfigurationError",
    "NoEligibleModelError",
    "ProviderError",
    "ProviderResponse",
    "RecoverableProviderError",
    "RoutingConstraints",
    "RoutingDecision",
    "SmartRouteConfig",
    "SmartRouteError",
    "SmartRouter",
    "StreamChunk",
    "ValidationFailedError",
    "__version__",
    "load_config",
]
