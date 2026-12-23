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
)

__version__ = version("smartroute")

__all__ = [
    "BaseProvider",
    "ChatMessage",
    "CompletionResponse",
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
    "ValidationFailedError",
    "__version__",
    "load_config",
]
