"""Provider-independent entry point for dry-run routing."""

from pathlib import Path

from pydantic import TypeAdapter

from smartroute.config import SmartRouteConfig, load_config
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import ChatMessage, RoutingDecision
from smartroute.core.selector import select_model
from smartroute.models.registry import ModelRegistry

_messages_adapter = TypeAdapter(list[ChatMessage])


class SmartRouter:
    """Analyze and route requests without requiring a provider connection."""

    def __init__(self, config: SmartRouteConfig) -> None:
        """Create a router from validated configuration."""
        self.config = config
        self.registry = ModelRegistry(config.models)

    @classmethod
    def from_config(cls, path: str | Path) -> "SmartRouter":
        """Load a router from a YAML configuration file."""
        return cls(load_config(path))

    def route(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        *,
        requires_tool_use: bool = False,
        requires_structured_output: bool = False,
        requires_multimodal: bool = False,
    ) -> RoutingDecision:
        """Return an explainable decision without calling any provider."""
        validated = _messages_adapter.validate_python(messages)
        if not validated:
            raise ValueError("messages must not be empty")
        context_window = max(model.context_window for model in self.config.models)
        analysis = analyze(
            validated,
            self.config.router.complexity.to_engine_config(),
            context_window=context_window,
            requires_tool_use=requires_tool_use,
            requires_structured_output=requires_structured_output,
            requires_multimodal=requires_multimodal,
        )
        return select_model(
            analysis,
            self.registry,
            self.config.router.constraints,
            objective=self.config.router.objective,
        )
