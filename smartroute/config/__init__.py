"""Configuration loading and validation."""

from smartroute.config.loader import load_config
from smartroute.config.schemas import SmartRouteConfig

__all__ = ["SmartRouteConfig", "load_config"]
