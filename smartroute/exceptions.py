"""Errors exposed by SmartRoute."""


class SmartRouteError(Exception):
    """Base class for SmartRoute errors."""


class ConfigurationError(SmartRouteError):
    """The supplied configuration cannot be loaded or validated."""


class NoEligibleModelError(SmartRouteError, ValueError):
    """No configured model satisfies the routing constraints."""
