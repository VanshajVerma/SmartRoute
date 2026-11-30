"""Errors exposed by SmartRoute."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smartroute.core.schemas import ExecutionAttempt


class SmartRouteError(Exception):
    """Base class for SmartRoute errors."""


class ConfigurationError(SmartRouteError):
    """The supplied configuration cannot be loaded or validated."""


class NoEligibleModelError(SmartRouteError, ValueError):
    """No configured model satisfies the routing constraints."""


class ValidationFailedError(SmartRouteError):
    """A validation threshold was not met and no permitted escalation remains."""

    def __init__(
        self, message: str, request_id: str, attempts: list["ExecutionAttempt"]
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.attempts = attempts
