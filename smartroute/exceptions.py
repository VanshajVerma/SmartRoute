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
    """A validation threshold was not met and no permitted escalation remains.

    ``content`` is the highest-scoring rejected answer. It is not part of the
    error message, so it does not reach logs unless the caller puts it there.
    """

    def __init__(
        self,
        message: str,
        request_id: str,
        attempts: list["ExecutionAttempt"],
        content: str | None = None,
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.attempts = attempts
        self.content = content
