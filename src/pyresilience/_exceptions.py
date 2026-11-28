"""Exception hierarchy for pyresilience.

All rejection errors inherit from ResilienceError, allowing users to catch
any pyresilience-specific rejection with a single except clause.
"""

from __future__ import annotations

from typing import Optional


class ResilienceError(Exception):
    """Base for all pyresilience errors."""


class CircuitOpenError(ResilienceError):
    """Raised when the circuit breaker is open and rejecting requests."""


class BulkheadFullError(ResilienceError):
    """Raised when the bulkhead has no available slots."""


class RateLimitExceededError(ResilienceError):
    """Raised when a call is rejected by the rate limiter."""


class ServiceRejectionError(ResilienceError):
    """A rejection already decided by a downstream decorated service.

    Raised by an executor with ``PropagationConfig(wrap_rejections=True)`` when
    the wrapped function propagates a downstream ``CircuitOpenError`` or
    ``RateLimitExceededError`` (including a previously wrapped one). The
    original rejection stays on ``__cause__`` and the attributes below identify
    the service that made the decision, so callers can attribute the failure
    instead of re-interpreting it as their own backend failure.

    Attributes:
        service: Name of the decorated function (or registry name) whose
            executor produced the rejection.
        rejection_type: Class name of the original rejection exception.
        retry_after: Recoverability hint in seconds when the downstream
            rejection carries one, else None.
    """

    service: str
    rejection_type: str
    retry_after: Optional[float]

    def __init__(
        self,
        service: str,
        cause: BaseException,
        retry_after: Optional[float] = None,
    ) -> None:
        self.service = service
        # Keep the original rejection's classification across wrapper layers
        rejection_type: str
        if isinstance(cause, ServiceRejectionError):
            rejection_type = cause.rejection_type
        else:
            rejection_type = type(cause).__name__
        self.rejection_type = rejection_type
        self.retry_after = retry_after
        super().__init__(f"service '{service}' rejected the call: {rejection_type}: {cause}")
        self.__cause__ = cause


class ResilienceTimeoutError(ResilienceError, TimeoutError):
    """Raised when a call exceeds its timeout.

    Inherits from both ResilienceError and TimeoutError for backward
    compatibility with code that catches TimeoutError.
    """
