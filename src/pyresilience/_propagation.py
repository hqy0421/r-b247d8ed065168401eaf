"""Propagation of rejections already decided by a downstream decorated service.

An operation can call several decorated external services in turn. When one of
them rejects the call itself (its own circuit breaker is open or its rate
limiter is full), the rejection is already classified and attributed. The
helpers here let the outer executor forward it as a locatable
``ServiceRejectionError`` instead of recording it again as its own backend
failure. Shared by the sync and the async executor so the rules stay identical.
"""

from __future__ import annotations

from typing import Optional

from pyresilience._exceptions import (
    CircuitOpenError,
    RateLimitExceededError,
    ServiceRejectionError,
)

# Rejections a downstream service can confirm about itself. An already wrapped
# ServiceRejectionError is included so several decorated layers keep forwarding
# the same origin instead of dropping back to ordinary exception handling.
DOWNSTREAM_REJECTIONS = (CircuitOpenError, RateLimitExceededError, ServiceRejectionError)


def _retry_after_hint(exc: BaseException) -> Optional[float]:
    """Recoverability hint in seconds carried by the rejection, if it has one.

    A hint only exists when the rejection already carried it (for example a
    ``ServiceRejectionError`` built from a server ``Retry-After`` value); plain
    circuit-open and rate-limit rejections carry none.
    """
    if isinstance(exc, ServiceRejectionError):
        return exc.retry_after
    return None


def _originating_service(exc: BaseException) -> str:
    """The service that first classified the rejection."""
    if isinstance(exc, ServiceRejectionError):
        return exc.service
    return ""


def wrap_downstream_rejection(exc: BaseException, func_name: str) -> ServiceRejectionError:
    """Wrap a confirmed downstream rejection for the caller of *func_name*.

    An already wrapped rejection is re-wrapped for the current layer while
    keeping the originating service and its hint, so every layer can locate the
    original cause without double classification.
    """
    service = _originating_service(exc) or func_name
    return ServiceRejectionError(service, exc, _retry_after_hint(exc))


def wrap_own_rejection(exc: BaseException, service: str) -> ServiceRejectionError:
    """Wrap a rejection this executor raised itself about its own service.

    Used at the pre-call circuit-breaker / rate-limiter gates so the rejection
    already carries its owning service when it escapes into a caller. A raw
    rejection is attributed to *service*; an already wrapped one keeps its
    origin (defensive; the gates normally raise fresh, raw rejections).
    """
    origin = _originating_service(exc) or service
    return ServiceRejectionError(origin, exc, _retry_after_hint(exc))
