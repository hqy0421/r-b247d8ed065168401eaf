# Propagation of Downstream Rejections

An operation often calls several decorated external services in turn. Each
layer's executor interprets exceptions with its own config and records its own
breaker and retry state. When a downstream service rejects the call itself —
its own circuit breaker is open or its own rate limiter is full — that
rejection is already classified and attributed. Counting it again at every
layer inflates the outer services' breakers and hides where the decision was
made.

`PropagationConfig` makes confirmed downstream rejections travel upstream with
their origin attached, while leaving genuinely independent upstream errors on
the ordinary rules.

## Quick Start

```python
from pyresilience import (
    resilient, PropagationConfig, ServiceRejectionError,
    CircuitBreakerConfig, RateLimiterConfig,
)

@resilient(
    rate_limiter=RateLimiterConfig(max_calls=100, period=60.0),
    propagation=PropagationConfig(),
)
def inventory_service(sku: str) -> dict:
    ...

@resilient(
    circuit_breaker=CircuitBreakerConfig(failure_threshold=5),
    propagation=PropagationConfig(),
)
def place_order(sku: str) -> dict:
    # When inventory_service is rate-limited, its RateLimitExceededError
    # reaches place_order as a locatable ServiceRejectionError.
    return inventory_service(sku)

try:
    place_order("WIDGET-1")
except ServiceRejectionError as exc:
    print(exc.service)         # "inventory_service"
    print(exc.rejection_type)  # "RateLimitExceededError"
    print(exc.retry_after)     # hint in seconds, or None
    raise  # __cause__ holds the original rejection
```

Without `PropagationConfig` (or with `wrap_rejections=False`) nothing changes:
a downstream rejection is handled exactly like any other exception, preserving
the pre-0.6.0 behaviour.

## The Wrapped Error

`ServiceRejectionError` is a `ResilienceError` with:

| Attribute | Meaning |
|---|---|
| `service` | Name of the decorated function (or registry name) whose executor first classified the rejection |
| `rejection_type` | Class name of the original rejection (`CircuitOpenError` or `RateLimitExceededError`), kept stable through every wrapper layer |
| `retry_after` | Recoverability hint in seconds when the rejection carries one, else `None` |
| `__cause__` | The rejection from the layer immediately below; following the chain reaches the original error |

When several decorated layers propagate the same failure, each layer re-wraps
it but keeps the originating `service` and `rejection_type`, so the final
caller can always locate the source while the full chain stays inspectable.

## Where the Service Name Comes From

A rejection is tagged at its source, not only at the first outer layer. When
propagation is enabled, an executor's own pre-call gates — an open circuit
breaker, a full rate limiter (plain or weighted), and the circuit-breaker
recheck before a retry attempt — raise `ServiceRejectionError` naming the
service that decided the rejection. That means a decorated callee's gate
rejection already carries its identity before its caller ever sees it.

The service label is the registry name when the executor belongs to a
`ResilienceRegistry` (so `@registry.decorator("payment-api")` tags its own
rejections with `"payment-api"`), otherwise the decorated function's
`__name__`. Every layer that forwards the rejection afterwards keeps that
origin unchanged.

## Explicit Switches

| Field | Default | Effect |
|---|---|---|
| `wrap_rejections` | `True` | Re-raise downstream circuit-open and rate-limit rejections as `ServiceRejectionError`. Set `False` to disable the whole feature. |
| `count_as_failure` | `False` | Record the propagated rejection on this executor's circuit breaker. The default protects the rule that one classified failure is counted once, at the service that decided it. |
| `retry_rejections` | `False` | Retry the propagated rejection through this executor's normal retry path (retry budget, backoff and the overall deadline still apply). The default forwards a confirmed rejection immediately. |

```python
PropagationConfig(
    wrap_rejections=True,
    count_as_failure=False,   # the downstream breaker owns this failure
    retry_rejections=False,   # a confirmed rejection is not retried here
)
```

## Retries, Fallbacks and Events

- **Retry budget and deadline still apply.** When `retry_rejections=True`,
  every retry acquires a budget token and respects `RetryConfig` backoff and
  the `TimeoutConfig` overall deadline; an exhausted budget or a deadline that
  cannot cover the next wait ends the call with the wrapped rejection.
- **Fallback still works.** A plain handler, alternatives and the cooldown
  router all accept the wrapped error; the handler receives the
  `ServiceRejectionError` so it can branch on `service` or `rejection_type`.
- **One event per propagation.** `EventType.REJECTION_PROPAGATED` carries the
  wrapped error and a detail naming the originating service. It is a terminal
  event for `MetricsCollector` latency tracking.
- **Only confirmed downstream rejections are wrapped.** A
  `BulkheadFullError` raised inside the wrapped function, a user exception or
  any other error keeps its existing retry, breaker and fallback handling.
- **Sync and async behave identically.** The same rules apply to ordinary
  functions and coroutine functions.
