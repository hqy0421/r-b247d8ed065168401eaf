"""Tests for downstream rejection propagation between decorated services."""

from __future__ import annotations

from typing import Optional

import pytest

from pyresilience import (
    BulkheadConfig,
    BulkheadFullError,
    CircuitBreakerConfig,
    CircuitOpenError,
    EventType,
    FallbackConfig,
    PropagationConfig,
    RateLimiterConfig,
    RateLimitExceededError,
    ResilienceError,
    ResilienceEvent,
    RetryBudgetConfig,
    RetryConfig,
    ServiceRejectionError,
    TimeoutConfig,
    resilient,
)
from pyresilience._circuit_breaker import CircuitBreaker
from pyresilience._types import CircuitState


class TestPropagationSync:
    def test_circuit_open_rejection_is_wrapped_and_located(self) -> None:
        events: list[ResilienceEvent] = []

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=10),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        def outer() -> str:
            # Raised by a downstream decorated service, not by this breaker
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError) as exc_info:
            outer()

        err = exc_info.value
        assert err.service == "outer"
        assert err.rejection_type == "CircuitOpenError"
        assert err.retry_after is None
        assert isinstance(err.__cause__, CircuitOpenError)
        assert isinstance(err, ResilienceError)
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].error is err
        assert "outer" in propagated[0].detail

    def test_rate_limit_rejection_is_wrapped(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
            propagation=PropagationConfig(),
        )
        def downstream() -> str:
            return "ok"

        @resilient(propagation=PropagationConfig())
        def outer() -> str:
            return downstream()

        assert downstream() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            outer()
        err = exc_info.value
        assert err.service == "downstream"
        assert err.rejection_type == "RateLimitExceededError"
        # The downstream executor tags its own gate rejection, then the outer
        # layer forwards it while keeping the same originating service.
        inner = err.__cause__
        assert isinstance(inner, ServiceRejectionError)
        assert inner.service == "downstream"
        assert isinstance(inner.__cause__, RateLimitExceededError)

    def test_wrapped_rejection_is_not_counted_on_outer_breaker(self) -> None:
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=3),
            propagation=PropagationConfig(),
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        for _ in range(3):
            with pytest.raises(ServiceRejectionError):
                outer()
        # The downstream decision must never move the outer breaker
        assert outer_breaker.state == CircuitState.CLOSED
        assert outer_breaker.failure_count == 0

    def test_count_as_failure_records_on_outer_breaker(self) -> None:
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(count_as_failure=True),
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            outer()
        assert outer_breaker.state == CircuitState.OPEN
        assert outer_breaker.failure_count == 1

    def test_rejection_is_not_retried_by_default(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=4, delay=0.01, jitter=False),
            propagation=PropagationConfig(),
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            outer()
        assert attempts == 1

    def test_retry_rejections_retries_then_propagates(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(retry_rejections=True),
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            outer()
        assert attempts == 3

    def test_retry_rejections_respects_retry_budget(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=0.01, jitter=False),
            retry_budget=RetryBudgetConfig(max_retries=1, refill_rate=0.0001),
            propagation=PropagationConfig(retry_rejections=True),
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            outer()
        # One budget token pays for one retry; the second failure propagates
        assert attempts == 2

    def test_independent_errors_keep_ordinary_handling(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=5),
            propagation=PropagationConfig(),
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise ValueError("my own failure")

        with pytest.raises(ValueError):
            outer()
        assert attempts == 3
        breaker = outer._executor._circuit_breaker  # type: ignore[attr-defined]
        assert breaker.failure_count == 3

    def test_fallback_applies_to_wrapped_rejection(self) -> None:
        @resilient(
            fallback=FallbackConfig(handler="degraded"),
            propagation=PropagationConfig(),
        )
        def outer() -> str:
            raise CircuitOpenError("Circuit breaker is open")

        assert outer() == "degraded"

    def test_fallback_handler_receives_wrapped_rejection(self) -> None:
        seen: list[BaseException] = []

        @resilient(
            fallback=FallbackConfig(handler=seen.append),
            propagation=PropagationConfig(),
        )
        def outer() -> str:
            raise RateLimitExceededError("Rate limit exceeded")

        outer()
        assert isinstance(seen[0], ServiceRejectionError)

    def test_disabled_wrapping_keeps_legacy_behaviour(self) -> None:
        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(wrap_rejections=False),
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(CircuitOpenError):
            outer()

    def test_no_propagation_config_keeps_legacy_behaviour(self) -> None:
        @resilient(retry=RetryConfig(max_attempts=2, delay=0.01, jitter=False))
        def outer() -> None:
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(RateLimitExceededError):
            outer()

    def test_nested_layers_keep_originating_service(self) -> None:
        @resilient(propagation=PropagationConfig())
        def deepest() -> None:
            raise RateLimitExceededError("Rate limit exceeded")

        @resilient(propagation=PropagationConfig())
        def middle() -> None:
            deepest()

        @resilient(propagation=PropagationConfig())
        def outer() -> None:
            middle()

        with pytest.raises(ServiceRejectionError) as exc_info:
            outer()
        assert exc_info.value.service == "deepest"
        assert exc_info.value.rejection_type == "RateLimitExceededError"
        # Every layer re-wraps while keeping the origin; the chain ends at the
        # raw downstream rejection rather than another wrapper.
        chain: list[BaseException] = []
        current: Optional[BaseException] = exc_info.value
        while current is not None:
            chain.append(current)
            current = current.__cause__
        assert all(
            isinstance(node, ServiceRejectionError) and node.service == "deepest"
            for node in chain[:-1]
        )
        assert isinstance(chain[-1], RateLimitExceededError)

    def test_retry_after_hint_survives_nested_layers(self) -> None:
        @resilient(propagation=PropagationConfig())
        def middle() -> None:
            raise ServiceRejectionError("payment-api", CircuitOpenError("open"), retry_after=12.5)

        @resilient(propagation=PropagationConfig())
        def outer() -> None:
            middle()

        with pytest.raises(ServiceRejectionError) as exc_info:
            outer()
        assert exc_info.value.service == "payment-api"
        assert exc_info.value.retry_after == 12.5

    def test_router_alternatives_take_wrapped_rejection(self) -> None:
        @resilient(
            fallback=FallbackConfig(alternatives=[lambda: "backup"]),
            propagation=PropagationConfig(),
        )
        def outer() -> str:
            raise CircuitOpenError("Circuit breaker is open")

        assert outer() == "backup"

    def test_bulkhead_rejection_is_not_wrapped(self) -> None:
        # A BulkheadFullError is an executor-local rejection, not a downstream one
        @resilient(propagation=PropagationConfig())
        def caller() -> None:
            raise BulkheadFullError("Bulkhead full")

        with pytest.raises(BulkheadFullError):
            caller()

    def test_own_open_circuit_gate_rejection_is_tagged_at_source(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        def svc() -> None:
            raise RuntimeError("trip the breaker")

        svc._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(RuntimeError):
            svc()
        with pytest.raises(ServiceRejectionError) as exc_info:
            svc()

        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "CircuitOpenError"
        assert isinstance(err.__cause__, CircuitOpenError)
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].attempt == 0
        assert propagated[0].error is err

    def test_own_rate_limit_gate_rejection_is_tagged_at_source(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
            propagation=PropagationConfig(),
        )
        def svc() -> str:
            return "ok"

        assert svc() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            svc()
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "RateLimitExceededError"
        assert isinstance(err.__cause__, RateLimitExceededError)

    def test_own_weighted_rate_limit_gate_rejection_is_tagged_at_source(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0, cost=lambda _n: 1.0),
            propagation=PropagationConfig(),
        )
        def svc(n: int) -> str:
            return "ok"

        assert svc(1) == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            svc(1)
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "RateLimitExceededError"
        assert isinstance(err.__cause__, RateLimitExceededError)

    def test_source_wrapped_gate_rejection_uses_local_fallback(self) -> None:
        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            fallback=FallbackConfig(
                handler=lambda exc: f"handled {type(exc).__name__}",
                fallback_on=(ServiceRejectionError,),
            ),
        )
        def svc() -> str:
            raise RuntimeError("trip the breaker")

        with pytest.raises(RuntimeError):
            svc()
        # Breaker is now open; the gate rejection must reach the fallback wrapped
        assert svc() == "handled ServiceRejectionError"

    def test_registry_name_is_the_service_identity_of_own_rejections(self) -> None:
        from pyresilience import ResilienceConfig, ResilienceRegistry

        registry = ResilienceRegistry()
        registry.register(
            "downstream-service",
            ResilienceConfig(
                rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
                propagation=PropagationConfig(),
            ),
        )
        registry.register(
            "upstream-service",
            ResilienceConfig(propagation=PropagationConfig()),
        )

        @registry.decorator("downstream-service")
        def downstream() -> str:
            return "ok"

        @registry.decorator("upstream-service")
        def upstream() -> str:
            return downstream()

        assert downstream() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            upstream()
        # Every wrapper in the chain names the registry name of the origin
        cur: BaseException = exc_info.value
        services: list[str] = []
        while isinstance(cur, ServiceRejectionError):
            services.append(cur.service)
            next_exc = cur.__cause__
            assert next_exc is not None
            cur = next_exc
        assert services == ["downstream-service", "downstream-service"]
        assert isinstance(cur, RateLimitExceededError)

    def test_retry_breaker_recheck_rejection_is_tagged_at_source(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        def svc() -> None:
            raise ValueError("first failure opens the breaker")

        svc._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError) as exc_info:
            svc()
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "CircuitOpenError"
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        # The recheck happens before the second attempt
        assert propagated[0].attempt == 2

    def test_event_carries_attempt_number(self) -> None:
        events: list[ResilienceEvent] = []

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(retry_rejections=True),
            listeners=[events.append],
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            outer()
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].attempt == 3

    def test_count_as_failure_emits_circuit_open_on_direct_path(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(count_as_failure=True),
            listeners=[events.append],
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            outer()
        assert any(e.event_type is EventType.CIRCUIT_OPEN for e in events)

    def test_count_and_retry_together_records_every_attempt(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3))

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=3),
            propagation=PropagationConfig(count_as_failure=True, retry_rejections=True),
            listeners=[events.append],
        )
        def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            outer()
        assert outer_breaker.state == CircuitState.OPEN
        assert any(e.event_type is EventType.CIRCUIT_OPEN for e in events)

    def test_retry_rejections_releases_and_reacquires_bulkhead(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            bulkhead=BulkheadConfig(max_concurrent=1),
            propagation=PropagationConfig(retry_rejections=True),
        )
        def outer() -> None:
            nonlocal calls
            calls += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            outer()
        assert calls == 3

    def test_retry_rejections_budget_exhaustion_still_propagates(self) -> None:
        events: list[ResilienceEvent] = []
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=0.01, jitter=False),
            retry_budget=RetryBudgetConfig(max_retries=1, refill_rate=0.0001),
            propagation=PropagationConfig(retry_rejections=True),
            listeners=[events.append],
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            outer()
        assert attempts == 2
        assert any(
            e.event_type is EventType.RETRY_EXHAUSTED and e.detail == "retry budget exhausted"
            for e in events
        )

    def test_retry_rejections_stops_when_total_deadline_cannot_cover_delay(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=4, delay=0.2, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=0.05),
            propagation=PropagationConfig(retry_rejections=True),
        )
        def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            outer()
        assert attempts == 1


class TestPropagationAsync:
    async def test_circuit_open_rejection_is_wrapped_and_located(self) -> None:
        events: list[ResilienceEvent] = []

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=10),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError) as exc_info:
            await outer()
        assert exc_info.value.service == "outer"
        assert exc_info.value.rejection_type == "CircuitOpenError"
        assert isinstance(exc_info.value.__cause__, CircuitOpenError)
        assert any(e.event_type is EventType.REJECTION_PROPAGATED for e in events)

    async def test_rate_limit_rejection_is_wrapped(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
            propagation=PropagationConfig(),
        )
        async def downstream() -> str:
            return "ok"

        @resilient(propagation=PropagationConfig())
        async def outer() -> str:
            return await downstream()

        assert await downstream() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            await outer()
        err = exc_info.value
        assert err.service == "downstream"
        assert err.rejection_type == "RateLimitExceededError"
        inner = err.__cause__
        assert isinstance(inner, ServiceRejectionError)
        assert inner.service == "downstream"
        assert isinstance(inner.__cause__, RateLimitExceededError)

    async def test_wrapped_rejection_is_not_counted_on_outer_breaker(self) -> None:
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=3),
            propagation=PropagationConfig(),
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        for _ in range(3):
            with pytest.raises(ServiceRejectionError):
                await outer()
        assert outer_breaker.state == CircuitState.CLOSED
        assert outer_breaker.failure_count == 0

    async def test_count_as_failure_records_on_outer_breaker(self) -> None:
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(count_as_failure=True),
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert outer_breaker.state == CircuitState.OPEN

    async def test_rejection_is_not_retried_by_default(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=4, delay=0.01, jitter=False),
            propagation=PropagationConfig(),
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert attempts == 1

    async def test_retry_rejections_retries_then_propagates(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(retry_rejections=True),
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert attempts == 3

    async def test_retry_rejections_respects_retry_budget(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=0.01, jitter=False),
            retry_budget=RetryBudgetConfig(max_retries=1, refill_rate=0.0001),
            propagation=PropagationConfig(retry_rejections=True),
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert attempts == 2

    async def test_independent_errors_keep_ordinary_handling(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=5),
            propagation=PropagationConfig(),
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise ValueError("my own failure")

        with pytest.raises(ValueError):
            await outer()
        assert attempts == 3
        breaker = outer._executor._circuit_breaker  # type: ignore[attr-defined]
        assert breaker.failure_count == 3

    async def test_fallback_applies_to_wrapped_rejection(self) -> None:
        @resilient(
            fallback=FallbackConfig(handler="degraded"),
            propagation=PropagationConfig(),
        )
        async def outer() -> str:
            raise CircuitOpenError("Circuit breaker is open")

        assert await outer() == "degraded"

    async def test_nested_layers_keep_originating_service(self) -> None:
        @resilient(propagation=PropagationConfig())
        async def deepest() -> None:
            raise RateLimitExceededError("Rate limit exceeded")

        @resilient(propagation=PropagationConfig())
        async def middle() -> None:
            await deepest()

        @resilient(propagation=PropagationConfig())
        async def outer() -> None:
            await middle()

        with pytest.raises(ServiceRejectionError) as exc_info:
            await outer()
        assert exc_info.value.service == "deepest"
        chain: list[BaseException] = []
        current: Optional[BaseException] = exc_info.value
        while current is not None:
            chain.append(current)
            current = current.__cause__
        assert all(
            isinstance(node, ServiceRejectionError) and node.service == "deepest"
            for node in chain[:-1]
        )
        assert isinstance(chain[-1], RateLimitExceededError)

    async def test_router_alternatives_take_wrapped_rejection(self) -> None:
        @resilient(
            fallback=FallbackConfig(alternatives=[lambda: "backup"]),
            propagation=PropagationConfig(),
        )
        async def outer() -> str:
            raise CircuitOpenError("Circuit breaker is open")

        assert await outer() == "backup"

    async def test_disabled_wrapping_keeps_legacy_behaviour(self) -> None:
        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(wrap_rejections=False),
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(CircuitOpenError):
            await outer()

    async def test_event_carries_attempt_number(self) -> None:
        events: list[ResilienceEvent] = []

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            propagation=PropagationConfig(retry_rejections=True),
            listeners=[events.append],
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            await outer()
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].attempt == 3

    async def test_count_as_failure_emits_circuit_open_on_direct_path(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(count_as_failure=True),
            listeners=[events.append],
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert any(e.event_type is EventType.CIRCUIT_OPEN for e in events)

    async def test_count_and_retry_together_records_every_attempt(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=3))

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=3),
            propagation=PropagationConfig(count_as_failure=True, retry_rejections=True),
            listeners=[events.append],
        )
        async def outer() -> None:
            raise CircuitOpenError("Circuit breaker is open")

        outer._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert outer_breaker.state == CircuitState.OPEN
        assert any(e.event_type is EventType.CIRCUIT_OPEN for e in events)

    async def test_retry_rejections_releases_and_reacquires_bulkhead(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            bulkhead=BulkheadConfig(max_concurrent=1),
            propagation=PropagationConfig(retry_rejections=True),
        )
        async def outer() -> None:
            nonlocal calls
            calls += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert calls == 3

    async def test_retry_rejections_budget_exhaustion_still_propagates(self) -> None:
        events: list[ResilienceEvent] = []
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=0.01, jitter=False),
            retry_budget=RetryBudgetConfig(max_retries=1, refill_rate=0.0001),
            propagation=PropagationConfig(retry_rejections=True),
            listeners=[events.append],
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise RateLimitExceededError("Rate limit exceeded")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert attempts == 2
        assert any(
            e.event_type is EventType.RETRY_EXHAUSTED and e.detail == "retry budget exhausted"
            for e in events
        )

    async def test_retry_rejections_stops_when_total_deadline_cannot_cover_delay(self) -> None:
        attempts = 0

        @resilient(
            retry=RetryConfig(max_attempts=4, delay=0.2, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=0.05),
            propagation=PropagationConfig(retry_rejections=True),
        )
        async def outer() -> None:
            nonlocal attempts
            attempts += 1
            raise CircuitOpenError("Circuit breaker is open")

        with pytest.raises(ServiceRejectionError):
            await outer()
        assert attempts == 1

    async def test_own_open_circuit_gate_rejection_is_tagged_at_source(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        async def svc() -> None:
            raise RuntimeError("trip the breaker")

        svc._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(RuntimeError):
            await svc()
        with pytest.raises(ServiceRejectionError) as exc_info:
            await svc()

        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "CircuitOpenError"
        assert isinstance(err.__cause__, CircuitOpenError)
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].attempt == 0
        assert propagated[0].error is err

    async def test_own_rate_limit_gate_rejection_is_tagged_at_source(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
            propagation=PropagationConfig(),
        )
        async def svc() -> str:
            return "ok"

        assert await svc() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            await svc()
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "RateLimitExceededError"
        assert isinstance(err.__cause__, RateLimitExceededError)

    async def test_own_weighted_rate_limit_gate_rejection_is_tagged_at_source(self) -> None:
        @resilient(
            rate_limiter=RateLimiterConfig(max_calls=1, period=60.0, cost=lambda _n: 1.0),
            propagation=PropagationConfig(),
        )
        async def svc(n: int) -> str:
            return "ok"

        assert await svc(1) == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            await svc(1)
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "RateLimitExceededError"
        assert isinstance(err.__cause__, RateLimitExceededError)

    async def test_source_wrapped_gate_rejection_uses_local_fallback(self) -> None:
        @resilient(
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            fallback=FallbackConfig(
                handler=lambda exc: f"handled {type(exc).__name__}",
                fallback_on=(ServiceRejectionError,),
            ),
        )
        async def svc() -> str:
            raise RuntimeError("trip the breaker")

        with pytest.raises(RuntimeError):
            await svc()
        assert await svc() == "handled ServiceRejectionError"

    async def test_registry_name_is_the_service_identity_of_own_rejections(self) -> None:
        from pyresilience import ResilienceConfig, ResilienceRegistry

        registry = ResilienceRegistry()
        registry.register(
            "downstream-service",
            ResilienceConfig(
                rate_limiter=RateLimiterConfig(max_calls=1, period=60.0),
                propagation=PropagationConfig(),
            ),
        )
        registry.register(
            "upstream-service",
            ResilienceConfig(propagation=PropagationConfig()),
        )

        @registry.decorator("downstream-service")
        async def downstream() -> str:
            return "ok"

        @registry.decorator("upstream-service")
        async def upstream() -> str:
            return await downstream()

        assert await downstream() == "ok"
        with pytest.raises(ServiceRejectionError) as exc_info:
            await upstream()
        cur: BaseException = exc_info.value
        services: list[str] = []
        while isinstance(cur, ServiceRejectionError):
            services.append(cur.service)
            next_exc = cur.__cause__
            assert next_exc is not None
            cur = next_exc
        assert services == ["downstream-service", "downstream-service"]
        assert isinstance(cur, RateLimitExceededError)

    async def test_retry_breaker_recheck_rejection_is_tagged_at_source(self) -> None:
        events: list[ResilienceEvent] = []
        outer_breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
            propagation=PropagationConfig(),
            listeners=[events.append],
        )
        async def svc() -> None:
            raise ValueError("first failure opens the breaker")

        svc._executor._circuit_breaker = outer_breaker  # type: ignore[attr-defined]

        with pytest.raises(ServiceRejectionError) as exc_info:
            await svc()
        err = exc_info.value
        assert err.service == "svc"
        assert err.rejection_type == "CircuitOpenError"
        propagated = [e for e in events if e.event_type is EventType.REJECTION_PROPAGATED]
        assert len(propagated) == 1
        assert propagated[0].attempt == 2


class TestPropagationContracts:
    def test_service_rejection_error_is_resilience_error(self) -> None:
        err = ServiceRejectionError("svc", CircuitOpenError("open"))
        assert isinstance(err, ResilienceError)
        assert "svc" in str(err)

    def test_default_config_wraps_but_never_counts_or_retries(self) -> None:
        config = PropagationConfig()
        assert config.wrap_rejections is True
        assert config.count_as_failure is False
        assert config.retry_rejections is False

    def test_event_type_value(self) -> None:
        assert EventType.REJECTION_PROPAGATED.value == "rejection_propagated"

    def test_public_surface_exports(self) -> None:
        import pyresilience

        assert "ServiceRejectionError" in pyresilience.__all__
        assert "PropagationConfig" in pyresilience.__all__
        assert pyresilience.ServiceRejectionError is ServiceRejectionError
        assert pyresilience.PropagationConfig is PropagationConfig
