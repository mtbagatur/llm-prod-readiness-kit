"""Timeouts, retries, a fallback model and a circuit breaker around the chat model.

Order of routes: primary model, then CHAT_FALLBACK_MODEL if set. For each route:
- fast transient errors (connection, 429, 5xx) are retried with exponential backoff and jitter;
- a timeout moves straight to the next route, so a hung provider can't use up the fallback's time;
- other errors (auth, unknown model) skip straight to the next route;
- bad requests (e.g. context too long) are raised at once, because no retry or other model will fix the input;
- after BREAKER_FAILURES failed requests in a row the route is skipped for BREAKER_COOLDOWN_S,
  so a dead provider costs one fast skip instead of a full timeout on every request.
Everything shares one REQUEST_DEADLINE_S budget, so retries can never make a request hang.
"""
import random
import threading
import time
from dataclasses import dataclass

import litellm
from opentelemetry import trace

from app import llm
from app.config import settings

RETRYABLE = (
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.RateLimitError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
)


class AllRoutesFailed(Exception):
    """Every model route failed or was skipped; the API turns this into 503 + Retry-After."""


@dataclass(frozen=True)
class Route:
    model: str
    api_base: str | None = None


class CircuitBreaker:
    def __init__(self, failures: int, cooldown_s: float, clock=time.monotonic):
        self.failures, self.cooldown_s, self.clock = failures, cooldown_s, clock
        self.count = 0
        self.opened_at: float | None = None
        self.lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "open" if self.clock() - self.opened_at < self.cooldown_s else "half-open"

    def allow(self) -> bool:
        """Closed: yes. Open: no. Half-open (cooldown over): let one trial request through."""
        with self.lock:
            if self.state != "half-open":
                return self.state == "closed"
            self.opened_at = self.clock()  # further requests wait for the trial's result
            return True

    def record(self, ok: bool) -> None:
        with self.lock:
            if ok:
                self.count, self.opened_at = 0, None
                return
            self.count += 1
            if self.count >= self.failures:
                self.opened_at = self.clock()


class Gateway:
    def __init__(self, routes: list[Route], timeout_s: float, retries: int, deadline_s: float,
                 breaker_failures: int, breaker_cooldown_s: float, sleep=time.sleep, clock=time.monotonic):
        self.routes, self.timeout_s, self.retries, self.deadline_s = routes, timeout_s, retries, deadline_s
        self.breakers = [CircuitBreaker(breaker_failures, breaker_cooldown_s, clock) for _ in routes]
        self.sleep, self.clock = sleep, clock
        self.stats = {"requests": 0, "fallbacks": 0, "model_calls": 0, "failed": 0}
        self.stats_lock = threading.Lock()

    def _count(self, **increments: int) -> None:
        with self.stats_lock:
            for key, n in increments.items():
                self.stats[key] += n

    @classmethod
    def from_settings(cls, first: Route | None = None, **overrides) -> "Gateway":
        """Primary model, then CHAT_FALLBACK_MODEL. `first` puts another route in front (the small model:
        if it is down, the request is served by the primary instead of failing)."""
        routes = [first] if first else []
        routes.append(Route(settings.chat_model, settings.chat_api_base))
        if settings.chat_fallback_model:
            routes.append(Route(settings.chat_fallback_model, settings.chat_fallback_api_base))
        config = dict(timeout_s=settings.chat_timeout_s, retries=settings.chat_retries,
                      deadline_s=settings.request_deadline_s, breaker_failures=settings.breaker_failures,
                      breaker_cooldown_s=settings.breaker_cooldown_s)
        return cls(routes, **(config | overrides))

    def backoff(self, attempt: int) -> float:
        return 0.5 * 2**attempt + random.uniform(0, 0.25)

    def complete(self, messages: list[dict], max_tokens: int = 400) -> llm.Completion:
        span = trace.get_current_span()
        deadline = self.clock() + self.deadline_s
        attempts, errors = 0, []

        for index, (route, breaker) in enumerate(zip(self.routes, self.breakers)):
            if not breaker.allow():
                errors.append(f"{route.model}: circuit open")
                continue
            tried = 0
            for attempt in range(self.retries + 1):
                remaining = deadline - self.clock()
                if remaining <= 0:
                    errors.append(f"{route.model}: deadline exceeded")
                    break
                attempts, tried = attempts + 1, tried + 1
                try:
                    result = llm.complete(messages, max_tokens, model=route.model, api_base=route.api_base,
                                          timeout=min(self.timeout_s, remaining))
                except litellm.BadRequestError:
                    raise
                except litellm.Timeout:
                    # A hung provider will likely hang again; retrying it would spend the whole deadline
                    # and leave nothing for the fallback (found in the outage drill).
                    errors.append(f"{route.model}: Timeout")
                    break
                except RETRYABLE as exc:
                    errors.append(f"{route.model}: {type(exc).__name__}")
                    if attempt < self.retries:
                        self.sleep(min(self.backoff(attempt), max(0.0, deadline - self.clock())))
                    continue
                except Exception as exc:  # auth, unknown model, ...: retrying the same route won't help
                    errors.append(f"{route.model}: {type(exc).__name__}")
                    break
                breaker.record(True)
                self._count(requests=1, model_calls=attempts, fallbacks=int(index > 0))
                span.set_attribute("gateway.model", route.model)
                span.set_attribute("gateway.attempts", attempts)
                span.set_attribute("gateway.fallback", index > 0)
                if errors:
                    span.set_attribute("gateway.errors", errors)
                return result
            if tried:  # a route that never got a turn (deadline already spent) did not fail
                breaker.record(False)

        self._count(requests=1, model_calls=attempts, failed=1)
        span.set_attribute("gateway.attempts", attempts)
        span.set_attribute("gateway.errors", errors)
        raise AllRoutesFailed("; ".join(errors) or "no routes")


default = Gateway.from_settings()
# Cheap route for confident lookups (app/cost.py decides which requests use it); None when SMALL_MODEL is unset.
small = Gateway.from_settings(Route(settings.small_model, settings.small_api_base)) if settings.small_model else None
