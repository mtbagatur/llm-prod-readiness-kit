import litellm
import pytest

from app import llm
from app.gateway import AllRoutesFailed, CircuitBreaker, Gateway, Route

MESSAGES = [{"role": "user", "content": "hi"}]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def ok(model):
    return llm.Completion(f"answer from {model}", model, 1, 1, 0.0)


def timeout(model):
    return litellm.Timeout("timed out", model=model, llm_provider="openai")


def make_gateway(clock, **overrides):
    config = dict(timeout_s=10, retries=2, deadline_s=25, breaker_failures=3, breaker_cooldown_s=30)
    routes = [Route("primary"), Route("fallback")]
    return Gateway(routes, **(config | overrides), sleep=clock.sleep, clock=clock)


@pytest.fixture
def calls(monkeypatch):
    """Record every model call; `calls.script[model]` is a list of outcomes (exception or 'ok') to replay."""
    class Calls(list):
        script: dict = {}

    recorded = Calls()
    recorded.script = {}

    def fake_complete(messages, max_tokens=400, model=None, api_base=None, timeout=None):
        recorded.append((model, timeout))
        outcome = recorded.script.get(model, ["ok"])
        outcome = outcome.pop(0) if len(outcome) > 1 else outcome[0]
        if isinstance(outcome, Exception):
            raise outcome
        return ok(model)

    monkeypatch.setattr(llm, "complete", fake_complete)
    return recorded


def test_retries_transient_errors_then_succeeds(calls):
    clock = FakeClock()
    calls.script["primary"] = [litellm.InternalServerError("oops", llm_provider="openai", model="primary"), "ok"]

    result = make_gateway(clock).complete(MESSAGES)

    assert result.model == "primary"
    assert [m for m, _ in calls] == ["primary", "primary"]
    assert 0.5 <= clock.now <= 0.75  # one backoff with jitter


def test_falls_back_when_primary_keeps_failing(calls):
    calls.script["primary"] = [litellm.ServiceUnavailableError("down", llm_provider="openai", model="primary")]

    result = make_gateway(FakeClock()).complete(MESSAGES)

    assert result.model == "fallback"
    assert [m for m, _ in calls] == ["primary"] * 3 + ["fallback"]


def test_auth_errors_skip_retries(calls):
    calls.script["primary"] = [litellm.AuthenticationError("bad key", llm_provider="openai", model="primary")]

    assert make_gateway(FakeClock()).complete(MESSAGES).model == "fallback"
    assert [m for m, _ in calls] == ["primary", "fallback"]


def test_bad_requests_are_not_retried_or_rerouted(calls):
    calls.script["primary"] = [litellm.BadRequestError("context too long", model="primary", llm_provider="openai")]

    with pytest.raises(litellm.BadRequestError):
        make_gateway(FakeClock()).complete(MESSAGES)
    assert len(calls) == 1


def hanging_provider(calls, clock):
    def complete(messages, max_tokens=400, model=None, api_base=None, timeout=None):
        calls.append((model, timeout))
        clock.now += timeout  # the provider used the whole timeout
        raise litellm.Timeout("timed out", model=model, llm_provider="openai")
    return complete


def test_hung_primary_leaves_time_for_the_fallback(calls, monkeypatch):
    """Regression from the outage drill: retrying timeouts used the whole deadline on the primary."""
    clock = FakeClock()
    hang = hanging_provider(calls, clock)
    monkeypatch.setattr(llm, "complete", lambda m, t=400, model=None, **kw: (
        hang(m, t, model=model, **kw) if model == "primary" else ok(model)))

    result = make_gateway(clock, timeout_s=5, deadline_s=15).complete(MESSAGES)

    assert result.model == "fallback"
    assert [m for m, _ in calls] == ["primary"]  # one timeout, no retries of a hung provider


def test_deadline_caps_every_attempt(calls, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(llm, "complete", hanging_provider(calls, clock))

    with pytest.raises(AllRoutesFailed):
        make_gateway(clock, deadline_s=12).complete(MESSAGES)

    assert clock.now <= 12.0
    assert calls == [("primary", 10), ("fallback", 2)]  # the fallback only gets what is left


def test_routes_skipped_for_lack_of_time_are_not_blamed(calls, monkeypatch):
    """Regression from the outage drill: the fallback's breaker opened although it was never called."""
    clock = FakeClock()
    monkeypatch.setattr(llm, "complete", hanging_provider(calls, clock))
    gateway = make_gateway(clock, deadline_s=10)

    for _ in range(3):
        with pytest.raises(AllRoutesFailed):
            gateway.complete(MESSAGES)

    assert gateway.breakers[0].state == "open"
    assert gateway.breakers[1].state == "closed"


def test_circuit_opens_and_skips_dead_primary(calls):
    clock = FakeClock()
    gateway = make_gateway(clock, retries=0)
    calls.script["primary"] = [timeout("primary")]

    for _ in range(3):
        gateway.complete(MESSAGES)
    assert gateway.breakers[0].state == "open"

    calls.clear()
    assert gateway.complete(MESSAGES).model == "fallback"
    assert [m for m, _ in calls] == ["fallback"]  # no time wasted on the dead primary

    clock.now += 31  # cooldown over: one trial request goes to the primary again
    calls.script["primary"] = ["ok"]
    calls.clear()
    assert gateway.complete(MESSAGES).model == "primary"
    assert gateway.breakers[0].state == "closed"


def test_half_open_lets_one_trial_through():
    clock = FakeClock()
    breaker = CircuitBreaker(failures=1, cooldown_s=10, clock=clock)
    breaker.record(False)
    assert not breaker.allow()
    clock.now = 11
    assert breaker.allow() and not breaker.allow()
