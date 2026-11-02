"""Outage drill: the same questions under injected provider faults, without and with the gateway.

    python scripts/flaky_proxy.py &          # fault injector in front of Ollama on :11435
    python -m scripts.outage_drill

"No gateway" is the stage 2 behaviour: one attempt, a long client timeout, no fallback.
"Gateway" adds a short timeout, retries with backoff, a fallback route and a circuit breaker.
The fallback here is the same small model reached directly; in production it is another provider or region.
"""
import json
import statistics
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import httpx

from app import cost, gateway, rag
from app.config import settings
from app.gateway import Gateway, Route
from app.store import Store

PROXY = "http://localhost:11435"
PRIMARY = Route(settings.chat_model, f"{PROXY}/v1")
UNREACHABLE = Route(settings.chat_model, "http://localhost:9/v1")  # nothing listens on port 9
FALLBACK = Route(settings.chat_model, "http://localhost:11434/v1")

SCENARIOS = [  # name, proxy settings, primary route
    ("healthy", {"mode": "ok"}, PRIMARY),
    ("30% of calls fail (503)", {"mode": "flaky", "rate": 0.3}, PRIMARY),
    ("rate limited (429)", {"mode": "ratelimit"}, PRIMARY),
    ("hangs for 30 s", {"mode": "slow", "delay_s": 30}, PRIMARY),
    ("unreachable", {"mode": "ok"}, UNREACHABLE),
]
QUESTIONS = 12
NO_SHORTCUTS = cost.Policy(cache=False, route_min_score=None)
CONCURRENCY = 3


def no_gateway(primary: Route) -> Gateway:
    return Gateway([primary], timeout_s=60, retries=0, deadline_s=60, breaker_failures=10**9, breaker_cooldown_s=0)


def with_gateway(primary: Route) -> Gateway:
    # Timeout from measured latency: healthy p95 on this CPU is ~6 s with 3 concurrent requests.
    return Gateway([primary, FALLBACK], timeout_s=10, retries=2, deadline_s=25, breaker_failures=3,
                   breaker_cooldown_s=30)


def ask(store, question: str) -> dict:
    start = time.perf_counter()
    try:
        # Cache and routing off: every question must reach the (faulty) primary route.
        rag.answer_question(question, store, request_id="drill", policy=NO_SHORTCUTS)
        ok = True
    except Exception:
        ok = False
    return {"ok": ok, "seconds": time.perf_counter() - start}


def run(store, questions: list[str], gw: Gateway) -> dict:
    rag.gateway.default = gw
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        results = list(pool.map(lambda q: ask(store, q), questions))
    seconds = sorted(r["seconds"] for r in results)
    return {
        "success": sum(r["ok"] for r in results) / len(results),
        "p50_s": round(statistics.median(seconds), 1),
        "max_s": round(seconds[-1], 1),
        "fallback": gw.stats["fallbacks"] / len(results),
        "model_calls": gw.stats["model_calls"],
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    store = Store(settings.database_url)
    golden = [json.loads(line) for line in open("eval/golden.jsonl", encoding="utf-8")]
    questions = [c["question"] for c in golden if c["sources"]][:QUESTIONS]
    rows = []
    for name, chaos, primary in SCENARIOS:
        for label, factory in (("no gateway", no_gateway), ("gateway", with_gateway)):
            httpx.post(f"{PROXY}/_chaos", json={"rate": 1.0, "delay_s": 30} | chaos).raise_for_status()
            result = run(store, questions, factory(primary))
            rows.append({"scenario": name, "setup": label} | result)
            print(f"{name:<24} {label:<10} success {result['success']:>4.0%}  p50 {result['p50_s']:>5}s  "
                  f"max {result['max_s']:>5}s  fallback {result['fallback']:>4.0%}  calls {result['model_calls']}",
                  flush=True)
    httpx.post(f"{PROXY}/_chaos", json={"mode": "ok"})
    gateway.default = Gateway.from_settings()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(f"eval/reports/drill-{stamp}.json", "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
