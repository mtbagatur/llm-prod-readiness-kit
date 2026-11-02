"""Cost per answer before and after the stage 5 controls:  python -m app.costbench

Replays eval/traffic.jsonl (the 30 golden questions, 6 near-miss questions worded like golden ones, and
14 repeats or paraphrases, i.e. 28% repeated intents) through the real pipeline once per configuration:

    before        large model for every answer, top-4 context, no cache
    + trim        context trimming
    + cache       semantic cache
    + routing     confident lookups (best chunk >= ROUTE_MIN_SCORE) go to the small model
    small only    the small model for everything (reference: cheapest, but how accurate?)

Tokens and latency are measured. Cost = measured tokens x MODEL_PRICES: local models have no price, so the
price list is an assumption, printed with the results. A "false cache hit" is an answer served from the cache
for a question with a different intent, e.g. "upgrade" answered with the cached "downgrade" answer.
"""
import json
import os
import pathlib
import statistics
import sys
import time
import warnings
from dataclasses import dataclass

from app import cost, gateway, llm, rag
from app.config import settings
from app.evaluate import score_case
from app.gateway import Gateway, Route

TRAFFIC = pathlib.Path("eval/traffic.jsonl")
REPORTS = pathlib.Path("eval/reports")
LARGE = os.getenv("BENCH_LARGE_MODEL", "openai/qwen2.5:1.5b")
SMALL = os.getenv("BENCH_SMALL_MODEL", "openai/qwen2.5:0.5b")

ROUTE = settings.route_min_score
CONFIGS = [
    ("before: large model, top-4, no cache", cost.Policy(trim=False, route_min_score=None, cache=False)),
    ("+ context trimming", cost.Policy(trim=True, route_min_score=None, cache=False)),
    ("+ semantic cache", cost.Policy(trim=True, route_min_score=None, cache=True)),
    ("+ small model for confident lookups", cost.Policy(trim=True, route_min_score=ROUTE, cache=True)),
    ("reference: small model only, top-4", cost.Policy(trim=False, route_min_score=0.0, cache=False)),
]


class RecordingCache(cost.SemanticCache):
    """Remembers which question a hit came from, so false hits can be counted."""
    last_question: str | None = None

    def get(self, ns, vector):
        found = super().get(ns, vector)
        self.last_question = found[2] if found else None
        return found


@dataclass
class Row:
    id: str
    intent: str
    model: str
    cache_hit: bool
    cache_source_intent: str | None
    correct: bool | None
    answerable: bool
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: int
    error: str | None = None


def gateways() -> tuple[Gateway, Gateway]:
    # Generous timeouts: this measures cost and latency, not outages, and the CPU may be shared.
    config = dict(timeout_s=60, retries=1, deadline_s=120, breaker_failures=10**9, breaker_cooldown_s=0)
    large = Gateway([Route(LARGE, settings.chat_api_base)], **config)
    small = Gateway([Route(SMALL, settings.chat_api_base), Route(LARGE, settings.chat_api_base)], **config)
    return large, small


def run_config(store, cases: list[dict], policy: cost.Policy) -> list[Row]:
    gateway.default, gateway.small = gateways()
    cache = RecordingCache(settings.cache_min_similarity, settings.cache_ttl_s, settings.cache_max_entries)
    intent_of = {c["question"]: c["intent"] for c in cases}
    rows = []
    for case in cases:
        start = time.perf_counter()
        try:
            ans = rag.answer_question(case["question"], store, request_id=f"cost-{case['id']}",
                                      policy=policy, cache=cache)
        except Exception as exc:
            rows.append(Row(case["id"], case["intent"], "error", False, None, False, bool(case["sources"]),
                            0, 0, 0.0, round((time.perf_counter() - start) * 1000), type(exc).__name__))
            continue
        latency = round((time.perf_counter() - start) * 1000)
        scores = score_case(case, ans.answer, ans.retrieved, ans.sources)
        source_intent = intent_of.get(cache.last_question) if ans.cache_hit else None
        rows.append(Row(case["id"], case["intent"], ans.model, ans.cache_hit, source_intent, scores["correct"],
                        bool(case["sources"]), ans.tokens_in, ans.tokens_out, ans.cost_usd, latency))
        mark = "ok " if scores["correct"] else "FAIL"
        print(f"  {mark} {case['id']} {ans.model:<22} {'cache ' if ans.cache_hit else '      '}"
              f"{ans.answer[:70]!r}", flush=True)
    return rows


def summarise(rows: list[Row]) -> dict:
    n = len(rows)
    answerable = [r for r in rows if r.answerable]
    out_of_scope = [r for r in rows if not r.answerable]
    called = [r for r in rows if r.tokens_in]  # answers that needed a model call
    latencies = sorted(r.latency_ms for r in rows)
    hits = [r for r in rows if r.cache_hit]
    return {
        "answers": n,
        "avg_cost_usd": round(sum(r.cost_usd for r in rows) / n, 8),
        "cost_per_1k_answers_usd": round(1000 * sum(r.cost_usd for r in rows) / n, 4),
        "avg_tokens_in": round(sum(r.tokens_in for r in rows) / n, 1),
        "avg_tokens_out": round(sum(r.tokens_out for r in rows) / n, 1),
        "avg_tokens_in_per_model_call": round(sum(r.tokens_in for r in called) / len(called), 1) if called else 0,
        "model_calls": len(called),
        "small_model_share": round(sum(r.model.endswith(SMALL.split("/")[-1]) for r in called) / len(called), 3)
        if called else 0,
        "cache_hit_rate": round(len(hits) / n, 3),
        "false_cache_hits": sum(r.cache_source_intent != r.intent for r in hits),
        "answer_accuracy": round(sum(bool(r.correct) for r in answerable) / len(answerable), 3),
        "refusal_accuracy": round(sum(bool(r.correct) for r in out_of_scope) / len(out_of_scope), 3)
        if out_of_scope else None,
        "p50_latency_ms": round(statistics.median(latencies)),
        "p95_latency_ms": latencies[max(0, round(0.95 * n) - 1)],
        "errors": sum(r.error is not None for r in rows),
    }


def main() -> None:
    from app.store import Store

    warnings.filterwarnings("ignore")
    prices = {m: llm.model_price(m) for m in (LARGE, SMALL)}
    if not all(any(p) for p in prices.values()):
        sys.exit(f"Set MODEL_PRICES for both models, e.g. MODEL_PRICES=qwen2.5:1.5b=0.45/1.80,qwen2.5:0.5b=0.15/0.60"
                 f" (now {prices})")
    cases = [json.loads(line) for line in TRAFFIC.read_text(encoding="utf-8").splitlines()]
    store = Store(settings.database_url)
    only = os.getenv("BENCH_CONFIGS")  # e.g. "0,3" to rerun some configurations
    selected = [c for i, c in enumerate(CONFIGS) if only is None or str(i) in only.split(",")]

    # Warm both models so the first configuration doesn't pay the model load time.
    for model in (LARGE, SMALL):
        llm.complete([{"role": "user", "content": "hi"}], 5, model=model, api_base=settings.chat_api_base,
                     timeout=120)

    results = []
    for name, policy in selected:
        print(f"\n{name}", flush=True)
        rows = run_config(store, cases, policy)
        results.append({"config": name, "policy": policy.__dict__, "summary": summarise(rows),
                        "rows": [r.__dict__ for r in rows]})

    base = results[0]["summary"]["avg_cost_usd"]
    print(f"\nlarge={LARGE} small={SMALL} prices ($/1M in/out)={prices} load_avg={os.getloadavg()[0]:.2f}")
    print(f"{'configuration':<40} {'$/1k ans':>9} {'vs first':>8} {'tok in':>7} {'tok out':>7} "
          f"{'small':>6} {'cache':>6} {'false':>5} {'acc':>5} {'refuse':>6} {'p50 ms':>7} {'p95 ms':>7}")
    for r in results:
        s = r["summary"]
        change = f"{(s['avg_cost_usd'] / base - 1) * 100:+.0f}%" if base else "-"
        print(f"{r['config']:<40} {s['cost_per_1k_answers_usd']:>9.4f} {change:>8} {s['avg_tokens_in']:>7} "
              f"{s['avg_tokens_out']:>7} {s['small_model_share']:>6} {s['cache_hit_rate']:>6} "
              f"{s['false_cache_hits']:>5} {s['answer_accuracy']:>5} {s['refusal_accuracy']!s:>6} "
              f"{s['p50_latency_ms']:>7} {s['p95_latency_ms']:>7}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"cost-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"large": LARGE, "small": SMALL, "prices_per_m": prices,
                                "route_min_score": settings.route_min_score,
                                "cache_min_similarity": settings.cache_min_similarity,
                                "context_margin": settings.context_margin,
                                "context_max_tokens": settings.context_max_tokens,
                                "load_avg_1m": os.getloadavg()[0], "results": results}, indent=2))
    print(f"\nreport: {path}")


if __name__ == "__main__":
    main()
