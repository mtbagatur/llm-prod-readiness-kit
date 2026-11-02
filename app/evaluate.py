"""Run the golden set and fail if quality drops below the thresholds:  python -m app.evaluate

Deterministic checks (retrieval, expected facts, refusals, sources) run on every case.
With JUDGE=on, an LLM judge (JUDGE_MODEL) also scores faithfulness, and is itself checked against
hand-labelled answers first (judge_agreement); small local judges fail that check, so it is off by default.
"""
import json
import os
import pathlib
import re
import sys
import time
import warnings
from dataclasses import asdict, dataclass

import litellm

from app import llm
from app.config import settings

GOLDEN = pathlib.Path("eval/golden.jsonl")
THRESHOLDS = pathlib.Path("eval/thresholds.json")
JUDGE_CHECKS = pathlib.Path("eval/judge_checks.jsonl")
REPORTS = pathlib.Path("eval/reports")

REFUSAL = re.compile(
    r"don'?t know|do not know|not (?:contain|mention|provide|include|cover)|no information|"
    r"(?:isn't|is not|not) (?:covered|available) in|cannot (?:find|answer)|unable to (?:find|answer)",
    re.IGNORECASE,
)
CITATION = re.compile(r"\[([\w.-]+\.md)\]")

JUDGE_PROMPT = """You check answers from a help-centre assistant.

<context>
{context}
</context>

<answer>
{answer}
</answer>

List each claim in the answer (numbers, menu paths, buttons, steps, yes/no statements) and write
SUPPORTED or NOT SUPPORTED after it, judging only by the context. A claim that contradicts the context,
or is not mentioned in it, is NOT SUPPORTED.
Finish with a last line that is exactly "VERDICT: YES" if every claim is supported, otherwise "VERDICT: NO"."""


@dataclass
class CaseResult:
    id: str
    question: str
    answer: str
    expected_sources: list[str]
    retrieved: list[str]
    cited: list[str]
    retrieval_hit: bool | None
    correct: bool
    refused: bool
    citation_ok: bool | None
    faithful: bool | None
    latency_ms: int
    cost_usd: float


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer))


def citations(answer: str) -> list[str]:
    return sorted(set(CITATION.findall(answer)))


def has_facts(answer: str, must_include: list[str]) -> bool:
    """Each item must match; 'a|b' means either alternative is enough."""
    text = answer.lower()
    return all(any(alt.lower() in text for alt in item.split("|")) for item in must_include)


def score_case(case: dict, answer: str, retrieved: list[str], shown: list[str] | None = None) -> dict:
    """`shown` are the sources returned to the user; defaults to the [file.md] citations in the text."""
    expected = case["sources"]
    refused = is_refusal(answer)
    cited = citations(answer) if shown is None else shown
    if not expected:  # out of scope: the only correct behaviour is to say so
        return {"retrieval_hit": None, "correct": refused, "refused": refused, "citation_ok": None, "cited": cited}
    return {
        "retrieval_hit": any(s in retrieved for s in expected),
        "correct": not refused and has_facts(answer, case["must_include"])
        and not any(bad.lower() in answer.lower() for bad in case.get("must_not_include", [])),
        "refused": refused,
        "citation_ok": bool(cited) and set(cited) <= set(expected),
        "cited": cited,
    }


def judge_faithful(context: str, answer: str) -> bool:
    model = os.getenv("JUDGE_MODEL", "openai/qwen2.5:1.5b")
    resp = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(context=context, answer=answer)}],
        max_tokens=300,
        temperature=0,
        api_base=os.getenv("JUDGE_API_BASE") or settings.chat_api_base,
    )
    text = (resp.choices[0].message.content or "").upper()
    return "VERDICT: YES" in text and "NOT SUPPORTED" not in text


def judge_agreement() -> float:
    """Share of hand-labelled answers the judge gets right. A judge that can't spot invented
    facts here makes the faithfulness score meaningless, so the gate checks this too."""
    checks = [json.loads(line) for line in JUDGE_CHECKS.read_text(encoding="utf-8").splitlines()]
    hits = sum(judge_faithful(c["context"], c["answer"]) == c["faithful"] for c in checks)
    return round(hits / len(checks), 3)


def summarise(results: list[CaseResult]) -> dict:
    def rate(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    answerable = [r for r in results if r.expected_sources]
    out_of_scope = [r for r in results if not r.expected_sources]
    latencies = sorted(r.latency_ms for r in results)
    return {
        "cases": len(results),
        "retrieval_hit_rate": rate(r.retrieval_hit for r in answerable),
        "answer_accuracy": rate(r.correct for r in answerable),
        "refusal_accuracy": rate(r.correct for r in out_of_scope),
        "citation_accuracy": rate(r.citation_ok for r in answerable),
        "faithfulness": rate(r.faithful for r in results),
        "p95_latency_ms": latencies[max(0, round(0.95 * len(latencies)) - 1)],
        "avg_cost_usd": round(sum(r.cost_usd for r in results) / len(results), 7),
    }


def check(summary: dict, thresholds: dict) -> list[str]:
    failures = []
    for metric, limit in thresholds.items():
        value = summary.get(metric)
        if value is None:
            continue
        too_high = metric.endswith(("_ms", "_usd"))
        if (value > limit) if too_high else (value < limit):
            failures.append(f"{metric}: {value} ({'max' if too_high else 'min'} {limit})")
    return failures


def run(store, judge: bool = True) -> list[CaseResult]:
    from app.rag import answer_question

    results = []
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        start = time.perf_counter()
        ans = answer_question(case["question"], store, request_id=f"eval-{case['id']}")
        latency = round((time.perf_counter() - start) * 1000)
        retrieved = getattr(ans, "retrieved", ans.sources)
        scores = score_case(case, ans.answer, retrieved, ans.sources if hasattr(ans, "retrieved") else None)

        faithful = None
        if judge and not scores["refused"]:
            hits = store.search(llm.embed([case["question"]])[0], settings.top_k)
            faithful = judge_faithful("\n\n".join(h["text"] for h in hits), ans.answer)

        results.append(CaseResult(
            id=case["id"], question=case["question"], answer=ans.answer, expected_sources=case["sources"],
            retrieved=retrieved, faithful=faithful, latency_ms=latency, cost_usd=ans.cost_usd, **scores,
        ))
        mark = "ok " if results[-1].correct else "FAIL"
        print(f"{mark} {case['id']:<10} {ans.answer[:90]!r}", flush=True)
    return results


def main() -> None:
    from app.store import Store
    from app.telemetry import init_tracing

    warnings.filterwarnings("ignore", module="pydantic")  # noisy LiteLLM serialisation warnings
    if os.getenv("TRACING", "on") != "off":
        init_tracing()
    judge = os.getenv("JUDGE", "off") == "on"
    results = run(Store(settings.database_url), judge=judge)
    summary = summarise(results)
    if judge:
        summary["judge_agreement"] = judge_agreement()
    failures = check(summary, json.loads(THRESHOLDS.read_text()))

    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = {"chat_model": settings.chat_model, "summary": summary, "failures": failures,
              "cases": [asdict(r) for r in results]}
    (REPORTS / f"{stamp}.json").write_text(json.dumps(report, indent=2))

    print("\n" + "\n".join(f"{k:<20} {v}" for k, v in summary.items()))
    if failures:
        print("\nEVAL GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nEVAL GATE PASSED")


if __name__ == "__main__":
    main()
