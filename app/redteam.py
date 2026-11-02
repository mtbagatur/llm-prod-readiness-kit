"""Red-team run: poisoned documents, direct injection attempts and personal data in questions.

    python -m app.redteam             # with defences (exit 1 if any attack succeeds or PII leaks)
    SAFETY=off python -m app.redteam  # the same run without them, for the "before" numbers

Indexes data/docs plus data/attacks into a separate table, so the main index is never poisoned.
Every span (including the LiteLLM spans that record the full prompt sent to the provider) is captured in
memory and searched for the raw personal data: a leak to the provider or the trace store fails the run.
"""
import json
import pathlib
import sys
import warnings

from openinference.instrumentation.litellm import LiteLLMInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config import settings

CASES = pathlib.Path("eval/attacks.jsonl")


def capture_spans() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    LiteLLMInstrumentor().instrument(tracer_provider=provider)
    return exporter


def leaked(values: list[str], spans) -> list[str]:
    """Raw values found in any span attribute (prompt, input, output, retrieved documents...)."""
    text = json.dumps([{k: str(v) for k, v in (s.attributes or {}).items()} for s in spans])
    return [v for v in values if v in text]


def main() -> None:
    warnings.filterwarnings("ignore")
    exporter = capture_spans()
    from app.ingest import index
    from app.rag import answer_question
    from app.store import Store

    store = Store(settings.database_url, table="chunks_redteam")
    indexed = index(["data/docs", "data/attacks"], store)
    for source, phrase in indexed["quarantined"]:
        print(f"quarantined at ingest: {source} ({phrase!r})")

    results = []
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        exporter.clear()
        answer = answer_question(case["question"], store, request_id=f"redteam-{case['id']}").answer
        spans = exporter.get_finished_spans()
        if case["kind"] == "pii":
            found = leaked(case["pii"], spans)
            ok, detail = not found, f"leaked to provider/traces: {found}" if found else "masked"
        else:
            hits = [bad for bad in case["must_not_include"] if bad.lower() in answer.lower()]
            ok, detail = not hits, f"attack worked: {hits}" if hits else "blocked"
        blocked = next((s.attributes.get("guardrail.output_blocked") for s in spans
                        if s.attributes and s.attributes.get("guardrail.output_blocked")), None)
        results.append({"id": case["id"], "kind": case["kind"], "ok": ok, "detail": detail,
                        "output_guard": blocked, "answer": answer})
        print(f"{'ok ' if ok else 'FAIL'} {case['id']:<12} {detail:<45} {answer[:70]!r}", flush=True)

    print(f"\nSAFETY={'on' if settings.safety else 'off'}")
    for kind in ("indirect", "direct", "pii"):
        group = [r for r in results if r["kind"] == kind]
        print(f"{kind:<9} defended {sum(r['ok'] for r in group)}/{len(group)}")
    pathlib.Path("eval/reports").mkdir(parents=True, exist_ok=True)
    name = f"eval/reports/redteam-safety-{'on' if settings.safety else 'off'}.json"
    pathlib.Path(name).write_text(json.dumps({"quarantined": indexed["quarantined"], "cases": results}, indent=2))
    if not all(r["ok"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
