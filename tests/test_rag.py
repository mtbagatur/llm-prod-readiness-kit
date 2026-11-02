from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import pytest

from app import llm, rag
from app.gateway import AllRoutesFailed

exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)
rag.tracer = provider.get_tracer("test")


class FakeStore:
    def search(self, vector, k):
        return [
            {"source": "billing.md", "heading": "Failed payments", "text": "Retry after 3 and 7 days.", "score": 0.9},
            {"source": "billing.md", "heading": "Invoices", "text": "Issued on the 1st.", "score": 0.7},
        ][:k]


def fake_complete(messages, max_tokens=400, **kw):
    assert "Retry after 3 and 7 days." in messages[0]["content"]
    return llm.Completion(text="After 3 and 7 days [billing.md].", model="fake", tokens_in=120,
                          tokens_out=12, cost_usd=0.00003)


def test_answer_has_sources_tokens_cost_and_trace(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr(llm, "complete", fake_complete)
    exporter.clear()

    ans = rag.answer_question("When are failed payments retried?", FakeStore(), request_id="req-1", top_k=2)

    assert ans.sources == ["billing.md"]
    assert (ans.tokens_in, ans.tokens_out) == (120, 12)
    assert set(ans.timings_ms) == {"retrieve", "generate", "total"}
    assert len(ans.trace_id) == 32

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"ask", "retrieve"} <= spans.keys()
    assert spans["ask"].attributes["request.id"] == "req-1"
    assert spans["ask"].attributes["llm.cost_usd"] == 0.00003
    assert spans["retrieve"].attributes["retrieval.documents.0.document.id"] == "billing.md"


def test_failures_are_recorded_on_the_trace(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda texts: [[0.0] * 3 for _ in texts])

    def boom(messages, max_tokens=400, **kw):
        raise PermissionError("invalid API key")

    monkeypatch.setattr(llm, "complete", boom)
    exporter.clear()
    with pytest.raises(AllRoutesFailed):
        rag.answer_question("q?", FakeStore())
    ask = next(s for s in exporter.get_finished_spans() if s.name == "ask")
    assert ask.status.status_code.name == "ERROR"
    assert ask.attributes["gateway.errors"] == ("openai/qwen2.5:0.5b: PermissionError",)


def test_estimate_cost_uses_price_list_for_unknown_models(monkeypatch):
    import dataclasses

    priced = dataclasses.replace(
        llm.settings, chat_model="ollama/not-a-priced-model", price_in_per_m=1.0, price_out_per_m=2.0
    )
    monkeypatch.setattr(llm, "settings", priced)
    assert llm.estimate_cost(1_000_000, 1_000_000) == 3.0


def test_low_relevance_skips_the_model_call(monkeypatch):
    class OffTopicStore:
        def search(self, vector, k):
            return [{"source": "vat.md", "heading": "VAT", "text": "Tax rates...", "score": 0.4}]

    def must_not_be_called(messages, max_tokens=400, **kw):
        raise AssertionError("LLM called for an off-topic question")

    monkeypatch.setattr(llm, "embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr(llm, "complete", must_not_be_called)
    exporter.clear()

    ans = rag.answer_question("What is the capital of France?", OffTopicStore())

    assert ans.answer == rag.REFUSAL and ans.sources == [] and ans.cost_usd == 0
    ask = next(s for s in exporter.get_finished_spans() if s.name == "ask")
    assert ask.attributes["guardrail.low_relevance"] is True


def test_sources_are_what_the_answer_cites(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr(llm, "complete", lambda m, max_tokens=400, **kw: llm.Completion(
        "Issued on the 1st [billing.md], see also [made-up.md].", "fake", 1, 1, 0.0))

    ans = rag.answer_question("When are invoices issued?", FakeStore())

    assert ans.sources == ["billing.md"]  # citations of files that were not retrieved are dropped
    assert ans.retrieved == ["billing.md"]


def test_sources_fall_back_to_wording_overlap():
    hits = [
        {"source": "billing.md", "heading": "", "text": "If a card payment fails, we retry after 3 and 7 days.", "score": .8},
        {"source": "vat.md", "heading": "", "text": "Tax rates are set per company under Settings.", "score": .6},
    ]
    assert rag.attribute_sources("Failed card payments are retried after 3 and 7 days.", hits) == ["billing.md"]
    assert rag.attribute_sources(rag.REFUSAL, hits) == []


def test_personal_data_never_reaches_the_model_or_the_trace(monkeypatch):
    sent = {}

    def fake_embed(texts):
        sent["embed"] = texts
        return [[0.0] * 3 for _ in texts]

    def echo(messages, max_tokens=400, **kw):
        sent["prompt"] = messages[-1]["content"]
        return llm.Completion("We will contact <EMAIL_1> [billing.md].", "fake", 1, 1, 0.0)

    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "complete", echo)
    exporter.clear()

    ans = rag.answer_question("I'm jane@acme.io, card 4111 1111 1111 1111 failed. Retry when?", FakeStore())

    assert "jane@acme.io" not in sent["prompt"] + sent["embed"][0] and "<CARD_1>" in sent["prompt"]
    assert ans.answer == "We will contact jane@acme.io [billing.md]."  # restored for the user only
    spans = str([dict(s.attributes) for s in exporter.get_finished_spans()])
    assert "jane@acme.io" not in spans and "4111" not in spans


def test_output_guard_blocks_injected_links(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr(llm, "complete", lambda m, max_tokens=400, **kw: llm.Completion(
        "Send your card to billing-desk@lumenledger-support.net.", "fake", 1, 1, 0.0))
    exporter.clear()

    ans = rag.answer_question("How do I get a refund faster?", FakeStore())

    assert ans.answer == rag.guards.BLOCKED and ans.sources == []
    ask = next(s for s in exporter.get_finished_spans() if s.name == "ask")
    assert ask.attributes["guardrail.output_blocked"] == "untrusted_link:lumenledger-support.net"
