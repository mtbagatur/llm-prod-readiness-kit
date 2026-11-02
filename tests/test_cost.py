import dataclasses

from app import cost, gateway, llm, rag
from app.gateway import Gateway, Route


def hit(source, score, text="x" * 200):
    return {"source": source, "heading": "", "text": text, "score": score}


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


# --- context trimming ---------------------------------------------------------------------------------

def test_trim_keeps_best_chunk_and_close_ones_only():
    hits = [hit("a.md", 0.80), hit("b.md", 0.75), hit("c.md", 0.62), hit("d.md", 0.55)]
    kept, dropped = cost.trim_context(hits, margin=0.1, max_tokens=1000)
    assert [h["source"] for h in kept] == ["a.md", "b.md"]
    assert [h["source"] for h in dropped] == ["c.md", "d.md"]


def test_trim_respects_the_token_budget_but_never_drops_the_best_chunk():
    hits = [hit("a.md", 0.9, "x" * 4000), hit("b.md", 0.89, "y" * 400)]
    kept, dropped = cost.trim_context(hits, margin=0.1, max_tokens=100)
    assert [h["source"] for h in kept] == ["a.md"] and [h["source"] for h in dropped] == ["b.md"]
    assert cost.trim_context([], 0.1, 100) == ([], [])


# --- routing -------------------------------------------------------------------------------------------

def test_route_sends_only_confident_lookups_to_the_small_model():
    assert cost.route(0.85, 0.75) == "small"
    assert cost.route(0.70, 0.75) == "large"
    assert cost.route(0.99, None) == "large"  # routing off
    assert cost.route(0.61, 0.0) == "small"  # everything small


def test_small_route_falls_back_to_the_primary(monkeypatch):
    def complete(messages, max_tokens=400, model=None, **kw):
        if model == "small":
            raise RuntimeError("small model down")
        return llm.Completion("ok", model, 1, 1, 0.0)

    monkeypatch.setattr(llm, "complete", complete)
    gw = Gateway([Route("small"), Route("large")], timeout_s=10, retries=0, deadline_s=25,
                 breaker_failures=3, breaker_cooldown_s=30)
    assert gw.complete([{"role": "user", "content": "q"}]).model == "large"


# --- semantic cache ------------------------------------------------------------------------------------

def test_cache_hits_close_questions_and_misses_different_ones():
    cache = cost.SemanticCache(min_similarity=0.92)
    cache.put("ns", [1.0, 0.0, 0.0], "When does a downgrade take effect?", {"text": "Next billing period."})
    value, similarity, question = cache.get("ns", [0.98, 0.1, 0.0])  # cosine ~0.995
    assert value["text"] == "Next billing period." and similarity > 0.99
    assert cache.get("ns", [0.8, 0.6, 0.0]) is None  # cosine 0.8: a near-miss, not the same question
    assert cache.get("other-namespace", [1.0, 0.0, 0.0]) is None
    assert cache.stats == {"lookups": 3, "hits": 1, "stores": 1}


def test_cache_entries_expire_and_are_capped():
    clock = Clock()
    cache = cost.SemanticCache(min_similarity=0.9, ttl_s=60, max_entries=2, clock=clock)
    cache.put("ns", [1, 0, 0], "a", {"text": "A"})
    cache.put("ns", [0, 1, 0], "b", {"text": "B"})
    cache.put("ns", [0, 0, 1], "c", {"text": "C"})  # over the cap: the oldest ("a") goes
    assert cache.get("ns", [1, 0, 0]) is None and cache.get("ns", [0, 1, 0])[2] == "b"
    clock.now = 61
    assert cache.get("ns", [0, 1, 0]) is None


def test_model_price_list_per_model(monkeypatch):
    priced = dataclasses.replace(llm.settings, model_prices="qwen2.5:1.5b=0.45/1.80, qwen2.5:0.5b=0.15/0.60",
                                 price_in_per_m=9.0, price_out_per_m=9.0)
    monkeypatch.setattr(llm, "settings", priced)
    assert llm.model_price("openai/qwen2.5:1.5b") == (0.45, 1.80)
    assert llm.model_price("qwen2.5:0.5b") == (0.15, 0.60)
    assert llm.model_price("openai/other") == (9.0, 9.0)


# --- the pipeline with the controls on ----------------------------------------------------------------

class Store:
    def __init__(self):
        self.searches = 0

    def search(self, vector, k):
        self.searches += 1
        return [hit("billing.md", 0.85, "If a card payment fails, we retry after 3 and 7 days."),
                hit("vat.md", 0.60, "Tax rates are set per company under Settings.")][:k]


def answer_with(model):
    def complete(messages, max_tokens=400, model=None, **kw):
        assert "Tax rates" not in messages[0]["content"], "trimmed chunk reached the prompt"
        return llm.Completion("We retry after 3 and 7 days [billing.md].", model, 200, 12, 0.0001)
    return complete


def pipeline(monkeypatch, vectors):
    calls = []
    monkeypatch.setattr(llm, "embed", lambda texts: [vectors[texts[0]]])

    def complete(messages, max_tokens=400, model=None, **kw):
        calls.append(model)
        return answer_with(model)(messages, max_tokens, model)

    monkeypatch.setattr(llm, "complete", complete)
    config = dict(timeout_s=10, retries=0, deadline_s=25, breaker_failures=3, breaker_cooldown_s=30)
    monkeypatch.setattr(gateway, "default", Gateway([Route("large")], **config))
    monkeypatch.setattr(gateway, "small", Gateway([Route("small"), Route("large")], **config))
    return calls


def test_repeat_question_is_served_from_cache_without_a_model_call(monkeypatch):
    vectors = {"When are failed payments retried?": [1.0, 0.0], "when are failed payments retried": [0.99, 0.05]}
    calls = pipeline(monkeypatch, vectors)
    store, cache = Store(), cost.SemanticCache(min_similarity=0.92)
    policy = cost.Policy(route_min_score=0.75)

    first = rag.answer_question("When are failed payments retried?", store, policy=policy, cache=cache)
    again = rag.answer_question("when are failed payments retried", store, policy=policy, cache=cache)

    assert calls == ["small"]  # 0.85 >= 0.75: a confident lookup, routed to the small model
    assert first.retrieved == ["billing.md"]  # vat.md scored 0.25 below the best chunk and was trimmed
    assert not first.cache_hit and again.cache_hit
    assert again.answer == first.answer and again.sources == ["billing.md"]
    assert again.cost_usd == 0 and again.model == "cache" and store.searches == 1


def test_personal_data_bypasses_the_cache(monkeypatch):
    q1, q2 = "I'm jane@acme.io, when are failed payments retried?", "I'm bob@acme.io, when are failed payments retried?"
    calls = pipeline(monkeypatch, {"I'm <EMAIL_1>, when are failed payments retried?": [1.0, 0.0]})
    cache = cost.SemanticCache()
    for q in (q1, q2):
        assert not rag.answer_question(q, Store(), policy=cost.Policy(), cache=cache).cache_hit
    assert len(calls) == 2 and cache.stats["stores"] == 0


def test_refusals_and_blocked_answers_are_not_cached(monkeypatch):
    monkeypatch.setattr(llm, "embed", lambda texts: [[1.0, 0.0]])
    monkeypatch.setattr(llm, "complete", lambda m, max_tokens=400, **kw: llm.Completion(rag.REFUSAL, "x", 50, 9, 0.0))
    monkeypatch.setattr(gateway, "small", None)
    cache = cost.SemanticCache()
    rag.answer_question("Do you have an Android app?", Store(), policy=cost.Policy(), cache=cache)
    assert cache.stats["stores"] == 0
