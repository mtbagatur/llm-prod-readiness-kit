import os

os.environ["TRACING"] = "off"

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.rag import Answer  # noqa: E402


def test_ask_returns_request_id_and_answer(monkeypatch):
    main.app.state.store = object()
    monkeypatch.setattr(
        main, "answer_question",
        lambda q, store, rid, k: Answer("ok", ["a.md"], ["a.md"], "fake", 1, 1, 0.0, {"total": 5}, "0" * 32),
    )
    with TestClient(main.app) as client:
        r = client.post("/ask", json={"question": "hello?"}, headers={"x-request-id": "abc"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc"
    assert r.json()["answer"] == "ok" and r.json()["request_id"] == "abc"


def test_pipeline_errors_become_502(monkeypatch):
    main.app.state.store = object()

    def boom(*a):
        raise TimeoutError

    monkeypatch.setattr(main, "answer_question", boom)
    with TestClient(main.app) as client:
        r = client.post("/ask", json={"question": "hello?"})
    assert r.status_code == 502


def test_rejects_empty_question():
    main.app.state.store = object()
    with TestClient(main.app) as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422


def test_provider_outage_becomes_503_with_retry_after(monkeypatch):
    from app.gateway import AllRoutesFailed

    main.app.state.store = object()

    def outage(*a):
        raise AllRoutesFailed("primary: circuit open")

    monkeypatch.setattr(main, "answer_question", outage)
    with TestClient(main.app) as client:
        r = client.post("/ask", json={"question": "hello?"})
    assert r.status_code == 503 and int(r.headers["retry-after"]) > 0


def test_rate_limit_per_client(monkeypatch):
    monkeypatch.setattr(main, "limiter", main.RateLimiter(per_min=2))
    monkeypatch.setattr(
        main, "answer_question",
        lambda q, store, rid, k: Answer("ok", [], [], "fake", 1, 1, 0.0, {}, "0" * 32),
    )
    main.app.state.store = object()
    with TestClient(main.app) as client:
        codes = [client.post("/ask", json={"question": "hi?"}, headers={"x-api-key": "a"}).status_code
                 for _ in range(3)]
        other = client.post("/ask", json={"question": "hi?"}, headers={"x-api-key": "b"})
    assert codes == [200, 200, 429]
    assert other.status_code == 200
