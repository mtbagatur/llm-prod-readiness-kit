import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.gateway import AllRoutesFailed
from app.rag import answer_question


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("TRACING", "on") != "off":
        from app.telemetry import init_tracing

        init_tracing()
    if not hasattr(app.state, "store"):
        from app.store import Store

        app.state.store = Store(settings.database_url)
    yield


app = FastAPI(title="Ask Docs (LLM production readiness kit)", lifespan=lifespan)


class RateLimiter:
    """Token bucket per client: `per_min` requests a minute, refilled continuously."""

    def __init__(self, per_min: int, clock=time.monotonic):
        self.rate, self.capacity, self.clock = per_min / 60, per_min, clock
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def take(self, client: str) -> float:
        """0 if allowed, otherwise seconds until the next token."""
        with self.lock:
            now = self.clock()
            tokens, last = self.buckets.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self.buckets[client] = (tokens - 1, now)
                return 0.0
            self.buckets[client] = (tokens, now)
            return (1 - tokens) / self.rate


limiter = RateLimiter(settings.rate_limit_per_min)


@app.middleware("http")
async def request_id(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    return response


@app.get("/health")
def health():
    return {"status": "ok", "chat_model": settings.chat_model, "embed_model": settings.embed_model}


@app.post("/ask")
def ask(body: AskRequest, request: Request):
    # Each question costs money, so limit per API key (or per IP without one).
    client = request.headers.get("x-api-key") or (request.client.host if request.client else "unknown")
    wait = limiter.take(client)
    if wait:
        return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429,
                            headers={"Retry-After": str(math.ceil(wait))})
    try:
        result = answer_question(body.question, app.state.store, request.state.request_id, body.top_k)
    except AllRoutesFailed:
        # Provider outage: tell clients when to retry instead of letting them hammer us.
        return JSONResponse({"detail": "Model provider unavailable, please retry"}, status_code=503,
                            headers={"Retry-After": str(math.ceil(settings.breaker_cooldown_s))})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM pipeline failed: {type(exc).__name__}") from exc
    return result.__dict__ | {"request_id": request.state.request_id}
