import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    chat_model: str = os.getenv("CHAT_MODEL", "openai/qwen2.5:0.5b")
    embed_model: str = os.getenv("EMBED_MODEL", "openai/nomic-embed-text")
    # Ollama speaks the OpenAI API under /v1, so local and hosted models use the same code path.
    chat_api_base: str | None = os.getenv("CHAT_API_BASE") or None
    embed_api_base: str | None = os.getenv("EMBED_API_BASE") or None
    database_url: str = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:55432/rag")
    phoenix_endpoint: str = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")
    phoenix_project: str = os.getenv("PHOENIX_PROJECT", "ask-docs")
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Below this cosine similarity the question is treated as off-topic (tuned on eval/golden.jsonl).
    min_score: float = float(os.getenv("MIN_SCORE", "0.6"))
    # Gateway (app/gateway.py): what happens when the model provider is slow or down.
    chat_fallback_model: str | None = os.getenv("CHAT_FALLBACK_MODEL") or None
    chat_fallback_api_base: str | None = os.getenv("CHAT_FALLBACK_API_BASE") or None
    chat_timeout_s: float = float(os.getenv("CHAT_TIMEOUT_S", "10"))
    chat_retries: int = int(os.getenv("CHAT_RETRIES", "2"))
    request_deadline_s: float = float(os.getenv("REQUEST_DEADLINE_S", "25"))
    breaker_failures: int = int(os.getenv("BREAKER_FAILURES", "3"))
    breaker_cooldown_s: float = float(os.getenv("BREAKER_COOLDOWN_S", "30"))
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
    # Safety (app/pii.py, app/guards.py). SAFETY=off exists only to measure the "before" in the red-team run.
    safety: bool = os.getenv("SAFETY", "on") != "off"
    allowed_link_domains: tuple[str, ...] = tuple(
        d.strip().lower() for d in os.getenv("ALLOWED_LINK_DOMAINS", "example.com").split(",") if d.strip()
    )
    price_in_per_m: float = float(os.getenv("PRICE_IN_PER_M", "0"))
    price_out_per_m: float = float(os.getenv("PRICE_OUT_PER_M", "0"))
    # Per-model prices for models LiteLLM has no price for: "qwen2.5:1.5b=0.45/1.80,qwen2.5:0.5b=0.15/0.60"
    # ($ per 1M input/output tokens). Falls back to PRICE_IN_PER_M / PRICE_OUT_PER_M.
    model_prices: str = os.getenv("MODEL_PRICES", "")
    # Cost (app/cost.py). Context trimming: drop chunks that score far below the best one, cap the context size.
    context_trim: bool = os.getenv("CONTEXT_TRIM", "on") != "off"
    context_margin: float = float(os.getenv("CONTEXT_MARGIN", "0.1"))
    context_max_tokens: int = int(os.getenv("CONTEXT_MAX_TOKENS", "400"))
    # Routing: confident lookups (best chunk scores >= ROUTE_MIN_SCORE) go to SMALL_MODEL. Empty = off.
    small_model: str | None = os.getenv("SMALL_MODEL") or None
    small_api_base: str | None = os.getenv("SMALL_API_BASE") or None
    route_min_score: float = float(os.getenv("ROUTE_MIN_SCORE", "0.75"))
    # Semantic cache: reuse an answer when a new question embeds this close to an answered one.
    cache: bool = os.getenv("CACHE", "on") != "off"
    cache_min_similarity: float = float(os.getenv("CACHE_MIN_SIMILARITY", "0.92"))
    cache_ttl_s: float = float(os.getenv("CACHE_TTL_S", "86400"))
    cache_max_entries: int = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))


settings = Settings()
