"""Thin wrapper over LiteLLM so the provider is a config value, not a code change."""
from dataclasses import dataclass

import litellm

from app.config import settings

litellm.suppress_debug_info = True  # errors are on the trace; no "Give Feedback" banners in logs


@dataclass
class Completion:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


def embed(texts: list[str]) -> list[list[float]]:
    resp = litellm.embedding(
        model=settings.embed_model,
        input=texts,
        api_base=settings.embed_api_base,
    )
    return [item["embedding"] for item in resp.data]


def complete(
    messages: list[dict],
    max_tokens: int = 400,
    model: str | None = None,
    api_base: str | None = None,
    timeout: float | None = None,
) -> Completion:
    """One attempt, no hidden retries: retries and fallbacks belong to app.gateway, where they are visible."""
    resp = litellm.completion(
        model=model or settings.chat_model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.1,
        api_base=api_base or settings.chat_api_base,
        timeout=timeout,
        num_retries=0,
        max_retries=0,  # the OpenAI client otherwise retries twice on its own
    )
    usage = resp.usage
    tokens_in, tokens_out = usage.prompt_tokens or 0, usage.completion_tokens or 0
    return Completion(
        text=resp.choices[0].message.content or "",
        model=resp.model or model or settings.chat_model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=estimate_cost(tokens_in, tokens_out, model),
    )


def estimate_cost(tokens_in: int, tokens_out: int, model: str | None = None) -> float:
    """Provider price if LiteLLM knows it; otherwise the configured price list (local models)."""
    try:
        cost_in, cost_out = litellm.cost_per_token(
            model=model or settings.chat_model, prompt_tokens=tokens_in, completion_tokens=tokens_out
        )
        if cost_in or cost_out:
            return cost_in + cost_out
    except Exception:
        pass
    price_in, price_out = model_price(model or settings.chat_model)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def model_price(model: str) -> tuple[float, float]:
    """$ per 1M input/output tokens from MODEL_PRICES ("name=in/out,..."), matched with or without the
    provider prefix; otherwise the single PRICE_IN_PER_M / PRICE_OUT_PER_M pair."""
    bare = model.split("/", 1)[-1]
    for item in filter(None, (p.strip() for p in settings.model_prices.split(","))):
        name, _, prices = item.partition("=")
        if name.strip() in (model, bare):
            price_in, _, price_out = prices.partition("/")
            return float(price_in), float(price_out)
    return settings.price_in_per_m, settings.price_out_per_m
