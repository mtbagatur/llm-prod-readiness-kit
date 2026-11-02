"""Cost controls: context trimming, routing confident lookups to a small model, and a semantic cache.

All three use numbers the pipeline already has (retrieval scores, the question's embedding), so they add
no model calls of their own: a cost control that needs an extra LLM call must save more than that call costs.
"""
import hashlib
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.config import settings


def estimate_tokens(text: str) -> int:
    """~4 characters per token for English. Good enough for a budget; the provider's count is what is billed."""
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class Policy:
    """Which cost controls a request uses. `from_settings()` for the service; the benchmark builds its own."""
    trim: bool = True
    margin: float = 0.1
    max_context_tokens: int = 400
    route_min_score: float | None = None  # None: routing off; 0: every model call goes to the small model
    cache: bool = True

    @classmethod
    def from_settings(cls) -> "Policy":
        return cls(
            trim=settings.context_trim,
            margin=settings.context_margin,
            max_context_tokens=settings.context_max_tokens,
            route_min_score=settings.route_min_score if settings.small_model else None,
            cache=settings.cache,
        )


def trim_context(hits: list[dict], margin: float, max_tokens: int) -> tuple[list[dict], list[dict]]:
    """Keep the best chunk always; keep the others only while they score within `margin` of it and the
    context stays under `max_tokens`. Returns (kept, dropped). Chunks far below the best one rarely hold
    the answer, but they are paid for on every request and give a small model more to get confused by."""
    if not hits:
        return [], []
    ranked = sorted(hits, key=lambda h: h["score"], reverse=True)
    kept, dropped = [ranked[0]], []
    used = estimate_tokens(ranked[0]["text"])
    for h in ranked[1:]:
        size = estimate_tokens(h["text"])
        if h["score"] >= ranked[0]["score"] - margin and used + size <= max_tokens:
            kept.append(h)
            used += size
        else:
            dropped.append(h)
    return kept, dropped


def route(top_score: float, min_score: float | None) -> str:
    """'small' when retrieval is confident (one chunk clearly matches: a lookup, not a judgement call),
    otherwise 'large'. Uses the score retrieval already computed, so routing itself costs nothing."""
    if min_score is None:
        return "large"
    return "small" if top_score >= min_score else "large"


def namespace(*parts: str) -> str:
    """Cache entries only match within the same embedding model, chat models and prompt:
    changing any of them must not serve answers produced by the old setup."""
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


@dataclass
class CacheEntry:
    vector: np.ndarray
    question: str
    value: dict
    created: float
    hits: int = 0


@dataclass
class SemanticCache:
    """In-process cache keyed by question embedding (cosine similarity), with TTL and a size cap.

    Per process and lost on restart: several replicas would each warm their own copy. In production the
    same idea lives in Redis or a pgvector table, versioned by index and prompt."""
    min_similarity: float = 0.92
    ttl_s: float = 86400
    max_entries: int = 1000
    clock: callable = time.monotonic
    entries: dict[str, list[CacheEntry]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    stats: dict = field(default_factory=lambda: {"lookups": 0, "hits": 0, "stores": 0})

    @classmethod
    def from_settings(cls) -> "SemanticCache":
        return cls(settings.cache_min_similarity, settings.cache_ttl_s, settings.cache_max_entries)

    @staticmethod
    def _unit(vector) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def get(self, ns: str, vector) -> tuple[dict, float, str] | None:
        """(cached value, similarity, cached question) for the closest fresh entry above the threshold."""
        v = self._unit(vector)
        now = self.clock()
        with self.lock:
            self.stats["lookups"] += 1
            bucket = [e for e in self.entries.get(ns, []) if now - e.created < self.ttl_s]
            self.entries[ns] = bucket
            if not bucket:
                return None
            sims = np.stack([e.vector for e in bucket]) @ v
            best = int(np.argmax(sims))
            if sims[best] < self.min_similarity:
                return None
            bucket[best].hits += 1
            self.stats["hits"] += 1
            return bucket[best].value, float(sims[best]), bucket[best].question

    def put(self, ns: str, vector, question: str, value: dict) -> None:
        with self.lock:
            bucket = self.entries.setdefault(ns, [])
            bucket.append(CacheEntry(self._unit(vector), question, value, self.clock()))
            if sum(len(b) for b in self.entries.values()) > self.max_entries:
                oldest = min((b for b in self.entries.values() if b), key=lambda b: b[0].created)
                oldest.pop(0)  # oldest first (entries are appended in time order)
            self.stats["stores"] += 1

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()


cache = SemanticCache.from_settings()
