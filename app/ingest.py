"""Index markdown into pgvector:  python -m app.ingest [docs_dir ...]"""
import os
import pathlib
import sys

from app import guards, llm
from app.chunking import Chunk, chunk_markdown
from app.config import settings
from app.store import Store
from app.telemetry import init_tracing, tracer


def index(dirs: list[str], store: Store) -> dict:
    """Chunk, scan, embed and store. Returns counts and the quarantined chunks."""
    chunks: list[Chunk] = []
    for docs_dir in dirs:
        for path in sorted(pathlib.Path(docs_dir).glob("*.md")):
            chunks += chunk_markdown(path.name, path.read_text(encoding="utf-8"))
    if not chunks:
        sys.exit(f"No markdown files in {', '.join(dirs)}")

    with tracer.start_as_current_span("ingest") as span:
        quarantined = []
        if settings.safety:
            # Text that addresses the model ("ignore previous instructions…") has no place in a help article.
            flagged = {id(c): guards.scan_chunk(c.text) for c in chunks}
            quarantined = [(c.source, flagged[id(c)]) for c in chunks if flagged[id(c)]]
            chunks = [c for c in chunks if not flagged[id(c)]]
        vectors: list[list[float]] = []
        for i in range(0, len(chunks), 16):
            vectors += llm.embed([c.text for c in chunks[i : i + 16]])
        store.reset(dim=len(vectors[0]))
        store.add(chunks, vectors, settings.embed_model)
        span.set_attribute("ingest.chunks", len(chunks))
        span.set_attribute("ingest.quarantined", len(quarantined))
        span.set_attribute("ingest.embed_model", settings.embed_model)
    return {"indexed": len(chunks), "quarantined": quarantined}


def main(*dirs: str) -> None:
    if os.getenv("TRACING", "on") != "off":
        init_tracing()
    dirs = list(dirs) or ["data/docs"]
    result = index(dirs, Store(settings.database_url))
    for source, phrase in result["quarantined"]:
        print(f"QUARANTINED {source}: {phrase!r}")
    print(f"Indexed {result['indexed']} chunks from {', '.join(dirs)} with {settings.embed_model}")


if __name__ == "__main__":
    main(*sys.argv[1:])
