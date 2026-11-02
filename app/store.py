"""pgvector-backed chunk store. Each row records the embedding model, so a re-index can be versioned."""
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.chunking import Chunk

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table} (
    id bigserial PRIMARY KEY,
    source text NOT NULL,
    heading text NOT NULL,
    text text NOT NULL,
    embed_model text NOT NULL,
    embedding vector({dim}) NOT NULL
);
"""


class Store:
    def __init__(self, database_url: str, table: str = "chunks"):
        if not table.isidentifier():
            raise ValueError(f"bad table name: {table}")
        self.table = table
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    def reset(self, dim: int) -> None:
        self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")
        self.conn.execute(SCHEMA.format(dim=dim, table=self.table))

    def add(self, chunks: list[Chunk], vectors: list[list[float]], embed_model: str) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (source, heading, text, embed_model, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(c.source, c.heading, c.text, embed_model, np.array(v)) for c, v in zip(chunks, vectors)],
            )

    def search(self, vector: list[float], k: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT source, heading, text, 1 - (embedding <=> %s) AS score "
            f"FROM {self.table} ORDER BY embedding <=> %s LIMIT %s",
            (np.array(vector), np.array(vector), k),
        ).fetchall()
        return [{"source": r[0], "heading": r[1], "text": r[2], "score": float(r[3])} for r in rows]
