"""Minimal pgvector store with version-isolated hybrid retrieval."""
from __future__ import annotations
import json
from typing import Any, Iterable
import psycopg2
from psycopg2.extras import Json, RealDictCursor
from src.config import settings

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
  celex TEXT PRIMARY KEY, title TEXT NOT NULL, source_url TEXT, corpus_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id BIGSERIAL PRIMARY KEY, celex TEXT NOT NULL, article TEXT NOT NULL, title TEXT NOT NULL,
  content TEXT NOT NULL, embedding vector(384) NOT NULL, corpus_version TEXT NOT NULL,
  UNIQUE (celex, article, corpus_version)
);
CREATE INDEX IF NOT EXISTS chunks_version_idx ON chunks (corpus_version);
CREATE INDEX IF NOT EXISTS chunks_fts_idx ON chunks USING GIN (to_tsvector('english', content));
CREATE TABLE IF NOT EXISTS audit_log (
  id BIGSERIAL PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL, citations JSONB NOT NULL,
  corpus_version TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

def connection():
    return psycopg2.connect(settings.DATABASE_URL)

def initialise() -> None:
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute(DDL)

def _vector(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(value):.8g}" for value in values) + "]"

def upsert_chunks(chunks: list[dict], embeddings: list[list[float]], corpus_version: str) -> int:
    if len(chunks) != len(embeddings):
        raise ValueError("Every article must have exactly one embedding")
    initialise()
    sql = """
    INSERT INTO chunks (celex, article, title, content, embedding, corpus_version)
    VALUES (%s, %s, %s, %s, %s::vector, %s)
    ON CONFLICT (celex, article, corpus_version) DO UPDATE SET
      title=EXCLUDED.title, content=EXCLUDED.content, embedding=EXCLUDED.embedding
    """
    with connection() as conn, conn.cursor() as cursor:
        for celex in {chunk["celex"] for chunk in chunks}:
            cursor.execute(
                "INSERT INTO documents (celex, title, source_url, corpus_version) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (celex) DO UPDATE SET title=EXCLUDED.title, source_url=EXCLUDED.source_url, corpus_version=EXCLUDED.corpus_version",
                (celex, celex, f"https://eur-lex.europa.eu/eli/reg/{celex}/oj", corpus_version),
            )
        for chunk, embedding in zip(chunks, embeddings):
            cursor.execute(sql, (chunk["celex"], chunk["article"], chunk["title"], chunk["text"], _vector(embedding), corpus_version))
    return len(chunks)

def hybrid_search(question: str, embedding: list[float], corpus_version: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fuse lexical and vector rankings with reciprocal-rank fusion in SQL."""
    sql = """
    WITH query AS (SELECT %s::vector AS embedding, websearch_to_tsquery('english', %s) AS terms),
    dense AS (SELECT id, row_number() OVER (ORDER BY embedding <=> query.embedding) AS rank FROM chunks, query WHERE corpus_version=%s ORDER BY embedding <=> query.embedding LIMIT 40),
    lexical AS (SELECT id, row_number() OVER (ORDER BY ts_rank_cd(to_tsvector('english', content), query.terms) DESC) AS rank FROM chunks, query WHERE corpus_version=%s AND query.terms @@ to_tsvector('english', content) ORDER BY ts_rank_cd(to_tsvector('english', content), query.terms) DESC LIMIT 40),
    fused AS (SELECT id, SUM(score) AS score FROM (SELECT id, 1.0/(60+rank) score FROM dense UNION ALL SELECT id, 1.0/(60+rank) score FROM lexical) r GROUP BY id)
    SELECT c.celex, c.article, c.title, c.content, fused.score FROM fused JOIN chunks c USING (id) ORDER BY fused.score DESC LIMIT %s
    """
    with connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(sql, (_vector(embedding), question, corpus_version, corpus_version, limit))
        return [dict(row) for row in cursor.fetchall()]

def write_audit(question: str, answer: str, citations: list[dict], corpus_version: str) -> None:
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute("INSERT INTO audit_log (question, answer, citations, corpus_version) VALUES (%s, %s, %s, %s)", (question, answer, Json(citations), corpus_version))
