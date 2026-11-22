import logging
from typing import Any

from qdrant_client.http import models

from src.config import settings
from src.indexing.embeddings import embed_query_dense, embed_query_sparse
from src.indexing.qdrant_client import get_qdrant_client
from src.retrieval.router import route_query

logger = logging.getLogger(__name__)


def build_qdrant_filter(celex_ids: list[str], corpus_version: str) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(key="celex_id", match=models.MatchAny(any=celex_ids)),
        models.FieldCondition(key="corpus_version", match=models.MatchValue(value=corpus_version)),
    ])


def hybrid_search(query: str, collection_name: str = "reglens_chunks", limit: int = 5, celex_ids: list[str] | None = None) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    ids = route_query(query)["celex_ids"] if celex_ids is None else celex_ids
    qdrant_filter = build_qdrant_filter(ids, settings.CORPUS_VERSION) if ids else models.Filter(
        must=[models.FieldCondition(key="corpus_version", match=models.MatchValue(value=settings.CORPUS_VERSION))]
    )
    sparse = embed_query_sparse(query)
    try:
        response = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(query=embed_query_dense(query), using="dense", limit=20),
                models.Prefetch(query=models.SparseVector(**sparse), using="sparse", limit=20),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=qdrant_filter,
            limit=limit,
        )
        return [{
            "id": point.id,
            "text": (point.payload or {}).get("text", ""),
            "score": point.score,
            "metadata": {key: (point.payload or {}).get(key) for key in (
                "celex_id", "article_number", "title", "corpus_version"
            )},
        } for point in response.points]
    except Exception:
        logger.exception("Error during Qdrant search")
        return []
