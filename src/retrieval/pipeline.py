import logging

from src.llm.client import generate_compliance_answer
from src.llm.grammar import RegulationAnswer
from src.retrieval.reranker import rerank_results
from src.retrieval.router import route_query
from src.retrieval.searcher import hybrid_search

logger = logging.getLogger(__name__)


def format_fallback(query: str, retrieved_chunks: list[dict]) -> RegulationAnswer:
    if not retrieved_chunks:
        text = "The active corpus does not contain material sufficient to answer this question."
    else:
        excerpts = []
        for chunk in retrieved_chunks:
            meta = chunk.get("metadata", {})
            citation = f"{meta.get('celex_id', 'Unknown')} Article {meta.get('article_number', 'Unknown')}"
            excerpts.append(f"[{citation}] {' '.join(chunk.get('text', '').split())[:700]}")
        text = "Retrieved primary-law passages:\n\n" + "\n\n".join(excerpts)
    return RegulationAnswer(
        answer=text,
        source_articles=[
            f"{chunk.get('metadata', {}).get('celex_id', 'Unknown')} Article {chunk.get('metadata', {}).get('article_number', 'Unknown')}"
            for chunk in retrieved_chunks
        ],
        confidence_score=0.0,
        temporal_compliance="Not assessed",
    )


async def run_query(query: str, limit: int = 5) -> dict:
    routing = route_query(query)
    retrieved = hybrid_search(query, limit=limit, celex_ids=routing["celex_ids"])
    retrieved = rerank_results(query, retrieved)
    try:
        answer, latency_ms = await generate_compliance_answer(query, retrieved)
    except Exception:
        logger.exception("LLM answer generation failed; returning retrieved citations")
        answer, latency_ms = format_fallback(query, retrieved), 0
    return {"answer": answer, "retrieved_chunks": retrieved, "latency_ms": latency_ms}
