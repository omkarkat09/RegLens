"""Article-level retrieval and answer generation for the public ``/ask`` API."""
from __future__ import annotations
import logging
from openai import OpenAI
from src.config import settings
from src.index.store import hybrid_search as store_search

logger = logging.getLogger(__name__)
_model = None

def _embed(question: str) -> list[float]:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model.encode([question], normalize_embeddings=True)[0].tolist()

def retrieve(question: str, limit: int = 5, corpus_version: str | None = None) -> list[dict]:
    return store_search(question, _embed(question), corpus_version or settings.CORPUS_VERSION, limit)

def citations_for(hits: list[dict]) -> list[dict[str, str]]:
    return [{"celex": hit["celex"], "article": hit["article"]} for hit in hits]

def fallback_answer(hits: list[dict]) -> str:
    if not hits:
        return "The active corpus does not contain material sufficient to answer this question."
    excerpts = []
    for hit in hits:
        text = " ".join(hit["content"].split())
        excerpts.append(f"[{hit['celex']} Art. {hit['article']}] {text[:700]}")
    return "Retrieved primary-law passages:\n\n" + "\n\n".join(excerpts)

def answer(question: str, hits: list[dict]) -> str:
    """Use the configured local LLM, falling back to source passages on failure."""
    if not hits:
        return fallback_answer(hits)
    context = "\n\n".join(f"[{h['celex']} Art. {h['article']}]\n{h['content']}" for h in hits)
    prompt = (
        "Answer only from the primary-law passages below. Cite every factual claim using the exact "
        "bracket citation supplied. If the passages do not answer the question, say so.\n\n"
        f"Question: {question}\n\nPassages:\n{context}"
    )
    try:
        client = OpenAI(api_key=settings.LLM_API_KEY or "ollama", base_url=settings.LLM_API_BASE)
        response = client.chat.completions.create(model=settings.LLM_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0)
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError("LLM returned no text")
        return text
    except Exception as exc:  # Ollama is intentionally optional for local ingestion/eval.
        logger.warning("LLM unavailable; returning cited retrieval fallback: %s", exc)
        return fallback_answer(hits)
