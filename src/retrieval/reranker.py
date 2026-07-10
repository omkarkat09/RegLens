import logging
from typing import List, Dict, Any
import httpx
from src.config import settings

logger = logging.getLogger(__name__)

# Lazy loaded local cross-encoder model
_local_reranker = None

def get_local_reranker():
    global _local_reranker
    if _local_reranker is None:
        try:
            from fastembed import TextReranking
            # BAAI/bge-reranker-base is standard (~270MB)
            _local_reranker = TextReranking(model_name="BAAI/bge-reranker-base")
        except Exception as e:
            logger.error(f"Failed to load fastembed TextReranking: {e}")
            raise e
    return _local_reranker

def rerank_local(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reranks search hits locally using fastembed ONNX cross-encoder."""
    if not hits:
        return []
        
    reranker = get_local_reranker()
    documents = [hit["text"] for hit in hits]
    
    # Rerank returns generator of RerankResult containing (index, score)
    try:
        results = list(reranker.rerank(query, documents))
        
        # Sort hits by new scores
        reranked_hits = []
        for result in sorted(results, key=lambda x: x.score, reverse=True):
            hit = hits[result.index].copy()
            # Update score to cross-encoder score
            hit["score"] = float(result.score)
            reranked_hits.append(hit)
            
        return reranked_hits
    except Exception as e:
        logger.error(f"Local reranking failed: {e}. Falling back to original order.")
        return hits

def rerank_cohere(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reranks search hits using the Cohere Rerank API (offloads computation)."""
    if not hits:
        return []
        
    if not settings.COHERE_API_KEY:
        logger.warning("COHERE_API_KEY not configured. Falling back to original order.")
        return hits
        
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "authorization": f"Bearer {settings.COHERE_API_KEY}"
    }
    
    data = {
        "model": "rerank-english-v3.0",
        "query": query,
        "documents": [hit["text"] for hit in hits],
        "top_n": len(hits)
    }
    
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(
                "https://api.cohere.com/v1/rerank",
                headers=headers,
                json=data
            )
            
            if response.status_code != 200:
                logger.error(f"Cohere API error ({response.status_code}): {response.text}")
                return hits
                
            results = response.json().get("results", [])
            
            reranked_hits = []
            for item in results:
                idx = item["index"]
                hit = hits[idx].copy()
                hit["score"] = float(item["relevance_score"])
                reranked_hits.append(hit)
                
            return reranked_hits
            
    except Exception as e:
        logger.error(f"Cohere reranking request failed: {e}. Falling back to original order.")
        return hits

def rerank_results(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Dispatches search hits to the configured re-ranker provider."""
    provider = settings.RERANKER_PROVIDER.lower()
    
    if provider == "none" or not hits:
        return hits
    elif provider == "cohere":
        return rerank_cohere(query, hits)
    elif provider == "fastembed":
        return rerank_local(query, hits)
    else:
        logger.warning(f"Unknown reranker provider '{provider}'. Returning original results.")
        return hits
