from typing import List, Dict, Any
from fastembed import TextEmbedding, SparseTextEmbedding
from src.config import settings

# Lazy loaded singletons for models
_dense_model = None
_sparse_model = None

def get_dense_model() -> TextEmbedding:
    global _dense_model
    if _dense_model is None:
        # fastembed caches models in a local directory (e.g. ./fastembed_cache)
        # default model is BAAI/bge-small-en-v1.5 which is very small (~133MB) and runs on CPU
        _dense_model = TextEmbedding(model_name=settings.DENSE_MODEL_NAME)
    return _dense_model

def get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        # Default sparse model is prithivida/Splade_PP_en_v1 (efficient lexical search)
        _sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_MODEL_NAME)
    return _sparse_model

def embed_dense(texts: List[str]) -> List[List[float]]:
    """Generates dense embeddings for a list of texts."""
    if not texts:
        return []
    model = get_dense_model()
    return [vector.tolist() for vector in model.embed(texts)]

def embed_sparse(texts: List[str]) -> List[Dict[str, Any]]:
    """Generates sparse embeddings for a list of texts (SPLADE)."""
    if not texts:
        return []
    model = get_sparse_model()
    sparse_embeddings = []
    for se in model.embed(texts):
        sparse_embeddings.append({
            "indices": se.indices.tolist(),
            "values": se.values.tolist()
        })
    return sparse_embeddings

def embed_query_dense(query: str) -> List[float]:
    """Helper to embed a single query string for dense retrieval."""
    return embed_dense([query])[0]

def embed_query_sparse(query: str) -> Dict[str, Any]:
    """Helper to embed a single query string for sparse retrieval."""
    return embed_sparse([query])[0]
