import logging
from typing import List, Dict, Any, Optional
from qdrant_client.http import models
from src.config import settings
from src.indexing.qdrant_client import get_qdrant_client
from src.indexing.embeddings import embed_query_dense, embed_query_sparse
from src.retrieval.router import route_query

logger = logging.getLogger(__name__)

def build_qdrant_filter(reg_names: List[str], date_filter: Optional[Dict[str, str]]) -> Optional[models.Filter]:
    """Converts routing metadata into Qdrant filter conditions."""
    must_conditions = []
    
    # 1. Regulation name filter
    if reg_names:
        if len(reg_names) == 1:
            must_conditions.append(
                models.FieldCondition(
                    key="reg_name",
                    match=models.MatchValue(value=reg_names[0])
                )
            )
        else:
            # Match any of the specified regulations
            should_conditions = [
                models.FieldCondition(key="reg_name", match=models.MatchValue(value=r))
                for r in reg_names
            ]
            must_conditions.append(
                models.Filter(should=should_conditions)
            )
            
    # 2. Date range filter
    if date_filter:
        range_args = {}
        if "gte" in date_filter:
            range_args["gte"] = date_filter["gte"]
        if "lte" in date_filter:
            range_args["lte"] = date_filter["lte"]
            
        must_conditions.append(
            models.FieldCondition(
                key="date",
                range=models.Range(**range_args)
            )
        )
        
    if not must_conditions:
        return None
        
    return models.Filter(must=must_conditions)

def hybrid_search(
    query: str,
    collection_name: str = "reglens_chunks",
    limit: int = 5
) -> List[Dict[str, Any]]:
    """
    Executes hybrid search (dense + sparse vector search fused via RRF) 
    with automatic query routing and metadata filtering.
    """
    client = get_qdrant_client()
    
    # 1. Route the query to extract filters
    routing = route_query(query)
    reg_names = routing["reg_names"]
    date_filter = routing["date_filter"]
    
    logger.info(f"Query Routing -> targeted regs: {reg_names}, temporal filter: {date_filter}")
    
    # Build search filter
    qdrant_filter = build_qdrant_filter(reg_names, date_filter)
    
    # 2. Generate embeddings
    dense_vec = embed_query_dense(query)
    sparse_vec_data = embed_query_sparse(query)
    
    qdrant_sparse = models.SparseVector(
        indices=sparse_vec_data["indices"],
        values=sparse_vec_data["values"]
    )
    
    # 3. Query Qdrant with hybrid prefetch and RRF fusion
    # Prefetch pulls top 20 dense and top 20 sparse candidate chunks,
    # then RRF blends them into a final top limit results.
    try:
        response = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=20
                ),
                models.Prefetch(
                    query=qdrant_sparse,
                    using="sparse",
                    limit=20
                )
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),
            query_filter=qdrant_filter,
            limit=limit
        )
        
        results = []
        for point in response.points:
            payload = point.payload or {}
            results.append({
                "id": point.id,
                "text": payload.get("text", ""),
                "score": point.score,
                "metadata": {
                    "reg_name": payload.get("reg_name"),
                    "article": payload.get("article"),
                    "date": payload.get("date"),
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index")
                }
            })
        return results
        
    except Exception as e:
        logger.error(f"Error during Qdrant search: {str(e)}")
        # If collection doesn't exist, return empty list
        return []
