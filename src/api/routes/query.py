import time
import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from src.api.schemas.query import QueryRequest, QueryResponse, SourceChunk, SourceMetadata
from src.db.session import get_db
from src.db.models import AuditLog
from src.retrieval.searcher import hybrid_search
from src.retrieval.reranker import rerank_results
from src.llm.client import generate_compliance_answer
from src.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["Query"])

@router.post("", response_model=QueryResponse)
async def query_regulatory_database(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """
    Executes a hybrid RAG query:
    1. Routes query and fetches matching dense/sparse chunks with metadata filters.
    2. Re-ranks results.
    3. Synthesizes answers using a local or cloud LLM with JSON constraints.
    4. Records the query session in the PostgreSQL audit log.
    """
    start_time = time.time()
    
    try:
        # Step 1: Hybrid search (combines dense and sparse indices + filter routing)
        initial_hits = hybrid_search(request.query, limit=request.limit)
        
        # Step 2: Re-ranking (if enabled)
        reranked_hits = rerank_results(request.query, initial_hits)
        
        # Step 3: LLM generation
        llm_answer, llm_latency = await generate_compliance_answer(request.query, reranked_hits)
        
        # Calculate overall endpoint latency
        total_latency_ms = int((time.time() - start_time) * 1000)
        
        # Step 4: Audit logging
        # Serialize sources to store inside PostgreSQL JSON column
        sources_payload = [
            {
                "id": hit["id"],
                "text": hit["text"],
                "score": hit["score"],
                "metadata": hit["metadata"]
            }
            for hit in reranked_hits
        ]
        
        audit_entry = AuditLog(
            query=request.query,
            answer=llm_answer.answer,
            sources=sources_payload,
            llm_model=settings.LLM_MODEL,
            latency_ms=total_latency_ms
        )
        
        db.add(audit_entry)
        db.commit()
        db.refresh(audit_entry)
        
        # Format sources for response schema validation
        formatted_sources = [
            SourceChunk(
                id=hit["id"],
                text=hit["text"],
                score=hit["score"],
                metadata=SourceMetadata(**hit["metadata"])
            )
            for hit in reranked_hits
        ]
        
        return QueryResponse(
            answer=llm_answer.answer,
            source_articles=llm_answer.source_articles,
            confidence_score=llm_answer.confidence_score,
            temporal_compliance=llm_answer.temporal_compliance,
            sources=formatted_sources,
            latency_ms=total_latency_ms
        )
        
    except Exception as e:
        logger.error(f"Error executing regulatory query: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An internal error occurred during query execution: {str(e)}"
        )
