from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class QueryRequest(BaseModel):
    query: str = Field(..., description="The query regarding financial regulations (e.g., 'Was algo trading allowed pre-2024?')")
    limit: int = Field(5, description="Maximum number of context chunks to retrieve.")

class SourceMetadata(BaseModel):
    reg_name: str
    article: str
    date: str
    page: int
    chunk_index: int

class SourceChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: SourceMetadata

class QueryResponse(BaseModel):
    answer: str = Field(..., description="The synthesized compliance answer from the LLM.")
    source_articles: List[str] = Field(..., description="List of regulation articles cited.")
    confidence_score: float = Field(..., description="LLM's confidence score in the answer (0.0 to 1.0).")
    temporal_compliance: str = Field(..., description="Compliance status under the temporal scope of the query.")
    sources: List[SourceChunk] = Field(..., description="Context document chunks retrieved from the vector database.")
    latency_ms: int = Field(..., description="Total processing time in milliseconds.")
