import datetime
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class AuditLogRecord(BaseModel):
    id: int
    query: str
    answer: str
    sources: List[Dict[str, Any]] = Field(..., description="JSON sources used in the query.")
    llm_model: Optional[str] = None
    latency_ms: Optional[int] = None
    created_at: str

class AuditLogListResponse(BaseModel):
    logs: List[AuditLogRecord]
