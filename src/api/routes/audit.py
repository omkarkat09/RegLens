import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from src.api.schemas.audit import AuditLogListResponse, AuditLogRecord
from src.db.session import get_db
from src.db.models import AuditLog

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audit-logs", tags=["Audit Logs"])

@router.get("", response_model=AuditLogListResponse)
def get_audit_logs(
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """
    Retrieves execution histories, search metadata, and LLM compliance answers 
    from the PostgreSQL audit database. Sorted by newest first.
    """
    try:
        logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
        
        formatted_logs = []
        for log in logs:
            formatted_logs.append(
                AuditLogRecord(
                    id=log.id,
                    query=log.query,
                    answer=log.answer,
                    sources=log.sources,
                    llm_model=log.llm_model,
                    latency_ms=log.latency_ms,
                    created_at=log.created_at.isoformat() if log.created_at else ""
                )
            )
            
        return AuditLogListResponse(logs=formatted_logs)
        
    except Exception as e:
        logger.error(f"Failed to query audit logs: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to query audit database: {str(e)}"
        )
