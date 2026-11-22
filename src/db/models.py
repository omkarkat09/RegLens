import datetime
from sqlalchemy import Column, Integer, Text, DateTime, JSON, String
from src.db.session import Base

class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    query = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    # sources will store structured document chunks, regulation name, article, and scores as JSON
    sources = Column(JSON, nullable=False, default=list)
    llm_model = Column(String(100), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "query": self.query,
            "answer": self.answer,
            "sources": self.sources,
            "llm_model": self.llm_model,
            "latency_ms": self.latency_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }


class Document(Base):
    __tablename__ = "documents"

    celex = Column(String, primary_key=True)
    title = Column(Text, nullable=False)
    source_url = Column(Text, nullable=False)
    corpus_version = Column(String, nullable=False)
