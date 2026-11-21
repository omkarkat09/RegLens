import logging
from pydantic import BaseModel, Field
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.config import settings
from src.db.session import engine, Base
from src.api.routes import query, ingestion, audit
from src.retrieval.rag import retrieve, answer, citations_for
from src.index.store import write_audit

# Set up logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Automatically create PostgreSQL database tables on startup.
# This prevents manual database creation errors on cold runs.
try:
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")
except Exception as e:
    logger.critical(f"Database initialization failed: {e}. Ensure PostgreSQL is running.")

app = FastAPI(
    title="RegLens API",
    description="Regulatory Analysis and Compliance Engine (MiFID II, Basel III, GDPR)",
    version="1.0.0"
)

# Enable CORS for front-end access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API module routers
app.include_router(ingestion.router)
app.include_router(query.router)
app.include_router(audit.router)

@app.get("/")
def read_root():
    return {
        "app": "RegLens Regulatory Analysis Engine",
        "status": "healthy",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)

@app.post("/ask")
def ask(request: AskRequest):
    """Answer from the active versioned corpus, with mandatory article citations."""
    hits = retrieve(request.question, request.limit, settings.CORPUS_VERSION)
    response_answer = answer(request.question, hits)
    citations = citations_for(hits)
    write_audit(request.question, response_answer, citations, settings.CORPUS_VERSION)
    return {"answer": response_answer, "citations": citations, "corpus_version": settings.CORPUS_VERSION}
