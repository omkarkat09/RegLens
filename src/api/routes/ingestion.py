import os
import shutil
import tempfile
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from src.api.schemas.ingestion import IngestionPathRequest, IngestionResponse
from src.ingestion.parser import parse_document
from src.indexing.qdrant_client import index_chunks

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingestion", tags=["Ingestion"])

@router.post("/path", response_model=IngestionResponse)
def ingest_by_local_path(request: IngestionPathRequest):
    """
    Triggers document parsing and indexing using a local file path.
    Useful for local administration and bulk scripting.
    """
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=400, detail=f"File not found at path: {request.file_path}")
        
    try:
        # Parse document into chunks with metadata
        logger.info(f"Parsing document at local path: {request.file_path}")
        chunks = parse_document(
            file_path=request.file_path,
            reg_name=request.reg_name,
            reg_date=request.reg_date
        )
        
        if not chunks:
            raise HTTPException(status_code=422, detail="No readable content could be extracted from the PDF.")
            
        # Extract metadata from the first chunk for reporting
        meta = chunks[0]["metadata"]
        reg_name = meta["reg_name"]
        reg_date = meta["date"]
        
        # Index chunks into Qdrant
        logger.info(f"Indexing {len(chunks)} chunks into Qdrant...")
        indexed_count = index_chunks(chunks)
        
        return IngestionResponse(
            message="Document parsed and indexed successfully.",
            chunks_count=indexed_count,
            reg_name=reg_name,
            date=reg_date
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed for path {request.file_path}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion process failed: {str(e)}")


@router.post("/upload", response_model=IngestionResponse)
async def ingest_by_upload(
    file: UploadFile = File(..., description="PDF regulation document to ingest"),
    reg_name: Optional[str] = Form(None, description="Regulation name (e.g. 'mifid_ii')"),
    reg_date: Optional[str] = Form(None, description="Publication date as YYYY-MM-DD")
):
    """
    Accepts direct file upload, extracts, and indexes regulatory contents.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    # Save the uploaded file to a temporary file
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, file.filename)
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Received upload. Saved to temp path: {temp_path}")
        
        chunks = parse_document(
            file_path=temp_path,
            reg_name=reg_name,
            reg_date=reg_date
        )
        
        if not chunks:
            raise HTTPException(status_code=422, detail="No readable text extracted from the PDF.")
            
        meta = chunks[0]["metadata"]
        
        # Index in Qdrant
        indexed_count = index_chunks(chunks)
        
        return IngestionResponse(
            message="Uploaded document parsed and indexed successfully.",
            chunks_count=indexed_count,
            reg_name=meta["reg_name"],
            date=meta["date"]
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed for uploaded file: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion process failed: {str(e)}")
        
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

# Make Optional importable
from typing import Optional
