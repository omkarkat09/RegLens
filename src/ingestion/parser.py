import os
import re
from typing import List, Dict, Any, Optional
import pdfplumber
import httpx
from src.config import settings

def clean_text(text: str) -> str:
    """Basic text cleanup."""
    if not text:
        return ""
    # Normalize whitespaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_article_number(text: str) -> Optional[str]:
    """
    Scans text to see if an Article declaration is present.
    Matches forms like: 'Article 12', 'Article 12a', 'Article XII', 'Article 4(1)'
    """
    # Regex to find "Article" followed by Roman numerals, numbers, or section identifiers
    pattern = r"(?i)\barticle\s+(\d+\([0-9a-zA-Z]\)|\d+[a-z]?\b|[ivxlcdm]+\b)"
    match = re.search(pattern, text)
    if match:
        return f"Article {match.group(1)}"
    return None

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Splits a long string into overlapping chunks."""
    if not text:
        return []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # Advance by chunk_size - overlap
        start += (chunk_size - overlap)
        if start >= len(text) or len(chunk) < chunk_size:
            break
            
    return chunks

def parse_pdf_local(file_path: str, reg_name: str, reg_date: str) -> List[Dict[str, Any]]:
    """
    Parses a PDF locally using pdfplumber.
    Keeps dependencies lightweight and runs perfectly on 8GB RAM.
    """
    chunks_with_metadata = []
    current_article = "General"
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at {file_path}")
        
    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            text = page.extract_text()
            if not text:
                continue
                
            # Check for tables on the page
            tables = page.extract_tables()
            table_text_blocks = []
            for table in tables:
                # Format table as simple markdown-like rows
                rows = []
                for row in table:
                    # Filter out None values and clean cells
                    cleaned_row = [clean_text(str(cell)) if cell is not None else "" for cell in row]
                    if any(cleaned_row):
                        rows.append(" | ".join(cleaned_row))
                if rows:
                    table_text_blocks.append("\n".join(rows))
            
            # Combine regular text and table text
            combined_text = text
            if table_text_blocks:
                combined_text += "\n\n--- Tables Extracted ---\n" + "\n\n".join(table_text_blocks)
                
            # Scan page text for article context before chunking
            page_article = extract_article_number(combined_text)
            if page_article:
                current_article = page_article
                
            # Generate overlapping chunks for the page's text
            text_chunks = chunk_text(combined_text)
            for idx, raw_chunk in enumerate(text_chunks):
                cleaned_chunk = clean_text(raw_chunk)
                if not cleaned_chunk or len(cleaned_chunk) < 20: # skip tiny noise chunks
                    continue
                    
                # Scan specifically inside the chunk for article context to override page context if present
                chunk_article = extract_article_number(cleaned_chunk)
                chunk_article_to_use = chunk_article if chunk_article else current_article
                if chunk_article:
                    current_article = chunk_article # update state for subsequent chunks
                    
                chunks_with_metadata.append({
                    "text": cleaned_chunk,
                    "metadata": {
                        "reg_name": reg_name,
                        "article": chunk_article_to_use,
                        "date": reg_date,
                        "page": page_num,
                        "chunk_index": idx
                    }
                })
                
    return chunks_with_metadata

def parse_pdf_unstructured(file_path: str, reg_name: str, reg_date: str) -> List[Dict[str, Any]]:
    """
    Parses a PDF using the Unstructured Serverless API.
    Offloads heavy OCR and structural layout analysis to the cloud.
    """
    if not settings.UNSTRUCTURED_API_KEY:
        raise ValueError("UNSTRUCTURED_API_KEY is not configured in environment variables.")
        
    chunks_with_metadata = []
    
    headers = {
        "accept": "application/json",
        "unstructured-api-key": settings.UNSTRUCTURED_API_KEY
    }
    
    # Unstructured parameters
    # strategy="hi_res" is high-fidelity layout parsing, "fast" is quicker text parsing
    data = {
        "strategy": "fast",
        "chunking_strategy": "by_title",
        "combine_under_n_chars": 500,
        "max_characters": 1000,
    }
    
    with open(file_path, "rb") as f:
        files = {"files": (os.path.basename(file_path), f, "application/pdf")}
        
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                settings.UNSTRUCTURED_API_URL,
                headers=headers,
                data=data,
                files=files
            )
            
            if response.status_code != 200:
                raise Exception(f"Unstructured API error ({response.status_code}): {response.text}")
                
            elements = response.json()
            
    current_article = "General"
    
    for idx, el in enumerate(elements):
        text = el.get("text", "")
        el_metadata = el.get("metadata", {})
        page_num = el_metadata.get("page_number", 1)
        
        # Unstructured separates elements. We check if this element declares an Article
        detected_article = extract_article_number(text)
        if detected_article:
            current_article = detected_article
            
        cleaned_text = clean_text(text)
        if not cleaned_text:
            continue
            
        chunks_with_metadata.append({
            "text": cleaned_text,
            "metadata": {
                "reg_name": reg_name,
                "article": detected_article if detected_article else current_article,
                "date": reg_date,
                "page": page_num,
                "chunk_index": idx
            }
        })
        
    return chunks_with_metadata

def parse_document(file_path: str, reg_name: Optional[str] = None, reg_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Auto-detects name and date from filename if not specified, 
    then parses document using local or cloud parser based on config.
    """
    filename = os.path.basename(file_path)
    
    # Try to extract regulation name and date from filename, e.g. "mifid_ii_2024_01_01.pdf"
    if not reg_name or not reg_date:
        # Default fallbacks
        inferred_name = os.path.splitext(filename)[0]
        inferred_date = "2024-01-01"
        
        # Look for YYYY-MM-DD or YYYY_MM_DD
        date_match = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", filename)
        if date_match:
            inferred_date = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"
            # Strip date from name
            inferred_name = filename[:date_match.start()].strip("-_ ")
            
        if not reg_name:
            reg_name = inferred_name.lower().replace(" ", "_")
        if not reg_date:
            reg_date = inferred_date
            
    # Dispatch parser
    if settings.PARSER_TYPE == "unstructured_api":
        return parse_pdf_unstructured(file_path, reg_name, reg_date)
    else:
        return parse_pdf_local(file_path, reg_name, reg_date)
