"""Embed every EUR-Lex article and persist it in the versioned pgvector corpus."""
from pathlib import Path
import logging
from src.config import settings
from src.ingestion.chunk import chunk_file
from src.ingestion.schemas import ArticleChunk

def load_articles(raw_dir: str | Path = None) -> list[dict]:
    directory = Path(raw_dir or settings.RAW_DATA_DIR)
    articles = []
    for source in sorted(directory.glob("*.html")):
        articles.extend(chunk_file(source))
    return articles

def embed_corpus(raw_dir: str | Path = None, corpus_version: str | None = None) -> int:
    articles = load_articles(raw_dir)
    if not articles:
        raise FileNotFoundError("No HTML files found. Run `python -m src.ingestion.fetch` first.")
    from src.indexing.qdrant_client import index_chunks

    version = corpus_version or settings.CORPUS_VERSION
    chunks = [ArticleChunk.model_validate({**article, "corpus_version": version}).model_dump() for article in articles]
    return index_chunks(chunks)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(f"Stored {embed_corpus()} articles in corpus version {settings.CORPUS_VERSION}.")
