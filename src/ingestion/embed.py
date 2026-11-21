"""Embed every EUR-Lex article and persist it in the versioned pgvector corpus."""
from pathlib import Path
import logging
from src.config import settings
from src.ingestion.chunk import chunk_file
from src.index.store import upsert_chunks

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
    # Delayed import keeps article parsing and its unit tests usable before the
    # optional model package is installed.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    vectors = model.encode([article["text"] for article in articles], normalize_embeddings=True, show_progress_bar=True)
    return upsert_chunks(articles, vectors.tolist(), corpus_version or settings.CORPUS_VERSION)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(f"Stored {embed_corpus()} articles in corpus version {settings.CORPUS_VERSION}.")
