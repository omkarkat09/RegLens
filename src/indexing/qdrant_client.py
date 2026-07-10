import uuid
import logging
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models
from src.config import settings
from src.indexing.embeddings import embed_dense, embed_sparse, embed_query_dense

logger = logging.getLogger(__name__)

# Initialize Qdrant Client
_client = None

def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    return _client

def init_collection(collection_name: str = "reglens_chunks") -> None:
    """Creates the collection with dense and sparse vector configurations, and sets up indexing."""
    client = get_qdrant_client()
    
    # Check if collection already exists
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    
    if exists:
        logger.info(f"Collection '{collection_name}' already exists. Skipping initialization.")
        return
        
    logger.info(f"Creating collection '{collection_name}' with dense + sparse vector support...")
    
    # Get dense embedding dimension dynamically
    dummy_vector = embed_query_dense("test")
    dimension = len(dummy_vector)
    
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(
                    on_disk=True  # Save RAM by writing sparse index to disk
                )
            )
        }
    )
    
    # Create payload indexes for metadata filtering
    logger.info("Creating payload indexes for fast filtering...")
    client.create_payload_index(
        collection_name=collection_name,
        field_name="reg_name",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="article",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="date",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
    
    logger.info(f"Collection '{collection_name}' initialized successfully.")

def index_chunks(chunks: List[Dict[str, Any]], collection_name: str = "reglens_chunks", batch_size: int = 50) -> int:
    """
    Indexes a list of parsed chunks (with metadata) into Qdrant.
    Generates embeddings in batches to conserve memory.
    """
    client = get_qdrant_client()
    init_collection(collection_name)
    
    total_indexed = 0
    
    # Process in batches
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        texts = [item["text"] for item in batch]
        
        # Embed batch
        dense_vectors = embed_dense(texts)
        sparse_vectors = embed_sparse(texts)
        
        points = []
        for idx, item in enumerate(batch):
            # Generate deterministic UUID based on text to prevent duplicate indexing
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{item['metadata']['reg_name']}_{item['metadata']['page']}_{item['metadata']['chunk_index']}_{item['text'][:100]}"))
            
            # Format sparse vector
            sparse_val = sparse_vectors[idx]
            qdrant_sparse = models.SparseVector(
                indices=sparse_val["indices"],
                values=sparse_val["values"]
            )
            
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vectors[idx],
                        "sparse": qdrant_sparse
                    },
                    payload={
                        "text": item["text"],
                        **item["metadata"]
                    }
                )
            )
            
        # Upsert into Qdrant
        client.upsert(
            collection_name=collection_name,
            points=points
        )
        total_indexed += len(batch)
        logger.info(f"Indexed {total_indexed}/{len(chunks)} chunks...")
        
    return total_indexed
