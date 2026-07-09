"""Shared configuration and helpers for the local RAG pipeline."""

from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "docs"
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "docs"

# Pinned local embedding model (384-dim). Ingest and query MUST use the same model.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1500  # target chunk length, characters
CHUNK_OVERLAP = 200  # characters carried over between consecutive chunks


def get_embedder():
    # Deferred import: torch/sentence-transformers take seconds to load.
    from sentence_transformers import SentenceTransformer

    try:
        # Load from the local HF cache without any network calls — works
        # offline once the model has been downloaded, and is faster.
        return SentenceTransformer(EMBED_MODEL, local_files_only=True)
    except Exception:
        # Not cached yet: download from the Hub (needs network this once).
        return SentenceTransformer(EMBED_MODEL)


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(DB_DIR))


def get_collection(create: bool = True):
    """Open the vector collection.

    Embeddings are always computed explicitly with sentence-transformers and
    passed to Chroma, so no Chroma embedding function is configured here.
    """
    client = get_client()
    if create:
        return client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
    return client.get_collection(COLLECTION_NAME)
