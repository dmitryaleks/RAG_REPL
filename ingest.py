"""Script A — deterministic ingestion.

Parses .txt/.md files from a docs folder, chunks them deterministically,
embeds each chunk with a pinned local sentence-transformers model, and
persists the vectors in a local ChromaDB store.

Re-running on an unchanged corpus is a no-op (stable chunk IDs + per-file
content hashes); changed files are re-ingested, deleted files are purged.

Usage:
    python ingest.py [--docs docs] [--rebuild]
"""

import argparse
import hashlib
import sys
from pathlib import Path

from common import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DOCS_DIR,
    get_client,
    get_collection,
    get_embedder,
)

# File names/content can contain characters outside the Windows console codepage.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SUPPORTED_SUFFIXES = {".txt", ".md"}
EMBED_BATCH_SIZE = 64


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Deterministically split text into ~size-char chunks on paragraph boundaries.

    Pure function of its inputs: the same text always yields the same chunks.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Hard-split any single paragraph longer than the chunk size at fixed offsets.
    pieces: list[str] = []
    for para in paragraphs:
        while len(para) > size:
            pieces.append(para[:size])
            para = para[size - overlap :]
        if para:
            pieces.append(para)

    # Greedily pack pieces into chunks, carrying a tail overlap between chunks.
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{piece}" if tail else piece
    if current:
        chunks.append(current)
    return chunks


def read_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def find_source_files(docs_dir: Path) -> list[Path]:
    files = [
        p
        for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    # Sorted by relative path so processing order is deterministic.
    return sorted(files, key=lambda p: p.relative_to(docs_dir).as_posix())


def stored_file_hashes(collection) -> dict[str, str]:
    """Map of source relpath -> file_sha256 currently stored in the collection."""
    hashes: dict[str, str] = {}
    existing = collection.get(include=["metadatas"])
    for meta in existing["metadatas"] or []:
        hashes[meta["source"]] = meta["file_sha256"]
    return hashes


def ingest_file(collection, embedder, rel: str, text: str, file_hash: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    ids = [sha256(f"{rel}:{i}:{chunk}") for i, chunk in enumerate(chunks)]
    embeddings = embedder.encode(
        chunks,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    metadatas = [
        {"source": rel, "chunk_index": i, "file_sha256": file_hash}
        for i in range(len(chunks))
    ]
    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    return len(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest .txt/.md files into the local vector DB.")
    parser.add_argument("--docs", type=Path, default=DOCS_DIR, help="Folder containing .txt/.md files")
    parser.add_argument("--rebuild", action="store_true", help="Drop the collection and re-ingest everything")
    args = parser.parse_args()

    docs_dir = args.docs.resolve()
    if not docs_dir.is_dir():
        print(f"error: docs folder not found: {docs_dir}", file=sys.stderr)
        return 1

    if args.rebuild:
        client = get_client()
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Dropped existing collection.")
        except Exception:
            pass  # nothing to drop

    collection = get_collection(create=True)
    files = find_source_files(docs_dir)
    if not files:
        print(f"No .txt/.md files found under {docs_dir}")
        return 0

    stored = stored_file_hashes(collection)
    on_disk: set[str] = set()

    print(f"Loading embedding model (first run downloads it)...")
    embedder = get_embedder()

    changed = skipped = new_chunks = 0
    for path in files:
        rel = path.relative_to(docs_dir).as_posix()
        on_disk.add(rel)
        text = read_text(path)
        file_hash = sha256(text)

        if stored.get(rel) == file_hash:
            skipped += 1
            continue

        if rel in stored:
            collection.delete(where={"source": rel})
        count = ingest_file(collection, embedder, rel, text, file_hash)
        changed += 1
        new_chunks += count
        print(f"  ingested {rel} ({count} chunks)")

    removed = set(stored) - on_disk
    for rel in sorted(removed):
        collection.delete(where={"source": rel})
        print(f"  removed  {rel} (file deleted)")

    print(
        f"\nDone. files: {len(files)} scanned, {changed} ingested, {skipped} unchanged, "
        f"{len(removed)} removed | chunks written: {new_chunks} | vectors in DB: {collection.count()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
