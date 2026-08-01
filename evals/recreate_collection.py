"""One-time migration: recreate the Chroma collection with cosine space.

hnsw:space is fixed at collection creation, so switching from the default l2
requires dropping and rebuilding. Chunk text/metadata is restored from the
backup produced before the drop; embeddings are regenerated (normalized).

Run: python evals/recreate_collection.py
"""

import json
import sys

import chromadb

from app.core.config import settings
from app.services.embedding_service import embed_chunks_batch

BACKUP_FILE = "evals/chroma_backup_prefix.json"


def main() -> None:
    with open(BACKUP_FILE) as f:
        backup = json.load(f)

    ids, documents, metadatas = backup["ids"], backup["documents"], backup["metadatas"]
    print(f"Loaded {len(ids)} chunks from {BACKUP_FILE}")

    client = chromadb.CloudClient(
        api_key=settings.chroma_api_key,
        tenant=settings.chroma_tenant,
        database=settings.chroma_database,
    )

    try:
        client.delete_collection(settings.chroma_collection)
        print(f"Deleted collection '{settings.chroma_collection}'")
    except Exception as e:
        print(f"Delete skipped ({e})")

    collection = client.create_collection(
        settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Created collection '{settings.chroma_collection}' with hnsw:space=cosine")

    embeddings = embed_chunks_batch([{"text": d} for d in documents])
    print(f"Embedded {len(embeddings)} chunks (normalized)")

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Restored {collection.count()} chunks")


if __name__ == "__main__":
    sys.exit(main())
