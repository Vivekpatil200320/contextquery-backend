"""Ingest the OKF trust-signal fixtures used by the eval's TRUST_CASES.

Deletes any previously ingested copy first so re-runs stay idempotent.

Run: python evals/ingest_okf_fixtures.py
"""

from pathlib import Path

import httpx

from app.services.vector_store import get_collection

BASE_URL = "http://localhost:8000"
FIXTURE_DIR = Path("evals/fixtures/okf")


def main() -> None:
    fixtures = sorted(FIXTURE_DIR.glob("*.md"))
    if not fixtures:
        raise SystemExit(f"No fixtures found in {FIXTURE_DIR}")

    collection = get_collection()
    existing = collection.get(where={"source_format": "okf"}, include=["metadatas"])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        print(f"Removed {len(existing['ids'])} previously ingested OKF chunks")

    files = [("files", (f.name, f.read_bytes(), "text/markdown")) for f in fixtures]
    response = httpx.post(f"{BASE_URL}/api/ingest/okf", files=files, timeout=120.0)
    response.raise_for_status()

    data = response.json()
    print(f"Ingested bundle {data['bundle_id']} — {data['total_chunks']} chunks")
    for f in data["files"]:
        print(f"  {f['filename']}: {f['chunk_count']} chunks, {f['link_count']} links")


if __name__ == "__main__":
    main()
