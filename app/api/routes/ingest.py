import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.file_parser import parse_document, sanitize_filename
from app.services.text_splitter import split_text
from app.services.embedding_service import embed_chunks_batch
from app.services.vector_store import store_chunks
from app.services.okf_parser import parse_okf_file, build_chunk_metadata
from app.models.schemas import IngestResponse, OKFIngestResponse, OKFFileResult

router = APIRouter(prefix="/api", tags=["ingestion"])

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    try:
        document_id, text, safe_filename = await parse_document(file)
        chunks = split_text(text, document_id, safe_filename)

        if not chunks:
            raise HTTPException(status_code=422, detail="No chunks generated from document")

        embeddings = embed_chunks_batch(chunks)
        store_chunks(chunks, embeddings)

        return IngestResponse(
            document_id=document_id,
            filename=safe_filename,
            chunk_count=len(chunks),
            status="success",
            message=f"Ingested {len(chunks)} chunks successfully"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


MAX_OKF_FILE_SIZE_MB = 5


@router.post("/ingest/okf", response_model=OKFIngestResponse)
async def ingest_okf_bundle(files: list[UploadFile] = File(...)):
    """Ingest one OKF bundle — a set of .md files with YAML frontmatter."""
    md_files = [f for f in files if f.filename and Path(f.filename).suffix.lower() == ".md"]
    if not md_files:
        raise HTTPException(status_code=400, detail="No .md files provided")

    bundle_id = str(uuid.uuid4())
    results: list[OKFFileResult] = []
    all_chunks: list[dict] = []

    for file in md_files:
        raw = await file.read()
        if len(raw) > MAX_OKF_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' exceeds {MAX_OKF_FILE_SIZE_MB}MB",
            )

        safe_filename = sanitize_filename(file.filename)
        parsed = parse_okf_file(safe_filename, raw.decode("utf-8", errors="replace"))

        if not parsed["body"].strip():
            results.append(
                OKFFileResult(filename=safe_filename, chunk_count=0, skipped="empty body")
            )
            continue

        document_id = str(uuid.uuid4())
        metadata = {**build_chunk_metadata(parsed), "bundle_id": bundle_id}
        chunks = split_text(parsed["body"], document_id, safe_filename, metadata)
        all_chunks.extend(chunks)

        results.append(
            OKFFileResult(
                filename=safe_filename,
                document_id=document_id,
                chunk_count=len(chunks),
                link_count=len(parsed["links"]),
            )
        )

    if not all_chunks:
        raise HTTPException(status_code=422, detail="No chunks generated from bundle")

    try:
        store_chunks(all_chunks, embed_chunks_batch(all_chunks))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OKF ingestion failed: {str(e)}")

    return OKFIngestResponse(
        bundle_id=bundle_id,
        files=results,
        total_chunks=len(all_chunks),
        status="success",
    )
