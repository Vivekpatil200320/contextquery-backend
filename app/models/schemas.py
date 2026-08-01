from pydantic import BaseModel, Field
from typing import Literal

class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    status: Literal["success", "failed"]
    message: str = ""

class OKFFileResult(BaseModel):
    filename: str
    document_id: str | None = None
    chunk_count: int
    link_count: int = 0
    skipped: str | None = None

class OKFIngestResponse(BaseModel):
    bundle_id: str
    files: list[OKFFileResult]
    total_chunks: int
    status: Literal["success", "failed"]

class ErrorResponse(BaseModel):
    detail: str
    error_type: str

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=20)
    rerank_top_n: int = Field(default=5, ge=1, le=10)
    retrieval_mode: Literal["semantic", "hybrid"] | None = None
    conversation_id: str | None = None

class SourceChunk(BaseModel):
    filename: str
    chunk_index: int
    text: str
    relevance_score: float | None = None
    verified: str | None = None
    status: str | None = None

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    chunks_retrieved: int
    chunks_used: int

class ConversationInfo(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str

class MessageInfo(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourceChunk] = []
    created_at: str

class ConversationDetail(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[MessageInfo]

class ConversationListResponse(BaseModel):
    conversations: list[ConversationInfo]

class CreateConversationRequest(BaseModel):
    title: str | None = None

class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)

class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int

class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int

class DeleteResponse(BaseModel):
    document_id: str
    chunks_deleted: int
    status: str