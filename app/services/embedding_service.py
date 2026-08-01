import math

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from app.core.config import settings

_embedder = None

def get_embedder() -> NVIDIAEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = NVIDIAEmbeddings(
            model="nvidia/llama-nemotron-embed-1b-v2",
            api_key=settings.nvidia_api_key
        )
    return _embedder

def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]

def embed_query(question: str) -> list[float]:
    return normalize(get_embedder().embed_query(question))

def embed_chunks_batch(chunks: list[dict]) -> list[list[float]]:
    """Single batched call — never loop one chunk per API call."""
    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
    return [normalize(v) for v in embedder.embed_documents(texts)]