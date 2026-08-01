import json
import httpx
from typing import AsyncGenerator
from app.core.config import settings
from app.core.observability import get_langfuse, get_langfuse_callback, start_trace_or_span

GROUNDED_PROMPT_TEMPLATE = """You are a document assistant. Answer the question using ONLY the context provided below. If the context does not contain enough information to answer, say so explicitly — do not use outside knowledge.

If a source is prefixed with a note saying it may be outdated, you must still answer from it, but state clearly in your answer that the information may be outdated.

CONTEXT:
{context}
{history}
QUESTION:
{question}

ANSWER (grounded strictly in the context above):"""

HISTORY_TEMPLATE = """
CONVERSATION SO FAR (for resolving references like "it" or "that" — not a source of facts):
{turns}
"""


def _format_history(history: list[dict] | None) -> str:
    if not history:
        return ""
    turns = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
        for t in history
    )
    return HISTORY_TEMPLATE.format(turns=turns)

_nvidia_llm = None

def get_nvidia_llm():
    global _nvidia_llm
    if _nvidia_llm is None:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        _nvidia_llm = ChatNVIDIA(
            model=settings.nvidia_llm_model,
            api_key=settings.nvidia_api_key,
            temperature=0.2,
        )
    return _nvidia_llm

async def stream_grounded_answer(
    question: str,
    context_chunks: list[dict],
    history: list[dict] | None = None,
) -> AsyncGenerator[str, None]:
    context = "\n\n---\n\n".join(
        f"[Source: {c['metadata'].get('filename', 'unknown')}]\n{c['text']}"
        for c in context_chunks
    )
    prompt = GROUNDED_PROMPT_TEMPLATE.format(
        context=context,
        history=_format_history(history),
        question=question,
    )

    if settings.llm_provider == "nvidia":
        llm = get_nvidia_llm()
        cb = get_langfuse_callback()
        callbacks = [cb] if cb is not None else []
        async for chunk in llm.astream(prompt, config={"callbacks": callbacks}):
            if chunk.content:
                yield chunk.content
    else:
        with start_trace_or_span(
            name="llm-generation",
            as_type="generation",
            model="llama3",
            input=prompt
        ) as gen_span:
            full_answer = []
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream(
                    "POST",
                    f"{settings.ollama_base_url}/api/generate",
                    json={"model": "llama3", "prompt": prompt, "stream": True}
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            yield token
                            full_answer.append(token)
                        if chunk.get("done"):
                            break
            gen_span.update(output="".join(full_answer))

async def generate_grounded_answer(
    question: str,
    context_chunks: list[dict],
    history: list[dict] | None = None,
) -> str:
    parts = []
    async for token in stream_grounded_answer(question, context_chunks, history):
        parts.append(token)
    return "".join(parts)