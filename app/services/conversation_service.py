"""Conversation and message persistence backed by Supabase Postgres."""

from typing import Any

from supabase import Client, create_client

from app.core.config import settings

TITLE_MAX_LENGTH = 60

_client: Client | None = None


def get_client() -> Client:
    global _client
    if _client is None:
        if not settings.supabase_url or not settings.supabase_key:
            raise RuntimeError("Supabase is not configured — set SUPABASE_URL and SUPABASE_KEY")
        _client = create_client(settings.supabase_url, settings.supabase_key)
    return _client


def title_from_question(question: str) -> str:
    title = " ".join(question.split())
    if len(title) > TITLE_MAX_LENGTH:
        title = title[:TITLE_MAX_LENGTH].rstrip() + "…"
    return title or "New chat"


def create_conversation(title: str = "New chat") -> dict:
    result = get_client().table("conversations").insert({"title": title}).execute()
    return result.data[0]


def list_conversations() -> list[dict]:
    result = (
        get_client()
        .table("conversations")
        .select("*")
        .order("updated_at", desc=True)
        .execute()
    )
    return result.data


def get_conversation(conversation_id: str) -> dict | None:
    result = (
        get_client()
        .table("conversations")
        .select("*")
        .eq("id", conversation_id)
        .execute()
    )
    return result.data[0] if result.data else None


def rename_conversation(conversation_id: str, title: str) -> dict | None:
    result = (
        get_client()
        .table("conversations")
        .update({"title": title, "updated_at": "now()"})
        .eq("id", conversation_id)
        .execute()
    )
    return result.data[0] if result.data else None


def delete_conversation(conversation_id: str) -> bool:
    result = (
        get_client()
        .table("conversations")
        .delete()
        .eq("id", conversation_id)
        .execute()
    )
    return bool(result.data)


def get_messages(conversation_id: str) -> list[dict]:
    result = (
        get_client()
        .table("messages")
        .select("*")
        .eq("conversation_id", conversation_id)
        .order("created_at")
        .execute()
    )
    return result.data


def append_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
) -> dict:
    client = get_client()
    result = (
        client.table("messages")
        .insert({
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "sources": sources or [],
        })
        .execute()
    )
    client.table("conversations").update({"updated_at": "now()"}).eq(
        "id", conversation_id
    ).execute()
    return result.data[0]


def get_history(conversation_id: str, limit: int = 10) -> list[dict]:
    """Prior turns as {role, content}, oldest first, capped to the most recent."""
    messages = get_messages(conversation_id)
    return [{"role": m["role"], "content": m["content"]} for m in messages[-limit:]]
