from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    ConversationDetail,
    ConversationInfo,
    ConversationListResponse,
    CreateConversationRequest,
    RenameConversationRequest,
)
from app.services import conversation_service

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.post("", response_model=ConversationInfo)
def create_conversation(request: CreateConversationRequest):
    return conversation_service.create_conversation(request.title or "New chat")


@router.get("", response_model=ConversationListResponse)
def list_conversations():
    return ConversationListResponse(
        conversations=conversation_service.list_conversations()
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str):
    conversation = conversation_service.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return ConversationDetail(
        **conversation,
        messages=conversation_service.get_messages(conversation_id),
    )


@router.patch("/{conversation_id}", response_model=ConversationInfo)
def rename_conversation(conversation_id: str, request: RenameConversationRequest):
    updated = conversation_service.rename_conversation(conversation_id, request.title)
    if updated is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return updated


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: str):
    if not conversation_service.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"id": conversation_id, "status": "deleted"}
