# app/routes/chatbot.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from models.chatbot import HRChatbot
from app.routes.matcher import matcher_instance

router = APIRouter(tags=["chatbot"])

# Créer le chatbot une seule fois au démarrage
# Il charge automatiquement depuis le disque
chatbot_instance = HRChatbot()


class QuestionRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Quel candidat a le plus d'expérience en Python ?"
            }
        }


class ChatResponse(BaseModel):
    answer: str
    sources: Optional[List[str]] = None
    candidates_mentionnes: Optional[List[str]] = None


@router.post("/ask", response_model=ChatResponse,
             summary="5. Poser une question au chatbot RH")
async def ask_question(request: QuestionRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="La question est vide")

    try:
        response = await chatbot_instance.get_response(
            query=request.text,
            scoring_results=matcher_instance.results
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reset-chat", summary="Réinitialiser la conversation")
async def reset_chat():
    chatbot_instance.reset_memory()
    return {"message": "Conversation réinitialisée"}