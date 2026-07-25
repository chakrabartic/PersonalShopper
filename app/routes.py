from fastapi import APIRouter, Request
from app.backend.src.chatbot import chatbot


from typing import Optional
from pydantic import BaseModel


class TemplatePath(BaseModel):
    query: str
    sesionId : str
    
router = APIRouter()

@router.get("/healthz")  # Default endpoint when you visit "/api"
async def healthcheck():
    return {"response": "OK"}

@router.post("/chat")
async def ask(req: TemplatePath):
    # Parse Webhook Request
    data = req.dict()
    # Simple example on how to load request body data
    sessionId = data.get('sesionId')
    query = data.get('query')
    parameters = chatbot.get_parameters()
    parameters['query'] = query
    parameters['sessionId'] = sessionId
    response = chatbot.respond(parameters)
    return response
    ##return parameters

