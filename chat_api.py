"""
FastAPI REST API for the Travel Planning AI Agent.
"""

import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from typing import Optional

from agent_v1 import TravelAgent
from src.logger import init_log, log

# Initialise log once at startup
init_log()

app = FastAPI(
    title="Travel Planning AI Agent",
    description="AI-powered 2-day trip planner with RAG and memory",
    version="1.0.0",
)

# ------------------------------------------------------------------ #
#  Agent registry                                                      #
# ------------------------------------------------------------------ #

agents: dict[str, TravelAgent] = {}

def get_agent(session_id: str) -> TravelAgent:
    """Get existing agent for session or create a new one."""
    if session_id not in agents:
        log(f"API | Creating new agent for session: {session_id}")
        agents[session_id] = TravelAgent(user_id=session_id)
    return agents[session_id]


# ------------------------------------------------------------------ #
#  Request / response models                                           #
# ------------------------------------------------------------------ #

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    session_id: str
    reply: str

class HistoryMessage(BaseModel):
    role: str
    content: str

class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


# ------------------------------------------------------------------ #
#  Endpoints                                                           #
# ------------------------------------------------------------------ #

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    """Health check — used by deployment platforms to verify the app is running."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Send a message to the travel agent and get a response.

    - First message: omit session_id, a new one will be generated.
    - Follow-up messages: include the session_id from the previous
      response so the agent remembers the conversation.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())

    try:
        log(f"API | session={session_id} | message='{req.message[:60]}'")
        agent = get_agent(session_id)
        reply = agent.chat(req.message)
        log(f"API | session={session_id} | reply ready ({len(reply)} chars)")
        return ChatResponse(session_id=session_id, reply=reply)

    except Exception as e:
        log(f"API | ERROR | session={session_id} | {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str):
    """
    Retrieve the full conversation history for a session.
    """
    if session_id not in agents:
        raise HTTPException(status_code=404, detail="Session not found")

    try:
        agent    = get_agent(session_id)
        messages = agent.get_conversation_history()

        formatted = [
            HistoryMessage(
                role=("user" if msg.__class__.__name__ == "HumanMessage"
                      else "assistant"),
                content=msg.content,
            )
            for msg in messages
            if hasattr(msg, "content") and msg.content
        ]
        return HistoryResponse(session_id=session_id, messages=formatted)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """
    Clear a session and free its agent instance.
    """
    if session_id not in agents:
        raise HTTPException(status_code=404, detail="Session not found")

    del agents[session_id]
    log(f"API | Cleared session: {session_id}")
    return {"message": f"Session {session_id} cleared"}