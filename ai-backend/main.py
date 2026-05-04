import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

from memory.database import init_db
from agents.router_agent import RouterAgent

# ------------------------------------------------------------------ #
#  Logging
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  App setup
# ------------------------------------------------------------------ #
router_agent = RouterAgent()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("=== AI WhatsApp Backend started — DB ready ===")
    yield
    logger.info("=== AI WhatsApp Backend shutting down ===")


app = FastAPI(
    title="AI WhatsApp Assistant — Backend",
    description="Multi-agent system with smart persistent conversation memory",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------ #
#  Schemas
# ------------------------------------------------------------------ #

class MessageRequest(BaseModel):
    user_id: str  = Field(..., examples=["923001234567@c.us"])
    message: str  = Field(..., examples=["What are your working hours?"])


class MessageResponse(BaseModel):
    reply:                  str
    intent:                 str
    memory_updated:         bool
    session_gap_hours:      float = 0.0
    had_incomplete_booking: bool  = False


# ------------------------------------------------------------------ #
#  Endpoints
# ------------------------------------------------------------------ #

@app.post("/process-message", response_model=MessageResponse)
async def process_message(req: MessageRequest):
    """Main endpoint — receive a WhatsApp message and return the AI reply."""
    if not req.user_id.strip() or not req.message.strip():
        raise HTTPException(status_code=400, detail="user_id and message must be non-empty")
    if len(req.message) > 4096:
        raise HTTPException(status_code=400, detail="Message exceeds 4096 characters")

    logger.info("Incoming message from %s: %.60s...", req.user_id, req.message)

    try:
        result = await router_agent.process(user_id=req.user_id, message=req.message)
        return MessageResponse(**result)
    except Exception as exc:
        logger.exception("Unhandled error processing message: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error — please retry")


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "AI WhatsApp Assistant Backend"}


@app.get("/memory/{user_id}")
async def get_memory(user_id: str):
    """Return the full memory record for a user (debugging/admin use)."""
    from memory.memory_manager import MemoryManager
    return MemoryManager().get_or_create_memory(user_id)


@app.delete("/memory/{user_id}")
async def clear_memory(user_id: str):
    """Wipe all memory for a user."""
    from memory.memory_manager import MemoryManager
    MemoryManager().clear_memory(user_id)
    return {"message": f"Memory cleared for {user_id}"}


@app.delete("/memory/{user_id}/booking")
async def reset_booking(user_id: str):
    """Reset only the booking state for a user."""
    from memory.memory_manager import MemoryManager
    MemoryManager().reset_booking(user_id)
    return {"message": f"Booking reset for {user_id}"}


# ------------------------------------------------------------------ #
#  Entry point
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=True,
    )
