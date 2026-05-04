import logging
from datetime import datetime, timedelta
from typing import Optional

from .database import get_user_session, upsert_user_session, delete_user_session

logger = logging.getLogger(__name__)

# Max conversation turns kept in SQLite (each turn = 2 messages: user + assistant)
MAX_HISTORY_TURNS = 20


class MemoryManager:
    def __init__(self, session_timeout_hours: int = 1):
        self.session_timeout = timedelta(hours=session_timeout_hours)

    # ------------------------------------------------------------------ #
    #  Session retrieval / creation
    # ------------------------------------------------------------------ #

    def get_or_create_memory(self, user_id: str) -> dict:
        session = get_user_session(user_id)
        if session is None:
            session = self._empty_session(user_id)
        return session

    @staticmethod
    def _empty_session(user_id: str) -> dict:
        return {
            "user_id": user_id,
            "last_intent": None,
            "last_message": None,
            "last_interaction_time": None,
            "collected_data": {"name": None, "email": None, "phone": None},
            "conversation_history": [],
            "user_preferences": {},
            "booking_step": None,
            "booking_data": {"name": None, "date": None, "time": None, "confirmed": False},
        }

    # ------------------------------------------------------------------ #
    #  Session state checks
    # ------------------------------------------------------------------ #

    def is_session_expired(self, memory: dict) -> bool:
        last = memory.get("last_interaction_time")
        if not last:
            return False
        return datetime.now() - datetime.fromisoformat(last) > self.session_timeout

    def get_session_gap_hours(self, memory: dict) -> float:
        last = memory.get("last_interaction_time")
        if not last:
            return 0.0
        return (datetime.now() - datetime.fromisoformat(last)).total_seconds() / 3600

    def has_incomplete_booking(self, memory: dict) -> bool:
        return (
            memory.get("last_intent") == "booking"
            and memory.get("booking_step") is not None
            and not memory.get("booking_data", {}).get("confirmed", False)
        )

    # ------------------------------------------------------------------ #
    #  Memory updates
    # ------------------------------------------------------------------ #

    def update_memory(
        self,
        user_id: str,
        message: str,
        response: str,
        intent: str,
        collected_data: Optional[dict] = None,
        booking_step: Optional[str] = None,
        booking_data: Optional[dict] = None,
    ):
        current = self.get_or_create_memory(user_id)

        # Append to conversation history
        history: list = current.get("conversation_history", [])
        history.append({"role": "user",      "content": message,  "timestamp": datetime.now().isoformat()})
        history.append({"role": "assistant", "content": response, "timestamp": datetime.now().isoformat()})
        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-(MAX_HISTORY_TURNS * 2):]

        # Merge collected data — never overwrite with None
        merged_collected = current.get("collected_data", {})
        if collected_data:
            merged_collected.update({k: v for k, v in collected_data.items() if v is not None})

        # Merge booking data
        merged_booking = current.get("booking_data", {})
        if booking_data:
            merged_booking.update({k: v for k, v in booking_data.items() if v is not None})

        upsert_user_session(user_id, {
            "last_intent":           intent,
            "last_message":          message,
            "last_interaction_time": datetime.now().isoformat(),
            "collected_data":        merged_collected,
            "conversation_history":  history,
            "booking_step":          booking_step,
            "booking_data":          merged_booking,
        })
        logger.info("Memory updated — user=%s intent=%s", user_id, intent)

    def reset_booking(self, user_id: str):
        upsert_user_session(user_id, {
            "booking_step": None,
            "booking_data": {"name": None, "date": None, "time": None, "confirmed": False},
        })

    def clear_memory(self, user_id: str):
        empty = self._empty_session(user_id)
        upsert_user_session(user_id, {k: v for k, v in empty.items() if k != "user_id"})

    # ------------------------------------------------------------------ #
    #  Context helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def get_conversation_context(memory: dict, last_n_turns: int = 6) -> str:
        history: list = memory.get("conversation_history", [])
        recent = history[-(last_n_turns * 2):]
        lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines) if lines else "No previous conversation."
