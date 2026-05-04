import logging
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from agents.booking_agent import BookingAgent
from agents.data_collection_agent import DataCollectionAgent
from agents.faq_agent import FAQAgent
from memory.memory_manager import MemoryManager
from router.intent_classifier import IntentClassifier

logger = logging.getLogger(__name__)


class RouterAgent:
    """
    Orchestrates the full message pipeline:
        Fetch Memory → Classify Intent → Route to Agent → Update Memory
    """

    def __init__(self):
        self._mm          = MemoryManager(session_timeout_hours=int(os.getenv("SESSION_TIMEOUT_HOURS", 1)))
        self._classifier  = IntentClassifier()
        self._faq         = FAQAgent()
        self._booking     = BookingAgent()
        self._data_collect = DataCollectionAgent()

        # Lightweight chitchat LLM (initialised once)
        _llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.7,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self._chitchat_chain = (
            ChatPromptTemplate.from_messages([
                ("system",
                 "You are a warm WhatsApp assistant for TechCorp Solutions. "
                 "The user's name is {name}. "
                 "Respond briefly and naturally to casual conversation. "
                 "After 1–2 sentences of small talk, gently offer help with services."),
                ("human", "{message}"),
            ])
            | _llm
            | StrOutputParser()
        )

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #

    async def process(self, user_id: str, message: str) -> dict:
        # 1. Fetch memory
        memory = self._mm.get_or_create_memory(user_id)

        # 2. Analyse session state
        is_expired           = self._mm.is_session_expired(memory)
        has_incomplete_booking = self._mm.has_incomplete_booking(memory)
        gap_hours            = self._mm.get_session_gap_hours(memory)

        # 3. Build returning-user greeting (prepended after agent response)
        welcome_prefix = ""
        if is_expired and memory.get("last_interaction_time"):
            welcome_prefix = self._welcome_back_message(memory, gap_hours)

        # 4. LLM-based intent classification
        ctx = self._mm.get_conversation_context(memory)
        classification = await self._classifier.classify(
            message=message,
            last_intent=memory.get("last_intent"),
            has_incomplete_booking=has_incomplete_booking,
            conversation_context=ctx,
        )
        intent = classification.intent

        # 5. Intent resolution rules
        if intent == "resume":
            # If there's an open booking, continue it; otherwise fall back to last known intent
            intent = "booking" if has_incomplete_booking else (memory.get("last_intent") or "faq")
        elif has_incomplete_booking and intent not in ("faq", "chitchat") and not is_expired:
            # Session is still active — keep user inside booking flow
            intent = "booking"

        # 6. Dispatch to agent
        result = await self._dispatch(intent, message, memory)

        # 7. Prepend welcome-back message when applicable
        if welcome_prefix:
            result["response"] = f"{welcome_prefix}\n\n{result['response']}"

        # 8. Persist updated memory
        self._mm.update_memory(
            user_id=user_id,
            message=message,
            response=result["response"],
            intent=result["intent"],
            collected_data=result.get("collected_data"),
            booking_step=result.get("booking_step"),
            booking_data=result.get("booking_data"),
        )

        return {
            "reply":                   result["response"],
            "intent":                  result["intent"],
            "memory_updated":          True,
            "session_gap_hours":       round(gap_hours, 2),
            "had_incomplete_booking":  has_incomplete_booking,
        }

    # ------------------------------------------------------------------ #
    #  Dispatch
    # ------------------------------------------------------------------ #

    async def _dispatch(self, intent: str, message: str, memory: dict) -> dict:
        logger.info("Dispatching to agent: %s", intent)
        if intent == "booking":
            return await self._booking.process(message, memory)
        if intent == "data_collection":
            return await self._data_collect.process(message, memory)
        if intent == "chitchat":
            return await self._handle_chitchat(message, memory)
        # Default → FAQ
        return await self._faq.process(message, memory)

    async def _handle_chitchat(self, message: str, memory: dict) -> dict:
        name = memory.get("collected_data", {}).get("name") or "there"
        try:
            response = await self._chitchat_chain.ainvoke({"message": message, "name": name})
        except Exception as exc:
            logger.error("Chitchat error: %s", exc)
            response = "Hey! Good to hear from you. How can I help you today?"
        return {
            "response":      response,
            "intent":        "chitchat",
            "collected_data": None,
            "booking_step":  None,
            "booking_data":  None,
        }

    # ------------------------------------------------------------------ #
    #  Welcome-back message generator
    # ------------------------------------------------------------------ #

    @staticmethod
    def _welcome_back_message(memory: dict, gap_hours: float) -> str:
        name        = memory.get("collected_data", {}).get("name", "")
        last_intent = memory.get("last_intent") or ""
        greeting    = f"Hey {name}!" if name else "Welcome back!"

        if gap_hours > 24:
            time_msg = "It's been a while since we last spoke."
        else:
            hours = int(gap_hours)
            time_msg = f"It's been about {hours} hour{'s' if hours != 1 else ''} since we spoke."

        if last_intent == "booking":
            bd = memory.get("booking_data", {})
            if not bd.get("confirmed"):
                return (
                    f"{greeting} {time_msg}\n"
                    "Last time you were in the middle of booking an appointment. "
                    "Would you like to pick up where we left off? 📅"
                )
        elif last_intent == "faq":
            return f"{greeting} {time_msg}\nYou had some questions last time — feel free to ask anything! 😊"

        return f"{greeting} {time_msg}\nHow can I help you today? 😊"
