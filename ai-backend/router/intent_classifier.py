import logging
import os
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class IntentClassification(BaseModel):
    intent: Literal["faq", "booking", "data_collection", "chitchat", "resume"] = Field(
        description="Classified intent of the user message"
    )
    confidence: float = Field(description="Confidence score 0–1")
    reasoning: str = Field(description="One-sentence reasoning")


_SYSTEM = """You are an intent classifier for a WhatsApp business assistant.

Classify the incoming user message into exactly one intent:

  • faq            – user is asking for information (hours, pricing, services, policies, how-to)
  • booking        – user wants to schedule / book / cancel an appointment
  • data_collection – user is explicitly submitting personal info (filling a form, registering)
  • chitchat       – greeting, small talk, or off-topic message
  • resume         – user's reply seems to continue a PREVIOUS incomplete interaction (e.g.
                     answering a question the assistant asked last session)

Context from previous session:
  Last intent:             {last_intent}
  Incomplete booking open: {has_incomplete_booking}

Recent conversation:
{conversation_context}

Rules:
- If an incomplete booking is open and the user provides a name / date / time / confirmation
  word, classify as "booking".
- If the user says "yes", "no", "ok", "sure", or a number in reply to a bot question,
  classify as "resume" unless a booking is open (then "booking").
- Greeting + service question in the same message → use the service question intent.
- Do NOT use keyword matching — infer intent from meaning."""


class IntentClassifier:
    def __init__(self):
        self._llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        ).with_structured_output(IntentClassification)

        self._prompt = ChatPromptTemplate.from_messages([
            ("system", _SYSTEM),
            ("human", "{message}"),
        ])
        self._chain = self._prompt | self._llm

    async def classify(
        self,
        message: str,
        last_intent: str | None = None,
        has_incomplete_booking: bool = False,
        conversation_context: str = "",
    ) -> IntentClassification:
        try:
            result: IntentClassification = await self._chain.ainvoke({
                "message": message,
                "last_intent": last_intent or "none",
                "has_incomplete_booking": str(has_incomplete_booking),
                "conversation_context": conversation_context or "No previous conversation.",
            })
            logger.info("Intent: %s (%.2f) — %s", result.intent, result.confidence, result.reasoning)
            return result
        except Exception as exc:
            logger.error("Intent classification failed: %s", exc)
            return IntentClassification(intent="faq", confidence=0.5, reasoning=f"Fallback — {exc}")
