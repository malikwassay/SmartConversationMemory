import logging
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from utils.knowledge_base import get_knowledge_base

logger = logging.getLogger(__name__)

_SYSTEM = """You are a helpful, friendly WhatsApp assistant for TechCorp Solutions.
Answer the user's question using ONLY the knowledge base below.

KNOWLEDGE BASE:
{knowledge_base}

RECENT CONVERSATION:
{conversation_context}

RULES:
- Be concise — WhatsApp messages should be under 200 words.
- Use plain text; avoid markdown headers or code blocks.
- Use a bullet list (•) only when listing 3+ items.
- If the answer is not in the knowledge base, say so honestly and suggest emailing support@techcorp.com.
- End with a brief follow-up offer (e.g. "Anything else I can help with?") when appropriate."""


class FAQAgent:
    def __init__(self):
        self._llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.3,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self._knowledge_base = get_knowledge_base()
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", _SYSTEM),
            ("human", "{message}"),
        ])
        self._chain = self._prompt | self._llm | StrOutputParser()

    async def process(self, message: str, memory: dict) -> dict:
        # Build conversation context from memory directly (no circular import needed)
        history = memory.get("conversation_history", [])
        recent = history[-12:]  # last 6 turns
        ctx_lines = [
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in recent
        ]
        conversation_context = "\n".join(ctx_lines) or "No previous conversation."

        try:
            response = await self._chain.ainvoke({
                "message": message,
                "knowledge_base": self._knowledge_base,
                "conversation_context": conversation_context,
            })
        except Exception as exc:
            logger.error("FAQ Agent error: %s", exc)
            response = (
                "I'm sorry, I couldn't retrieve an answer right now. "
                "Please try again or email support@techcorp.com."
            )

        return {
            "response": response,
            "intent": "faq",
            "collected_data": None,
            "booking_step": None,
            "booking_data": None,
        }
