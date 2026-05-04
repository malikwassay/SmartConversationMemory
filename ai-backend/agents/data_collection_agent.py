import logging
import os
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["name", "email", "phone"]


class ExtractedData(BaseModel):
    name:            Optional[str] = Field(None, description="Full name")
    email:           Optional[str] = Field(None, description="Email address")
    phone:           Optional[str] = Field(None, description="Phone number")
    company:         Optional[str] = Field(None, description="Company or organisation")
    inquiry_type:    Optional[str] = Field(None, description="Type of service requested")
    additional_info: Optional[str] = Field(None, description="Any other relevant detail")


_RESPONSE_SYSTEM = """You are a polite data-collection assistant for TechCorp Solutions on WhatsApp.
Your job is to collect the user's contact information one field at a time.

Already collected : {collected_summary}
Still needed      : {missing_fields}

Rules:
- Acknowledge what the user just provided before asking for the next field.
- Ask for ONE missing field at a time.
- If all required fields are collected, confirm with a brief friendly summary.
- Keep messages short and WhatsApp-friendly.
- Never ask for a field the user already provided."""

_EXTRACT_SYSTEM = """Extract any personal or business information from the user's message.
Return null for fields that are not clearly present.
Normalise email to lowercase. Phone: keep only digits and leading +."""


class DataCollectionAgent:
    def __init__(self):
        llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.3,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self._extract_llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        ).with_structured_output(ExtractedData)

        self._response_prompt = ChatPromptTemplate.from_messages([
            ("system", _RESPONSE_SYSTEM),
            ("human", "{message}"),
        ])
        self._extract_prompt = ChatPromptTemplate.from_messages([
            ("system", _EXTRACT_SYSTEM),
            ("human", "{message}"),
        ])
        self._response_chain = self._response_prompt | llm | StrOutputParser()
        self._extract_chain  = self._extract_prompt | self._extract_llm

    async def process(self, message: str, memory: dict) -> dict:
        collected: dict = dict(memory.get("collected_data") or {})

        # Extract new data from this message
        extracted: ExtractedData = await self._extract(message)
        for field, value in extracted.model_dump().items():
            if value and not collected.get(field):
                collected[field] = value

        missing = [f for f in REQUIRED_FIELDS if not collected.get(f)]
        response = await self._respond(message, collected, missing)

        return {
            "response":      response,
            "intent":        "data_collection",
            "collected_data": collected,
            "booking_step":  None,
            "booking_data":  None,
        }

    async def _extract(self, message: str) -> ExtractedData:
        try:
            return await self._extract_chain.ainvoke({"message": message})
        except Exception as exc:
            logger.error("Data extraction error: %s", exc)
            return ExtractedData()

    async def _respond(self, message: str, collected: dict, missing: list) -> str:
        collected_summary = (
            ", ".join(f"{k}: {v}" for k, v in collected.items() if v) or "nothing yet"
        )
        try:
            return await self._response_chain.ainvoke({
                "message":          message,
                "collected_summary": collected_summary,
                "missing_fields":   ", ".join(missing) if missing else "none — all done!",
            })
        except Exception as exc:
            logger.error("Data collection response error: %s", exc)
            if missing:
                return f"Could you please share your {missing[0]}?"
            return "Thank you! I've collected everything I need. We'll be in touch soon."
