import logging
import os
from datetime import datetime
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Pydantic schema for structured extraction
# ------------------------------------------------------------------ #

class BookingExtraction(BaseModel):
    name:      Optional[str]  = Field(None, description="Customer full name")
    date:      Optional[str]  = Field(None, description="Appointment date YYYY-MM-DD")
    time:      Optional[str]  = Field(None, description="Appointment time HH:MM 24h")
    confirmed: Optional[bool] = Field(None, description="True if user confirmed, False if cancelled")


# ------------------------------------------------------------------ #
#  Prompts
# ------------------------------------------------------------------ #

_RESPONSE_SYSTEM = """You are the booking assistant for TechCorp Solutions on WhatsApp.
Guide the user through a 4-step appointment booking.

Current step   : {current_step}
Collected so far:
  Name  : {name}
  Date  : {date}
  Time  : {time}

Step guide:
  ask_name  → Warmly greet and ask for the user's full name.
  ask_date  → Thank them by name and ask for their preferred date (Mon–Fri).
  ask_time  → Ask for preferred time (slots 9 AM – 5:30 PM, 30-min intervals).
  confirm   → Show a neat summary and ask them to reply YES to confirm or NO to restart.
  complete  → Congratulate, give a booking reference, and say the team will follow up.

Keep replies short, warm, and WhatsApp-friendly. Acknowledge what they just said first."""

_EXTRACT_SYSTEM = """Extract booking information from the user message.
Today's date is {today}.
Convert relative dates ("tomorrow", "next Monday") to YYYY-MM-DD.
Normalise times to HH:MM 24-hour.
Only extract values that are clearly present — return null otherwise.
Confirmed = true only if user clearly says yes/confirm/sure; false only if they say no/cancel."""


class BookingAgent:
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
        ).with_structured_output(BookingExtraction)

        self._response_prompt = ChatPromptTemplate.from_messages([
            ("system", _RESPONSE_SYSTEM),
            ("human", "User said: {message}\n\nGenerate the next response for step '{current_step}'."),
        ])
        self._extract_prompt = ChatPromptTemplate.from_messages([
            ("system", _EXTRACT_SYSTEM),
            ("human", "{message}"),
        ])
        self._response_chain = self._response_prompt | llm | StrOutputParser()
        self._extract_chain  = self._extract_prompt | self._extract_llm

    # ------------------------------------------------------------------ #
    #  Public entry point
    # ------------------------------------------------------------------ #

    async def process(self, message: str, memory: dict) -> dict:
        booking_data: dict = dict(memory.get("booking_data") or {
            "name": None, "date": None, "time": None, "confirmed": False
        })
        current_step = memory.get("booking_step") or self._next_step(booking_data)

        # Extract any info the user may have provided
        extracted: BookingExtraction = await self._extract(message)

        # Apply extraction — never overwrite already-confirmed values
        if extracted.name      and not booking_data.get("name"):  booking_data["name"]  = extracted.name
        if extracted.date      and not booking_data.get("date"):  booking_data["date"]  = extracted.date
        if extracted.time      and not booking_data.get("time"):  booking_data["time"]  = extracted.time

        # Handle explicit confirmation / cancellation at confirm step
        if current_step == "confirm":
            if extracted.confirmed is True:
                booking_data["confirmed"] = True
                current_step = "complete"
            elif extracted.confirmed is False:
                booking_data = {"name": None, "date": None, "time": None, "confirmed": False}
                current_step = "ask_name"

        # Determine the next step after applying extractions
        next_step = self._next_step(booking_data)

        # Generate the conversational response for current_step
        response = await self._respond(message, current_step, booking_data)

        # If booking is now complete, clear the booking_step flag
        persisted_step = None if booking_data.get("confirmed") else next_step

        return {
            "response":      response,
            "intent":        "booking",
            "collected_data": {"name": booking_data.get("name")},
            "booking_step":  persisted_step,
            "booking_data":  booking_data,
        }

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _next_step(bd: dict) -> str:
        if not bd.get("name"):      return "ask_name"
        if not bd.get("date"):      return "ask_date"
        if not bd.get("time"):      return "ask_time"
        if not bd.get("confirmed"): return "confirm"
        return "complete"

    async def _extract(self, message: str) -> BookingExtraction:
        try:
            return await self._extract_chain.ainvoke({
                "message": message,
                "today": datetime.now().strftime("%Y-%m-%d"),
            })
        except Exception as exc:
            logger.error("Booking extraction error: %s", exc)
            return BookingExtraction()

    async def _respond(self, message: str, step: str, bd: dict) -> str:
        try:
            return await self._response_chain.ainvoke({
                "message":      message,
                "current_step": step,
                "name":  bd.get("name")  or "not provided yet",
                "date":  bd.get("date")  or "not provided yet",
                "time":  bd.get("time")  or "not provided yet",
            })
        except Exception as exc:
            logger.error("Booking response error: %s", exc)
            return self._fallback(step, bd)

    @staticmethod
    def _fallback(step: str, bd: dict) -> str:
        name = bd.get("name", "there")
        fallbacks = {
            "ask_name": "I'd love to help you book an appointment! What's your full name?",
            "ask_date": f"Thanks {name}! What date works for you? (We're available Mon–Fri.)",
            "ask_time": "What time would you prefer? Available slots are 9 AM – 5:30 PM.",
            "confirm": (
                f"Please confirm your booking:\n"
                f"  Name : {bd.get('name')}\n"
                f"  Date : {bd.get('date')}\n"
                f"  Time : {bd.get('time')}\n\n"
                "Reply YES to confirm or NO to restart."
            ),
            "complete": (
                f"Your appointment is confirmed!\n"
                f"  Name : {bd.get('name')}\n"
                f"  Date : {bd.get('date')}\n"
                f"  Time : {bd.get('time')}\n\n"
                "We'll send a reminder the day before. See you then!"
            ),
        }
        return fallbacks.get(step, "How can I help you with your booking?")
