import re
from datetime import datetime


def format_timestamp(dt: datetime) -> str:
    return dt.strftime("%B %d, %Y at %I:%M %p")


def sanitize_user_id(raw: str) -> str:
    """Strip WhatsApp suffix so storage key is the phone number only."""
    return raw.replace("@c.us", "").replace("@s.whatsapp.net", "")


def get_time_of_day_greeting() -> str:
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    if 17 <= hour < 21:
        return "Good evening"
    return "Hello"


def truncate(text: str, max_len: int = 4096) -> str:
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def clean_phone(phone: str) -> str:
    return re.sub(r"[^\d+]", "", phone)
