import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "memory.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_sessions (
            user_id                TEXT PRIMARY KEY,
            last_intent            TEXT    DEFAULT NULL,
            last_message           TEXT    DEFAULT NULL,
            last_interaction_time  TEXT    DEFAULT NULL,
            collected_data         TEXT    DEFAULT '{}',
            conversation_history   TEXT    DEFAULT '[]',
            user_preferences       TEXT    DEFAULT '{}',
            booking_step           TEXT    DEFAULT NULL,
            booking_data           TEXT    DEFAULT '{}',
            created_at             TEXT    DEFAULT (datetime('now')),
            updated_at             TEXT    DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()
    logger.info("Database initialised successfully")


def _deserialise(row: sqlite3.Row) -> dict:
    session = dict(row)
    for field in ("collected_data", "user_preferences", "booking_data"):
        session[field] = json.loads(session.get(field) or "{}")
    session["conversation_history"] = json.loads(session.get("conversation_history") or "[]")
    return session


def get_user_session(user_id: str) -> dict | None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM user_sessions WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return _deserialise(row) if row else None


def upsert_user_session(user_id: str, data: dict):
    conn = get_connection()
    cursor = conn.cursor()

    serialised = dict(data)
    for field in ("collected_data", "user_preferences", "booking_data"):
        if field in serialised and isinstance(serialised[field], dict):
            serialised[field] = json.dumps(serialised[field])
    if "conversation_history" in serialised and isinstance(serialised["conversation_history"], list):
        serialised["conversation_history"] = json.dumps(serialised["conversation_history"])

    serialised["updated_at"] = datetime.now().isoformat()

    cursor.execute("SELECT user_id FROM user_sessions WHERE user_id = ?", (user_id,))
    exists = cursor.fetchone()

    if exists:
        set_clause = ", ".join(f"{k} = ?" for k in serialised)
        cursor.execute(
            f"UPDATE user_sessions SET {set_clause} WHERE user_id = ?",
            [*serialised.values(), user_id],
        )
    else:
        serialised["user_id"] = user_id
        serialised.setdefault("created_at", datetime.now().isoformat())
        cols = ", ".join(serialised.keys())
        placeholders = ", ".join("?" for _ in serialised)
        cursor.execute(f"INSERT INTO user_sessions ({cols}) VALUES ({placeholders})", list(serialised.values()))

    conn.commit()
    conn.close()


def delete_user_session(user_id: str):
    conn = get_connection()
    conn.cursor().execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
