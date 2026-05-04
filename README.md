# AI WhatsApp Assistant — Multi-Agent with Smart Memory

**Author:** Wassay Haider

A production-ready WhatsApp chatbot powered by OpenAI GPT-4o-mini with:
- LLM-based intent routing (no keyword matching)
- Persistent per-user conversation memory (SQLite)
- Session-aware "welcome back" context resumption
- Multi-step booking flow with state persistence
- FAQ agent with customisable knowledge base
- Data collection agent with structured extraction

---

## Architecture

```
WhatsApp Message
      │
      ▼
whatsapp-client/index.js  (Node.js — whatsapp-web.js)
      │  POST /process-message
      ▼
ai-backend/main.py  (FastAPI)
      │
      ▼
RouterAgent
  ├── Fetch user memory (SQLite)
  ├── Check session expiry / incomplete tasks
  ├── IntentClassifier (GPT-4o-mini structured output)
  └── Dispatch to agent
        ├── FAQAgent           → knowledge base Q&A
        ├── BookingAgent       → multi-step appointment flow
        ├── DataCollectionAgent→ structured field extraction
        └── ChitchatHandler    → casual conversation
      │
      ▼
Update memory → Return reply
```

---

## Quick Start

### 1. Set up the Python backend

```bash
cd ai-backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Add your OpenAI API key to `ai-backend/.env`:
```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

Start the backend:
```bash
python main.py
# or with auto-reload:
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Set up the WhatsApp client

```bash
cd whatsapp-client
npm install
node index.js
```

Scan the QR code that appears in the terminal with your WhatsApp mobile app.

---

## Configuration

| Variable               | Location               | Default       | Description                        |
|------------------------|------------------------|---------------|------------------------------------|
| `OPENAI_API_KEY`       | `ai-backend/.env`      | —             | Your OpenAI API key (required)     |
| `OPENAI_MODEL`         | `ai-backend/.env`      | `gpt-4o-mini` | OpenAI model to use                |
| `SESSION_TIMEOUT_HOURS`| `ai-backend/.env`      | `1`           | Hours before session is "expired"  |
| `PORT`                 | `ai-backend/.env`      | `8000`        | Backend listen port                |
| `AI_BACKEND_URL`       | `whatsapp-client/.env` | `http://localhost:8000` | Backend URL       |
| `ALLOW_GROUP_MESSAGES` | `whatsapp-client/.env` | `false`       | Handle WhatsApp group messages     |
| `REQUEST_TIMEOUT_MS`   | `whatsapp-client/.env` | `30000`       | Backend request timeout (ms)       |

---

## API Endpoints

| Method | Path                        | Description                        |
|--------|-----------------------------|------------------------------------|
| POST   | `/process-message`          | Process a WhatsApp message         |
| GET    | `/health`                   | Health check                       |
| GET    | `/memory/{user_id}`         | View user memory (debug)           |
| DELETE | `/memory/{user_id}`         | Clear all user memory              |
| DELETE | `/memory/{user_id}/booking` | Reset only booking state           |

### POST /process-message

Request:
```json
{
  "user_id": "923001234567@c.us",
  "message": "I want to book an appointment"
}
```

Response:
```json
{
  "reply": "I'd love to help you book an appointment! What's your full name?",
  "intent": "booking",
  "memory_updated": true,
  "session_gap_hours": 0.0,
  "had_incomplete_booking": false
}
```

---

## Memory Storage Structure

Each user record in `ai-backend/data/memory.db`:

```json
{
  "user_id": "923001234567@c.us",
  "last_intent": "booking",
  "last_message": "My name is Ahmed",
  "last_interaction_time": "2024-01-15T14:30:00",
  "collected_data": {
    "name": "Ahmed",
    "email": null,
    "phone": null
  },
  "booking_data": {
    "name": "Ahmed",
    "date": null,
    "time": null,
    "confirmed": false
  },
  "booking_step": "ask_date",
  "conversation_history": [...],
  "user_preferences": {}
}
```

---

## Customising the Knowledge Base

Edit `ai-backend/utils/knowledge_base.py` to replace the FAQ content with your own business information.

---

## Project Structure

```
/
├── ai-backend/
│   ├── main.py                          # FastAPI app + lifespan
│   ├── requirements.txt
│   ├── .env
│   ├── agents/
│   │   ├── router_agent.py              # Orchestrator
│   │   ├── faq_agent.py                 # FAQ answering
│   │   ├── booking_agent.py             # Multi-step booking
│   │   └── data_collection_agent.py     # Structured data extraction
│   ├── memory/
│   │   ├── database.py                  # SQLite CRUD
│   │   └── memory_manager.py            # Session logic
│   ├── router/
│   │   └── intent_classifier.py         # LLM-based intent classification
│   └── utils/
│       ├── knowledge_base.py            # FAQ content
│       └── helpers.py                   # Utility functions
└── whatsapp-client/
    ├── index.js                         # WhatsApp client
    ├── package.json
    └── .env
```
