# Travel Planning AI Agent

An intelligent AI agent that generates personalised 2-day travel itineraries for any city. Built with a Plan-and-Execute architecture, multi-hop RAG, and two-tier memory.

**Live API:** https://travel-agent-ai-2qp4.onrender.com  
**API Docs:** https://travel-agent-ai-2qp4.onrender.com/docs

---

## Prerequisites

Before setting up the project, make sure you have the following:

- Python 3.10 or higher
- A virtual environment tool (venv or conda)
- API keys for the following services:
  - [OpenAI](https://platform.openai.com) — LLM and embeddings
  - [Pinecone](https://www.pinecone.io) — vector database
  - [SerperAPI](https://serper.dev) — web search tool
  - [OpenWeatherMap](https://openweathermap.org/api) — weather tool

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-username/travel-agent-ai.git
cd travel-agent-ai
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac / Linux
python -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in the project root and add the following API keys:

```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...
OPENWEATHER_API_KEY=...
SERPER_API_KEY=...
```

You can get these keys from:
- [OpenAI](https://platform.openai.com)
- [Pinecone](https://www.pinecone.io)
- [SerperAPI](https://serper.dev)
- [OpenWeatherMap](https://openweathermap.org/api)

---

## Building the Knowledge Base

The knowledge base must be built before running the agent for the first time. This indexes Wikipedia and Wikivoyage articles for 15 pre-defined cities into Pinecone.

```bash
python -m src.knowledge_base
```

This will take approximately 15-20 minutes to complete. Progress is printed to the console for each city and source. Once done, the knowledge base is stored in Pinecone and does not need to be rebuilt unless you want to add new cities or reset the index.

> **Note:** If the build is interrupted, simply run the command again from the beginning.

**Pre-indexed cities:**

Tokyo, Paris, Singapore, London, New York City, Bangkok, Bali, Dubai, Sydney, Barcelona, Macau, Hong Kong, Kyoto, Amsterdam, Rome

Any city not in this list will be indexed automatically on first query, adding approximately 20-30 seconds to that response.

---

## Running the Agent

**Start the FastAPI server:**

```bash
uvicorn chat_api:app --host 0.0.0.0 --port 8000 --reload
```

Visiting `http://localhost:8000` will redirect automatically to the interactive API docs at `http://localhost:8000/docs`

---

## Using the API

### Send a message

**First message** — do not include `session_id`. A new one will be generated and returned.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Plan a 2-day trip to Tokyo on a budget"}'
```

Response:

```json
{
  "session_id": "a3f2c1d4-8b9e-4f2a-b123-...",
  "reply": "Here is your 2-day Tokyo itinerary..."
}
```

**Follow-up messages** — include the `session_id` from the previous response to continue the conversation.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Make it more family friendly", "session_id": "a3f2c1d4-8b9e-4f2a-b123-..."}'
```

### Get conversation history

```bash
curl http://localhost:8000/history/a3f2c1d4-8b9e-4f2a-b123-...
```

### Clear a session

```bash
curl -X DELETE http://localhost:8000/session/a3f2c1d4-8b9e-4f2a-b123-...
```

### Health check

```bash
curl http://localhost:8000/health
```

---

## Project Structure

```
travel-agent-ai/
├── chat_api.py                 # FastAPI REST API
├── agent_v1.py                 # TravelAgent — LangGraph graph
├── config/
│   ├── config.py               # Settings and environment variable loading
│   └── prompts.py              # System prompt
├── src/
│   ├── tools/                  # Tool implementations (weather, search, attractions)
│   ├── knowledge_base.py       # KB builder — Wikipedia + Wikivoyage indexing
│   ├── rag_engine.py           # Multi-hop RAG engine
│   └── logger.py               # File logger
├── data/
│   └── attractions/
│       └── attractions_db.json # Local attractions database
├── logs/                       # Runtime logs (gitignored)
├── requirements.txt
├── render.yaml                 # Render deployment configuration
└── .env                        # Your API keys (never commit this)
```

---

## Logs

The agent writes a log file to `logs/agent.log` on every run. The file is cleared at the start of each run and records which tools were called, whether RAG was triggered, and timing information for each sub-task. This is useful for debugging and for demonstrating tool and RAG behaviour during a demo.

---

## Troubleshooting
 
- **`ModuleNotFoundError: No module named 'config'`** — run all commands from the project root, not from inside `src/`. Use `python -m src.knowledge_base` not `python src/knowledge_base.py`.
- **`[404 NOT_FOUND] Resource travel-knowledge-base not found`** — the Pinecone index does not exist yet. Run `python -m src.knowledge_base` before starting the agent.
- **Knowledge base returns no results** — same as above. The index has not been built yet.
- **Rate limit errors during knowledge base build** — the builder includes retry logic with backoff. If errors persist, increase `REQUEST_DELAY` in `src/knowledge_base.py` from `3.0` to `5.0` and rerun.
- **First request after deployment is slow** — Render's free tier spins down after 15 minutes of inactivity. The first request after an idle period takes approximately 30 seconds to cold-start.
