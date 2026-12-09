# Travel Planner Agent

**Live demo: [travel-planner-agent-pk.streamlit.app](https://travel-planner-agent-pk.streamlit.app/)**

A small, production-shaped **Applied AI** project: a travel-planning agent built with **LangGraph** that researches destinations, estimates budgets, checks the weather, remembers your preferences and produces a structured day-by-day itinerary.

The point of the project is the plumbing around the LLM, not just the prompt:

| Concept | How it is shown here |
|---|---|
| Tool-calling agent loop | `agent -> tools -> agent` graph with LangGraph's prebuilt `ToolNode` |
| Durable short-term memory | Every graph step checkpointed in **Supabase Postgres** (`PostgresSaver`) |
| Long-term memory | User preferences in the LangGraph **Store** (`PostgresStore`), shared across conversations |
| Time travel | List checkpoints, **replay** from any step, **fork** with an edited message (Goa → Kerala) and compare branches side by side |
| Structured output | The final plan is a validated **Pydantic** `Itinerary`, saved to a `trips` table and recallable from any later conversation |
| Cost and latency control | **Redis** semantic cache, message trimming to a token budget, auto-summarisation of long threads |
| Observability and evals | **LangSmith** tracing on every run, a 19-query tool-selection eval set, versioned prompts |
| Multi-user on a public URL | New / returning traveler sign-in (username + PIN), onboarding preferences, per-user conversations, trips and cache partitions |
| UI | **Streamlit** with token and tool-event streaming, light/dark theme toggle |
| Any LLM | **OpenRouter** (or any OpenAI-compatible API): switch models by changing one setting |

Everything also runs **fully in-memory** with only an LLM key, so you can try it before setting up any infrastructure.

### Using the app

1. **Sign in.** First visit: "I'm new here" → pick a username + PIN and fill in your travel preferences. Later: "I've been here before".
2. **💬 Plan.** Chat, e.g. *"4 nights near Ooty from Bangalore, ₹30k, vegetarian"*. Tool calls stream in a collapsible status box. Ask it to *"save this itinerary"* and later *"show the itinerary I saved"*.
3. **⏪ Time Travel.** Pick an earlier message, edit it (*Ooty → Coorg*) and **Fork** to compare both plans side by side, or **Replay** from that point.
4. **🗂️ Trips.** Every saved itinerary as structured JSON.
5. **Sidebar.** Your conversations, editable preferences, dark mode toggle, and which backends are active (`Checkpoints: postgres · Cache: redis · Tracing: on`).

---

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI<br/>Plan · Time Travel · Trips]
    UI -->|first turn of a thread| C{Redis<br/>semantic cache}
    C -- hit --> UI
    C -- miss --> G

    subgraph G[LangGraph]
        direction LR
        S((START)) --> A[agent<br/>LLM + tools]
        A -- tool calls --> T[ToolNode]
        T --> A
        A -- long history --> Z[summarize]
        A -- done --> E((END))
        Z --> E
    end

    T --> W[(Open-Meteo<br/>weather API)]
    T --> D[(Destination<br/>catalogue)]
    G <-->|checkpoints| PG[(Supabase Postgres)]
    G <-->|preferences Store| PG
    T -->|build_itinerary| PG
    G -. traces .-> LS[LangSmith]
```

### Tools

| Tool | What it does |
|---|---|
| `search_destinations` | Ranks destinations by interests, travel month, daily budget, domestic only |
| `get_attractions` | Highlights and best months for a destination |
| `estimate_budget` | Stay / food / local transport / activities breakdown + 10% buffer, in INR |
| `get_weather` | 1–7 day forecast from [Open-Meteo](https://open-meteo.com/) (free, no key) |
| `save_preference` / `recall_preferences` | Long-term traveler preferences (diet, flight timing, budget style…) |
| `build_itinerary` | Takes a full Pydantic `Itinerary` as arguments, validates it, saves it to `trips` |
| `get_saved_trips` | Brings back the traveler's saved itineraries from any earlier conversation (optionally by destination) |

> The destination catalogue and costs in `travel_agent/data.py` are hand-written, illustrative figures for learning. They are **not** live prices.

### Memory, in one paragraph

*Short-term* memory is the thread's message history, checkpointed after every node by `PostgresSaver`, keyed by `thread_id`. *Long-term* memory is the LangGraph `Store`, namespaced by `("users", user_id, "preferences")`, so a preference saved in one conversation is injected into the system prompt of every later one. Before each LLM call the history is **trimmed** to `MAX_CONTEXT_TOKENS`, and once a thread exceeds `SUMMARIZE_AFTER_MESSAGES` the older messages are **summarised** into state and removed, which keeps cost flat on long chats.

### Time travel: replay and fork

```python
from travel_agent import time_travel as tt

tt.list_checkpoints(graph, thread_id)          # get_state_history -> table in the UI
tt.replay(graph, thread_id, checkpoint_id)     # invoke(None, config_with_checkpoint_id)
tt.fork(graph, thread_id, checkpoint_id,       # update_state() on the past checkpoint,
        "Plan 3 days in Kerala")               # reusing the message id so it is replaced
```

In the **⏪ Time Travel** tab, pick a past user turn, edit it, and click **Fork**. The original and forked answers are shown side by side; both branches stay in the checkpoint history.

### Travelers: new vs returning

The app is meant to be shared publicly, so the first screen asks **"I'm new here"** or **"I've been here before"**.

- **New traveler**: picks a unique username and a 4–8 digit PIN, then fills a short preferences form (food, budget style, home city, travel timing, interests). These seed the same long-term Store the agent writes to.
- **Returning traveler**: username + PIN, and their preferences, past conversations and trips come back.

Why not just look people up by name? Two people can share a name, and on a public URL anyone could type someone else's name and overwrite their preferences. So:

- Everything is keyed by a random internal `user_id` (UUID), never by the name. Usernames are unique and case-insensitive.
- PINs are hashed with scrypt + per-user salt. Wrong PIN and unknown user return the same message, and 5 wrong PINs lock the account for 15 minutes.
- The sidebar only lists the signed-in traveler's own conversations; there is no free-text thread id.
- The semantic cache is partitioned by a fingerprint of the traveler's preferences, so a plan tailored to a vegetarian is never served to someone with different preferences.

A PIN is a light guard for a demo, not real authentication: there is no PIN reset, and anyone who knows your username and PIN can sign in as you.

### Semantic cache

Only the **first question of a new thread** is cached, because later turns depend on conversation history. The question is embedded; if a previous question has cosine similarity ≥ `SEMANTIC_CACHE_THRESHOLD` (default `0.95`) the cached answer is returned without calling the LLM or tools. Entries expire after `SEMANTIC_CACHE_TTL_SECONDS`. Redis also holds lightweight per-session metadata. The implementation is deliberately plain Redis hashes and lists (no RediSearch module needed) so it is easy to read; see the roadmap for the vector-index upgrade.

---

## Project layout

```
app.py                     Streamlit UI (chat, Time Travel, Trips)
travel_agent/
  graph.py                 StateGraph: agent / tools / summarize, trimming, routing
  tools.py                 The 8 tools
  models.py                Pydantic Itinerary / DayPlan / Activity
  persistence.py           PostgresSaver + PostgresStore + trips repo (in-memory fallback)
  cache.py                 Redis semantic cache + session data (in-memory fallback)
  time_travel.py           history / replay / fork helpers
  prompts.py               Versioned system prompts (PROMPT_VERSION)
  accounts.py              New / returning traveler sign-in (username + hashed PIN, lockout)
  runtime.py               Wires everything together, streaming events for the UI
  data.py                  Small destination catalogue
evals/
  dataset.json             19 queries with expected tool calls
  run_eval.py              Tool-selection evaluator (local or LangSmith experiment)
migrations/001_init.sql    trips table for Supabase
migrations/002_travelers.sql  traveler accounts (username + hashed PIN)
tests/                     Offline tests (scripted fake LLM, no network)
```

---

## Run it locally

Requires Python 3.11+.

```bash
git clone https://github.com/Pratanu123/travel-planner-agent.git
cd travel-planner-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then fill in OPENROUTER_API_KEY + LLM_MODEL (or OPENAI_API_KEY)
streamlit run app.py
```

With only an LLM key set, the app runs entirely in memory (the sidebar shows `Checkpoints: memory · Cache: memory`). Add the services below one at a time.

**LLM provider.** With `OPENROUTER_API_KEY` set, the app uses `https://openrouter.ai/api/v1` for chat and `openai/text-embedding-3-small` for cache embeddings automatically; pick any model that supports tool calling from [openrouter.ai/models](https://openrouter.ai/models) and put its id in `LLM_MODEL`. Any other OpenAI-compatible provider works via `OPENAI_API_KEY` + `OPENAI_BASE_URL` + `LLM_MODEL`.

### Tests

```bash
pytest
```

The tests use a scripted fake chat model, an in-memory checkpointer and mocked HTTP, so they need no keys or network. They cover the tools, routing, trimming, summarisation, preference injection, replay/fork, streaming and the semantic cache.

---

## Set up the services

> Step-by-step guide (where to click, where each value goes): **[docs/SETUP.md](docs/SETUP.md)**.

### 1. Supabase Postgres (checkpoints, preferences, trips)

1. Create a project at [supabase.com](https://supabase.com/).
2. **SQL Editor** → paste `migrations/001_init.sql` → **Run**, then the same for `migrations/002_travelers.sql`.
3. **Connect** (or Project Settings → Database) → copy the **Session pooler** connection string (port `5432`) and put it in `DATABASE_URL`, adding `?sslmode=require`.
   The direct connection also works if your network has IPv6. Avoid the transaction pooler (port `6543`) for long-lived app connections.
4. Start the app. LangGraph creates its own checkpoint and store tables on first connect (`setup()` is idempotent).

### 2. Redis Cloud (semantic cache)

1. Create a free database at [redis.io/cloud](https://redis.io/cloud/).
2. Copy the public endpoint and default user password into `REDIS_URL`, e.g. `redis://default:<password>@<host>:<port>` (use `rediss://` if you enable TLS).

### 3. LangSmith (tracing and evals)

1. Create an API key at [smith.langchain.com](https://smith.langchain.com/) → Settings → API Keys.
2. Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.
3. If you picked the **EU** or **APAC** region when signing up, also set `LANGSMITH_ENDPOINT` (`https://eu.api.smith.langchain.com` or `https://apac.api.smith.langchain.com`) and open LangSmith at the matching URL (e.g. `apac.smith.langchain.com`). Otherwise traces are rejected.
4. Every chat turn is traced with `prompt_version` and `user_id` as metadata. Find them under **Tracing → travel-planner-agent** (not "Monitoring", which is for apps deployed on LangSmith).
5. Run the eval (results appear under **Datasets & Experiments**):

```bash
python -m evals.run_eval --local             # quick check in the terminal
python -m evals.run_eval                     # uploads dataset + experiment to LangSmith
PROMPT_VERSION=v1 python -m evals.run_eval   # compare prompt versions as experiments
```

---

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public or private).
2. At [share.streamlit.io](https://share.streamlit.io/) → **Create app** → pick the repo, branch `main`, main file `app.py`. Under **Advanced settings** choose Python 3.11+.
3. Paste your secrets in TOML form (same keys as `.env.example`):

```toml
OPENROUTER_API_KEY = "sk-or-v1-..."
LLM_MODEL = "<provider>/<model-id>"
DATABASE_URL = "postgresql://...:5432/postgres?sslmode=require"
REDIS_URL = "redis://default:...@...:..."
LANGSMITH_TRACING = "true"
LANGSMITH_API_KEY = "lsv2_..."
LANGSMITH_PROJECT = "travel-planner-agent"
# LANGSMITH_ENDPOINT = "https://apac.api.smith.langchain.com"   # only for EU/APAC accounts
```

After changing secrets, use **⋮ → Reboot app** so the new values are picked up.

`app.py` copies Streamlit secrets into environment variables at startup, so the same code works locally and hosted.

**Why not Vercel?** The agent is a stateful, long-running Python process (streaming, DB connection pools, multi-step tool loops). Streamlit Community Cloud runs it as-is. Vercel's serverless functions fit a stateless API layer better; a later version could split the graph into a FastAPI/LangGraph server and put a Next.js front end on Vercel.

> Note: the username + PIN sign-in keeps travelers' data apart in a public demo, but it is not full authentication (no PIN reset, no email verification). Use Streamlit's built-in OIDC login or another identity provider before storing anything sensitive.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `database "postgres/sslmode=require" does not exist` | Use `?sslmode=require`, not `/sslmode=require`, at the end of `DATABASE_URL`. |
| `... is not a valid model ID` | `LLM_MODEL` must be an exact id from [openrouter.ai/models](https://openrouter.ai/models) that supports tool calling. |
| Sidebar says `Tracing: on` but LangSmith is empty | Wrong region: set `LANGSMITH_ENDPOINT` for EU/APAC accounts, and look under **Tracing** in the same workspace the API key belongs to. |
| Sidebar says `Checkpoints: memory` on Streamlit Cloud | `DATABASE_URL` is missing from Secrets; profiles and chats will reset on restart. |
| "I don't have access to your previous itinerary" | Only plans saved via the `build_itinerary` tool are stored; check the **🗂️ Trips** tab. |

---

## Roadmap

- **Human-in-the-loop**: `interrupt()` before `build_itinerary` so the user approves the draft plan, then `Command(resume=...)`.
- **Semantic preference search**: enable the `PostgresStore` vector index (pgvector) and search preferences by meaning.
- **Redis vector index**: move the semantic cache to a RediSearch/vector index once the entry count grows.
- **Real data sources**: flights/hotels APIs instead of the static catalogue.
- **LLM-as-judge evals**: itinerary quality and preference adherence, not just tool selection.
- **Real auth**: Google/GitHub login (Streamlit OIDC) instead of username + PIN, with PIN reset.

## License

MIT
