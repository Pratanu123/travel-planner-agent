# Setup guide

All values go in **one place per environment**:

| Where you run it | Where the values go |
|---|---|
| Your laptop | `.env` in the project root (`cp .env.example .env`). It is git-ignored, never commit it. |
| Streamlit Community Cloud | App → **Settings → Secrets**, same keys in TOML form (`KEY = "value"`). |

You can add services one at a time. The sidebar shows what is active, e.g. `Checkpoints: postgres · Cache: redis · Tracing: on`.

---

## 1. OpenRouter (LLM + embeddings)

1. Sign in at [openrouter.ai](https://openrouter.ai/) and add a little credit (embeddings and most capable models are paid).
2. Open **Keys** → **Create Key** → copy it (starts with `sk-or-`).
3. On [openrouter.ai/models](https://openrouter.ai/models), filter for models that support **tools** (tool calling) and copy the model id, e.g. `<provider>/<model-name>`.

```dotenv
OPENROUTER_API_KEY=sk-or-v1-...
LLM_MODEL=<provider>/<model-name>
# optional, this is the default:
# EMBEDDING_MODEL=openai/text-embedding-3-small
```

The base URL `https://openrouter.ai/api/v1` is set automatically when `OPENROUTER_API_KEY` is present.

## 2. Supabase Postgres (checkpoints, preferences, trips)

1. Sign in at [supabase.com](https://supabase.com/dashboard) (GitHub login works) → **New project**. Choose a region close to you and **save the database password** you set.
2. Left menu → **SQL Editor** → **New query** → paste the contents of `migrations/001_init.sql` → **Run**. Repeat with `migrations/002_travelers.sql`.
3. Click **Connect** at the top of the project page → choose **Session pooler** → copy the URI. It looks like:
   `postgresql://postgres.<project-ref>:<password>@aws-<n>-<region>.pooler.supabase.com:5432/postgres`
4. Replace `[YOUR-PASSWORD]` with your database password. If it contains characters like `@ # / :`, URL-encode them (or reset the password to letters and numbers).
5. Add `?sslmode=require` at the end.

```dotenv
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-<n>-<region>.pooler.supabase.com:5432/postgres?sslmode=require
```

Use the **Session pooler** (port 5432), not the direct connection: the shared pooler works over IPv4, the direct connection is IPv6 unless you buy the IPv4 add-on. LangGraph creates its own checkpoint/store tables on first run.

## 3. Redis Cloud (semantic cache)

1. Sign up at [redis.io/try-free](https://redis.io/try-free/) (Google/GitHub login works) and activate your account from the email.
2. On **Create your database**, keep the **Free** plan, pick a cloud vendor and a region near your Supabase region → **Create database**. Wait for the green active status.
3. On the database page, **Configuration → Security → Default user → Configure** → eye icon → copy the **Default user password**.
4. Copy the **Public endpoint** (`host:port`) from the **General** section (or from **Connect** → Redis client → Python).

```dotenv
REDIS_URL=redis://default:<password>@<host>:<port>
```

If the connect snippet shows `ssl=True`, use `rediss://` instead of `redis://`.

## 4. LangSmith (tracing + evals)

1. Sign up at [smith.langchain.com](https://smith.langchain.com/) (Google/GitHub/email).
2. **Settings → API Keys → Create API Key**. A **Personal Access Token** is fine for this project. Copy it; it is shown only once.
   (A *tracing-only* key is not enough for `evals/run_eval.py`, which creates datasets and experiments.)

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=travel-planner-agent
```

If you chose a non-US region when signing up (your LangSmith URL starts with `eu.` or `apac.`), also set the matching API endpoint, otherwise traces are silently rejected:

```dotenv
LANGSMITH_ENDPOINT=https://apac.api.smith.langchain.com   # APAC
# LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # EU
```

The project appears under **Tracing** after the first chat message. The sidebar's **Check LangSmith connection** button shows the exact error if it doesn't.

---

## Check everything

```bash
source .venv/bin/activate
pytest                               # offline tests, no keys needed
streamlit run app.py                 # sidebar should say postgres / redis / tracing on
python -m evals.run_eval --local     # tool-selection eval using your real model
python -m evals.run_eval             # same, uploaded to LangSmith as an experiment
```

## Streamlit Community Cloud secrets (example)

```toml
OPENROUTER_API_KEY = "sk-or-v1-..."
LLM_MODEL = "<provider>/<model-name>"
DATABASE_URL = "postgresql://postgres.<ref>:<password>@aws-<n>-<region>.pooler.supabase.com:5432/postgres?sslmode=require"
REDIS_URL = "redis://default:<password>@<host>:<port>"
LANGSMITH_TRACING = "true"
LANGSMITH_API_KEY = "lsv2_..."
LANGSMITH_PROJECT = "travel-planner-agent"
```
