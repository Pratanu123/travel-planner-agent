"""Streamlit UI: chat with streaming, Time Travel (replay/fork) and saved trips."""

from __future__ import annotations

import json
import uuid

import streamlit as st

# Streamlit Community Cloud exposes secrets via st.secrets; mirror them into env
# before importing settings so the same code works locally (.env) and hosted.
import os

try:
    _secrets = dict(st.secrets)
except Exception:  # no secrets.toml locally -> rely on .env
    _secrets = {}
for _k, _v in _secrets.items():
    if isinstance(_v, bool):  # TOML `KEY = true` (no quotes) arrives as a bool
        os.environ[_k] = "true" if _v else "false"
    elif isinstance(_v, (str, int, float)):
        os.environ[_k] = str(_v)

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from travel_agent import time_travel as tt  # noqa: E402
from travel_agent.config import settings  # noqa: E402
from travel_agent.runtime import TravelPlanner  # noqa: E402
from travel_agent.tools import load_preferences  # noqa: E402

st.set_page_config(page_title="Travel Planner Agent", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Connecting to Postgres / Redis…")
def get_planner() -> TravelPlanner:
    return TravelPlanner.from_env()


def trace_url(run_id: uuid.UUID) -> str | None:
    if not settings.tracing_enabled:
        return None
    try:
        from langsmith import Client

        client = Client()
        return client.get_run_url(run=client.read_run(run_id), project_name=settings.langsmith_project)
    except Exception:
        return None


planner = get_planner()
store = planner.persistence.store
accounts = planner.persistence.accounts
ss = st.session_state
ss.setdefault("traces", {})

DIETS = ["No preference", "Vegetarian", "Vegan", "Jain", "Eggetarian", "Non-vegetarian", "Halal"]
STYLES = ["budget", "mid", "luxury"]
FLIGHTS = ["No preference", "No flights before 9am", "No overnight flights", "Prefer trains over flights"]
INTERESTS = ["beach", "mountains", "heritage", "nature", "adventure", "spiritual", "food",
             "shopping", "nightlife", "relaxing", "international"]


def preferences_form(prefix: str, current: dict[str, str] | None = None) -> dict[str, str]:
    """Shared form for onboarding and editing. Returns cleaned preferences."""
    current = current or {}

    def idx(options, value):
        return options.index(value) if value in options else 0

    c1, c2 = st.columns(2)
    diet = c1.selectbox("Food preference", DIETS, idx(DIETS, current.get("diet", "").capitalize()), key=f"{prefix}_diet")
    style = c2.selectbox("Usual budget style", STYLES, idx(STYLES, current.get("budget_style", "mid")), key=f"{prefix}_style")
    home = c1.text_input("Home city", current.get("home_city", ""), key=f"{prefix}_home")
    flights = c2.selectbox("Travel timing", FLIGHTS, idx(FLIGHTS, current.get("flights", "")), key=f"{prefix}_flights")
    interests = st.multiselect(
        "Interests", INTERESTS,
        [i for i in current.get("interests", "").split(", ") if i in INTERESTS], key=f"{prefix}_interests",
    )
    notes = st.text_input("Anything else? (e.g. travelling with kids, no long drives)", current.get("notes", ""), key=f"{prefix}_notes")
    prefs = {
        "diet": "" if diet == "No preference" else diet.lower(),
        "budget_style": style,
        "home_city": home.strip(),
        "flights": "" if flights == "No preference" else flights.lower(),
        "interests": ", ".join(interests),
        "notes": notes.strip()[:200],
    }
    return {k: v for k, v in prefs.items() if v}


# ---------------------------------------------------------------- sign-in gate
if "account" not in ss:
    st.title("🧭 Travel Planner")
    st.write("Plan trips with an AI agent that remembers how you like to travel.")
    new_tab, back_tab = st.tabs(["🆕 I'm new here", "👋 I've been here before"])

    with new_tab:
        st.caption("Pick a username and a PIN so only you can see and change your preferences.")
        with st.form("register"):
            c1, c2 = st.columns(2)
            display = c1.text_input("Your name")
            username = c2.text_input("Choose a username", help="3-30 chars: a-z, 0-9, . _ -")
            pin = c1.text_input("PIN (4-8 digits)", type="password")
            pin2 = c2.text_input("Confirm PIN", type="password")
            st.markdown("**Your travel preferences**")
            prefs = preferences_form("new")
            if st.form_submit_button("Create my profile", type="primary"):
                try:
                    if pin != pin2:
                        raise ValueError("PINs don't match.")
                    acct = accounts.register(username, pin, display)
                    from travel_agent.tools import save_preferences

                    save_preferences(store, acct.user_id, prefs)
                    ss.account = acct
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with back_tab:
        with st.form("signin"):
            username = st.text_input("Username")
            pin = st.text_input("PIN", type="password")
            if st.form_submit_button("Continue", type="primary"):
                try:
                    ss.account = accounts.sign_in(username, pin)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    if planner.persistence.backend == "memory":
        st.info("Demo mode: no DATABASE_URL set, so profiles are kept in memory and reset when the app restarts.")
    st.stop()

account = ss.account
user_id = account.user_id

# Only ever open threads that belong to this traveler.
from travel_agent.tools import delete_preference, list_threads, save_preferences  # noqa: E402

my_threads = list_threads(store, user_id)
owned_ids = {t[0] for t in my_threads}
if ss.get("thread_owner") != user_id or (ss.get("thread_id") not in owned_ids and not ss.get("thread_is_new")):
    ss.thread_id, ss.thread_is_new, ss.thread_owner = str(uuid.uuid4()), True, user_id

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🧭 Travel Planner")
    st.write(f"Signed in as **{account.display_name}** (`{account.username}`)")
    if st.button("Sign out", width="stretch"):
        for key in ("account", "thread_id", "thread_is_new", "thread_owner", "tt_result"):
            ss.pop(key, None)
        st.rerun()

    st.subheader("Conversations")
    if st.button("➕ New trip conversation", width="stretch"):
        ss.thread_id, ss.thread_is_new = str(uuid.uuid4()), True
        ss.pop("tt_result", None)
        st.rerun()
    if my_threads:
        options = {tid: f"{title[:40]} · {updated[:10]}" for tid, title, updated in my_threads}
        if ss.thread_is_new:
            options = {ss.thread_id: "(new conversation)", **options}
        chosen = st.radio("Open", list(options), format_func=options.get,
                          index=list(options).index(ss.thread_id), label_visibility="collapsed")
        if chosen != ss.thread_id:
            ss.thread_id, ss.thread_is_new = chosen, False
            ss.pop("tt_result", None)
            st.rerun()

    prefs = load_preferences(store, user_id)
    with st.expander("My preferences", expanded=False):
        if prefs:
            for k, v in sorted(prefs.items()):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"**{k}**: {v}")
                if c2.button("✕", key=f"del_{k}", help=f"Forget {k}"):
                    delete_preference(store, user_id, k)
                    st.rerun()
        else:
            st.caption("None yet.")
        with st.form("edit_prefs"):
            updated = preferences_form("edit", prefs)
            if st.form_submit_button("Save preferences"):
                form_keys = {"diet", "budget_style", "home_city", "flights", "interests", "notes"}
                for cleared in (form_keys & prefs.keys()) - updated.keys():
                    delete_preference(store, user_id, cleared)
                save_preferences(store, user_id, updated)
                st.rerun()
        st.caption("The agent also saves preferences you mention in chat, e.g. “I'm vegetarian”.")

    if settings.tracing_enabled and st.button("Check LangSmith connection", width="stretch"):
        try:
            from langsmith import Client

            client = Client()
            projects = [p.name for p in client.list_projects(limit=20)]
            st.success(
                f"Connected to {client.api_url}. Traces go to project **{settings.langsmith_project}**. "
                f"Projects visible to this key: {', '.join(projects) or 'none yet'}"
            )
        except Exception as exc:
            st.error(f"LangSmith rejected the connection: {type(exc).__name__}: {str(exc)[:300]}")
    st.caption(
        f"Checkpoints: **{planner.persistence.backend}** · Cache: **{planner.cache_backend}** · "
        f"Tracing: **{'on' if settings.tracing_enabled else 'off'}** · Prompt: **{settings.prompt_version}** · "
        f"Model: **{settings.openai_model}**"
    )

config = {"configurable": {"thread_id": ss.thread_id}}
plan_tab, tt_tab, trips_tab = st.tabs(["💬 Plan", "⏪ Time Travel", "🗂️ Trips"])


def render_messages(messages, container):
    for msg in messages:
        if isinstance(msg, HumanMessage):
            container.chat_message("user").markdown(msg.content)
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                with container.chat_message("assistant"):
                    for tc in msg.tool_calls:
                        st.caption(f"🔧 `{tc['name']}` {json.dumps(tc['args'])[:200]}")
            elif msg.content:
                container.chat_message("assistant").markdown(msg.content)
        elif isinstance(msg, ToolMessage) and msg.name == "build_itinerary":
            container.chat_message("assistant").markdown(str(msg.content))


# ---------------------------------------------------------------- chat
with plan_tab:
    state = planner.graph.get_state(config)
    if state.values.get("summary"):
        st.info(f"Conversation summary (older messages folded): {state.values['summary']}")
    render_messages(state.values.get("messages", []), st)

    if prompt := st.chat_input("Where do you want to go? e.g. 4 days in December, beaches, ₹40k for two"):
        st.chat_message("user").markdown(prompt)
        run_id = uuid.uuid4()
        with st.chat_message("assistant"):
            status = st.status("Thinking…", expanded=False)
            placeholder = st.empty()
            streamed = ""
            try:
                for ev in planner.stream(prompt, ss.thread_id, user_id, run_id=run_id):
                    if ev.kind == "token":
                        streamed += ev.data
                        placeholder.markdown(streamed + "▌")
                    elif ev.kind == "tool_call":
                        status.update(label=f"Calling {ev.data['name']}…")
                        status.write(f"🔧 **{ev.data['name']}** `{json.dumps(ev.data['args'])[:300]}`")
                        streamed = ""  # tokens before a tool call are scratch text
                        placeholder.empty()
                    elif ev.kind == "tool_result":
                        status.write(f"✅ {ev.data['name']} → {ev.data['content'][:300]}")
                    elif ev.kind == "cache_hit":
                        status.update(label=f"Semantic cache hit (similarity {ev.data['score']:.3f})", state="complete")
                    elif ev.kind == "done":
                        placeholder.markdown(ev.data or streamed)
            except Exception as exc:  # show provider/config errors in the UI, not a traceback
                status.update(state="error", label="The model call failed")
                st.error(f"{type(exc).__name__}: {str(exc)[:400]}\n\n"
                         f"Check LLM_MODEL (currently `{settings.openai_model}`) and your API key.")
                st.stop()
            status.update(state="complete", label="Done")
        ss.traces[ss.thread_id] = run_id
        ss.thread_is_new = False
        if settings.tracing_enabled:
            try:
                from langchain_core.tracers.langchain import wait_for_all_tracers

                wait_for_all_tracers()
            except Exception:
                pass
        st.rerun()

    if (rid := ss.traces.get(ss.thread_id)) and (url := trace_url(rid)):
        st.link_button("Open last run in LangSmith", url)

# ---------------------------------------------------------------- time travel
with tt_tab:
    st.markdown(
        "Every graph step is a **checkpoint** in Postgres. **Replay** re-runs the graph from a "
        "past checkpoint. **Fork** edits the user message at that point (e.g. *Goa → Kerala*) and "
        "runs a new branch, leaving the original intact."
    )
    checkpoints = tt.list_checkpoints(planner.graph, ss.thread_id)
    if not checkpoints:
        st.caption("No checkpoints yet. Chat in the Plan tab first.")
    else:
        st.dataframe(
            [{"step": c.step, "source": c.source, "next": ",".join(c.next_nodes) or "END",
              "messages": c.num_messages, "last": c.last_message, "checkpoint_id": c.checkpoint_id[-12:]}
             for c in checkpoints],
            width="stretch", hide_index=True,
        )
        forkable = tt.human_turn_checkpoints(planner.graph, ss.thread_id)
        if forkable:
            labels = {f"step {c.step} · {c.last_message[:70]}": c for c in forkable}
            choice = labels[st.selectbox("Pick a user turn", list(labels))]
            original_text = choice.last_message.removeprefix("human: ")
            new_text = st.text_area("Edited message for the fork", original_text)
            col_replay, col_fork = st.columns(2)
            extra = {"user_id": user_id}
            if col_replay.button("⏯ Replay from here", width="stretch"):
                with st.spinner("Replaying…"):
                    out = tt.replay(planner.graph, ss.thread_id, choice.checkpoint_id, extra)
                ss.tt_result = ("Replay", original_text, tt.final_answer(out), tt.tools_called(out))
            if col_fork.button("🌿 Fork with edited message", width="stretch", type="primary"):
                with st.spinner("Running fork…"):
                    original = planner.graph.get_state(
                        {"configurable": {"thread_id": ss.thread_id, "checkpoint_ns": "",
                                          "checkpoint_id": checkpoints[0].checkpoint_id}}).values
                    out, _ = tt.fork(planner.graph, ss.thread_id, choice.checkpoint_id, new_text, extra)
                ss.tt_result = ("Fork", new_text, tt.final_answer(out), tt.tools_called(out),
                                original_text, tt.final_answer(original), tt.tools_called(original))
            if res := ss.get("tt_result"):
                if res[0] == "Fork":
                    left, right = st.columns(2)
                    left.subheader("Current branch")
                    left.caption(f"“{res[4]}” · tools: {', '.join(res[6]) or 'none'}")
                    left.markdown(res[5])
                    right.subheader("Forked branch")
                    right.caption(f"“{res[1]}” · tools: {', '.join(res[3]) or 'none'}")
                    right.markdown(res[2])
                else:
                    st.subheader("Replayed answer")
                    st.caption(f"tools: {', '.join(res[3]) or 'none'}")
                    st.markdown(res[2])

# ---------------------------------------------------------------- trips
with trips_tab:
    trips = planner.persistence.trips.list_for_user(user_id)
    if not trips:
        st.caption("No saved itineraries yet. The agent saves one when it calls build_itinerary.")
    for t in trips:
        with st.expander(f"{t['destination']} · {t['days']} days · {str(t['created_at'])[:16]}"):
            st.json(t["itinerary"])
