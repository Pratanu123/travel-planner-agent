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
    if isinstance(_v, str):
        os.environ.setdefault(_k, _v)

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
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("user_id", "demo-user")
ss.setdefault("traces", {})

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🧭 Travel Planner")
    ss.user_id = st.text_input("User id (long-term memory key)", ss.user_id)
    if st.button("➕ New trip conversation", width="stretch"):
        ss.thread_id = str(uuid.uuid4())
        st.rerun()
    ss.thread_id = st.text_input("Thread id", ss.thread_id)
    st.caption(
        f"Checkpoints: **{planner.persistence.backend}** · Cache: **{planner.cache_backend}** · "
        f"Tracing: **{'on' if settings.tracing_enabled else 'off'}** · Prompt: **{settings.prompt_version}** · "
        f"Model: **{settings.openai_model}**"
    )
    prefs = load_preferences(planner.persistence.store, ss.user_id)
    st.subheader("Saved preferences")
    st.json(prefs) if prefs else st.caption("None yet. Try: “I'm vegetarian and hate early flights.”")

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
            for ev in planner.stream(prompt, ss.thread_id, ss.user_id, run_id=run_id):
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
            status.update(state="complete", label="Done")
        ss.traces[ss.thread_id] = run_id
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
            extra = {"user_id": ss.user_id}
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
    trips = planner.persistence.trips.list_for_user(ss.user_id)
    if not trips:
        st.caption("No saved itineraries yet. The agent saves one when it calls build_itinerary.")
    for t in trips:
        with st.expander(f"{t['destination']} · {t['days']} days · {str(t['created_at'])[:16]}"):
            st.json(t["itinerary"])
