"""Replay and fork using LangGraph checkpoints.

Every super-step of the graph is saved as a checkpoint. That gives us:

* history  : graph.get_state_history(config) -> newest-first StateSnapshots
* replay   : graph.invoke(None, config_with_checkpoint_id) re-executes the graph
             from that point (nodes after it run again, LLM is called again).
* fork     : graph.update_state(past_config, edited_values) writes a NEW
             checkpoint branching off the past one; invoking from it produces
             an alternative timeline while the original stays intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


@dataclass
class CheckpointView:
    checkpoint_id: str
    parent_id: str | None
    step: int
    source: str
    next_nodes: tuple[str, ...]
    num_messages: int
    last_message: str
    created_at: str | None
    config: dict


def _preview(msg) -> str:
    if isinstance(msg, AIMessage) and msg.tool_calls:
        return "AI -> " + ", ".join(tc["name"] for tc in msg.tool_calls)
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    return f"{msg.type}: {text[:90]}"


def list_checkpoints(graph, thread_id: str, limit: int = 50) -> list[CheckpointView]:
    config = {"configurable": {"thread_id": thread_id}}
    views = []
    for snap in graph.get_state_history(config, limit=limit):
        msgs = snap.values.get("messages", [])
        parent = snap.parent_config["configurable"]["checkpoint_id"] if snap.parent_config else None
        views.append(CheckpointView(
            checkpoint_id=snap.config["configurable"]["checkpoint_id"],
            parent_id=parent,
            step=snap.metadata.get("step", -1),
            source=snap.metadata.get("source", ""),
            next_nodes=tuple(snap.next),
            num_messages=len(msgs),
            last_message=_preview(msgs[-1]) if msgs else "(empty)",
            created_at=snap.created_at,
            config=snap.config,
        ))
    return views


def human_turn_checkpoints(graph, thread_id: str) -> list[CheckpointView]:
    """Checkpoints where a user message was just added and the agent is about
    to respond. These are the natural places to fork ("what if I'd said X")."""
    return [
        cp for cp in list_checkpoints(graph, thread_id)
        if cp.next_nodes == ("agent",) and cp.last_message.startswith("human:")
    ]


def replay(graph, thread_id: str, checkpoint_id: str, extra_config: dict | None = None) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": "",
                               "checkpoint_id": checkpoint_id, **(extra_config or {})}}
    return graph.invoke(None, config)


def fork(graph, thread_id: str, checkpoint_id: str, new_text: str,
         extra_config: dict | None = None) -> tuple[dict[str, Any], dict]:
    """Replace the latest human message at `checkpoint_id` with `new_text` and run.

    Reusing the original message id makes the add_messages reducer *replace* it
    instead of appending a second user message.
    Returns (final_state, forked_config).
    """
    base = {"configurable": {"thread_id": thread_id, "checkpoint_ns": "", "checkpoint_id": checkpoint_id}}
    snap = graph.get_state(base)
    last_human = next((m for m in reversed(snap.values["messages"]) if isinstance(m, HumanMessage)), None)
    if last_human is None:
        raise ValueError("No user message at this checkpoint to edit")
    forked_config = graph.update_state(snap.config, {"messages": [HumanMessage(content=new_text, id=last_human.id)]})
    run_config = {"configurable": {**forked_config["configurable"], **(extra_config or {})}}
    return graph.invoke(None, run_config), forked_config


def final_answer(state: dict[str, Any]) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage) and not msg.tool_calls and msg.content:
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def tools_called(state: dict[str, Any]) -> list[str]:
    return [tc["name"] for m in state.get("messages", []) if isinstance(m, AIMessage) for tc in m.tool_calls]
