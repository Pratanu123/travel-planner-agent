"""The LangGraph graph.

    START -> agent --(tool calls?)--> tools -> agent ... 
               |--(long history?)--> summarize -> END
               '--(done)----------> END

* agent      : LLM with tools bound. Before each call the history is trimmed to a
               token budget and the running summary + saved preferences are
               injected into the system prompt.
* tools      : prebuilt ToolNode that executes whichever tools the LLM chose.
* summarize  : when the thread gets long, older messages are folded into a
               summary and removed from state (keeps cost and latency flat).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_config, get_store
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from .config import settings
from .persistence import TripRepository
from .prompts import get_prompt
from .tools import build_tools, load_preferences

KEEP_AFTER_SUMMARY = 6


class TravelState(MessagesState):
    summary: str


def _system_prompt(summary: str, preferences: dict[str, str], prompt_version: str) -> SystemMessage:
    parts = [get_prompt(prompt_version)]
    if preferences:
        prefs = "\n".join(f"- {k}: {v}" for k, v in sorted(preferences.items()))
        parts.append(f"Saved traveler preferences (respect these):\n{prefs}")
    if summary:
        parts.append(f"Summary of the earlier conversation:\n{summary}")
    return SystemMessage("\n\n".join(parts))


def _trim(messages: list[AnyMessage], max_tokens: int) -> list[AnyMessage]:
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",      # never start on an orphaned ToolMessage
        allow_partial=False,
    )


def route_after_agent(state: TravelState, summarize_after: int | None = None) -> Literal["tools", "summarize", "__end__"]:
    """Pure routing function (unit-tested directly)."""
    limit = summarize_after or settings.summarize_after_messages
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    if len(state["messages"]) > limit:
        return "summarize"
    return END


def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    store: BaseStore,
    trips: TripRepository,
    *,
    prompt_version: str | None = None,
    max_context_tokens: int | None = None,
    summarize_after: int | None = None,
):
    prompt_version = prompt_version or settings.prompt_version
    max_tokens = max_context_tokens or settings.max_context_tokens
    tools = build_tools(trips)
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: TravelState) -> dict:
        user_id = get_config().get("configurable", {}).get("user_id", "anonymous")
        prefs = load_preferences(get_store(), user_id)
        system = _system_prompt(state.get("summary", ""), prefs, prompt_version)
        history = _trim(state["messages"], max_tokens)
        response = llm_with_tools.invoke([system, *history])
        return {"messages": [response]}

    def summarize(state: TravelState) -> dict:
        messages = state["messages"]
        # Cut so the kept tail starts on a HumanMessage (keeps tool-call pairs intact).
        cut = max(0, len(messages) - KEEP_AFTER_SUMMARY)
        while cut > 0 and not isinstance(messages[cut], HumanMessage):
            cut -= 1
        if cut == 0:
            return {}
        old = messages[:cut]
        previous = state.get("summary", "")
        instruction = (
            "Update this running summary of a travel-planning chat with the new messages. "
            "Keep destinations, dates, budgets, decisions and open questions. Max 120 words.\n\n"
            f"Existing summary:\n{previous or '(none)'}"
        )
        result = llm.invoke([SystemMessage(instruction), *_trim(old, max_tokens),
                             HumanMessage("Write the updated summary now.")])
        return {
            "summary": result.content if isinstance(result.content, str) else str(result.content),
            "messages": [RemoveMessage(id=m.id) for m in old],
        }

    builder = StateGraph(TravelState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("summarize", summarize)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        lambda s: route_after_agent(s, summarize_after),
        {"tools": "tools", "summarize": "summarize", END: END},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("summarize", END)
    return builder.compile(checkpointer=checkpointer, store=store)
