from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END
from langgraph.store.memory import InMemoryStore

from travel_agent import time_travel as tt
from travel_agent.graph import build_graph, route_after_agent
from travel_agent.persistence import InMemoryTripRepository
from tests.fakes import ScriptedChatModel, tool_call


def make_graph(responses, **kw):
    llm = ScriptedChatModel(responses=list(responses))
    store = InMemoryStore()
    graph = build_graph(llm, InMemorySaver(), store, InMemoryTripRepository(), prompt_version="v2", **kw)
    return graph, llm, store


def cfg(thread="t1", user="u1"):
    return {"configurable": {"thread_id": thread, "user_id": user}}


# --------------------------------------------------------------------------- routing
def test_route_to_tools_when_tool_calls():
    state = {"messages": [HumanMessage("hi"), tool_call("get_attractions", {"destination": "Goa"})]}
    assert route_after_agent(state, summarize_after=50) == "tools"


def test_route_to_end_when_plain_answer():
    state = {"messages": [HumanMessage("hi"), AIMessage("hello")]}
    assert route_after_agent(state, summarize_after=50) == END


def test_route_to_summarize_when_history_long():
    msgs = [HumanMessage(f"q{i}") if i % 2 == 0 else AIMessage(f"a{i}") for i in range(10)]
    assert route_after_agent({"messages": msgs}, summarize_after=8) == "summarize"


# --------------------------------------------------------------------------- full loop
def test_agent_calls_tool_then_answers():
    graph, llm, _ = make_graph([
        tool_call("estimate_budget", {"destination": "Goa", "days": 3}),
        AIMessage("A 3-day mid-range Goa trip is about INR 18k."),
    ])
    out = graph.invoke({"messages": [HumanMessage("Budget for 3 days in Goa?")]}, cfg())
    kinds = [type(m).__name__ for m in out["messages"]]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    tool_msg = out["messages"][2]
    assert isinstance(tool_msg, ToolMessage) and '"total"' in tool_msg.content
    assert tt.tools_called(out) == ["estimate_budget"]
    assert len(llm.calls) == 2


def test_saved_preferences_are_injected_into_system_prompt():
    graph, llm, store = make_graph([
        tool_call("save_preference", {"key": "diet", "value": "vegetarian"}),
        AIMessage("Noted."),
        AIMessage("Here are veg-friendly ideas."),
    ])
    graph.invoke({"messages": [HumanMessage("I'm vegetarian")]}, cfg("t1", "u7"))
    # New thread, same user: preference is long-term memory, not thread memory.
    graph.invoke({"messages": [HumanMessage("Suggest a trip")]}, cfg("t2", "u7"))
    system = llm.calls[-1][0]
    assert isinstance(system, SystemMessage) and "diet: vegetarian" in system.content
    assert len(llm.calls[-1]) == 2  # system + only this thread's message


def test_trimming_keeps_prompt_small():
    graph, llm, _ = make_graph([AIMessage("ok")] * 6, max_context_tokens=60, summarize_after=100)
    for i in range(6):
        graph.invoke({"messages": [HumanMessage(f"message number {i} " + "x " * 20)]}, cfg())
    last_prompt = llm.calls[-1]
    assert isinstance(last_prompt[1], HumanMessage)
    assert len(last_prompt) < 12  # far fewer than the 11 messages in state + system


def test_summarize_folds_old_messages():
    responses = [AIMessage(f"answer {i}") for i in range(5)] + [AIMessage("SUMMARY: user plans Goa")]
    graph, _, _ = make_graph(responses, summarize_after=8)
    state = None
    for i in range(5):
        state = graph.invoke({"messages": [HumanMessage(f"question {i}")]}, cfg())
    assert state["summary"] == "SUMMARY: user plans Goa"
    assert len(state["messages"]) <= 6
    assert isinstance(state["messages"][0], HumanMessage)


# --------------------------------------------------------------------------- time travel
def test_history_replay_and_fork():
    graph, llm, _ = make_graph([
        tool_call("get_attractions", {"destination": "Goa"}),
        AIMessage("Goa plan"),
    ])
    graph.invoke({"messages": [HumanMessage("Plan 3 days in Goa")]}, cfg())

    history = tt.list_checkpoints(graph, "t1")
    assert len(history) >= 4
    forks = tt.human_turn_checkpoints(graph, "t1")
    assert len(forks) == 1
    fork_point = forks[0]

    # Replay: re-run from the checkpoint right after the user message.
    llm.responses.extend([AIMessage("Goa plan (replayed)")])
    replayed = tt.replay(graph, "t1", fork_point.checkpoint_id, {"user_id": "u1"})
    assert tt.final_answer(replayed) == "Goa plan (replayed)"

    # Fork: change Goa -> Kerala at the same checkpoint.
    llm.responses.extend([
        tool_call("get_attractions", {"destination": "Kerala"}, "call_k"),
        AIMessage("Kerala plan"),
    ])
    forked, forked_cfg = tt.fork(graph, "t1", fork_point.checkpoint_id, "Plan 3 days in Kerala", {"user_id": "u1"})
    humans = [m for m in forked["messages"] if isinstance(m, HumanMessage)]
    assert [h.content for h in humans] == ["Plan 3 days in Kerala"]  # replaced, not appended
    assert tt.final_answer(forked) == "Kerala plan"
    assert tt.tools_called(forked) == ["get_attractions"]

    # Original branch is still intact in history.
    original = graph.get_state({"configurable": {"thread_id": "t1", "checkpoint_id": history[0].checkpoint_id}})
    assert tt.final_answer(original.values) == "Goa plan"
    assert forked_cfg["configurable"]["checkpoint_id"] != fork_point.checkpoint_id
