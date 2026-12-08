from langchain_core.messages import AIMessage

from travel_agent.cache import InMemoryKV, SemanticCache
from travel_agent.persistence import build_persistence
from travel_agent.runtime import TravelPlanner
from tests.fakes import ScriptedChatModel, tool_call
from tests.test_cache import fake_embed


def make_planner(responses):
    llm = ScriptedChatModel(responses=list(responses))
    cache = SemanticCache(InMemoryKV(), fake_embed, threshold=0.95)
    return TravelPlanner(persistence=build_persistence(""), cache=cache, cache_backend="memory", llm=llm), llm


def test_stream_emits_tool_events_and_final_answer():
    planner, _ = make_planner([tool_call("get_attractions", {"destination": "Goa"}), AIMessage("Goa ideas")])
    events = list(planner.stream("goa trip 3 days", "t1", "u1"))
    kinds = [e.kind for e in events]
    assert "tool_call" in kinds and "tool_result" in kinds
    assert events[-1].kind == "done" and events[-1].data == "Goa ideas"


def test_semantic_cache_skips_llm_on_repeat_question_in_new_thread():
    planner, llm = make_planner([AIMessage("Goa ideas")])
    list(planner.stream("goa trip 3 days", "t1", "u1"))
    calls_before = len(llm.calls)
    events = list(planner.stream("3 days goa trip", "t2", "u1"))
    assert events[0].kind == "cache_hit"
    assert events[-1].data == "Goa ideas"
    assert len(llm.calls) == calls_before  # no LLM call
    # The cached exchange is recorded in the new thread's state.
    assert len(planner.graph.get_state({"configurable": {"thread_id": "t2"}}).values["messages"]) == 2
