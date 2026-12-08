"""Tool-selection evaluation.

For each query we run the agent on a fresh in-memory thread and compare the
set of tools it called with the expected set.

Metrics
  tool_recall     : share of expected tools that were called (did it use what it should?)
  tool_precision  : share of called tools that were expected (did it avoid noise?)
  exact_set_match : 1 if called set == expected set

Usage
  python -m evals.run_eval --local            # print results, no LangSmith upload
  python -m evals.run_eval                    # create/refresh dataset + LangSmith experiment
  PROMPT_VERSION=v1 python -m evals.run_eval  # compare prompt versions side by side in LangSmith
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from travel_agent.config import settings
from travel_agent.graph import build_graph
from travel_agent.persistence import InMemoryTripRepository
from travel_agent.runtime import make_llm
from travel_agent.time_travel import tools_called

DATASET_NAME = "travel-planner-tool-selection"
DATA = json.loads((Path(__file__).parent / "dataset.json").read_text())


def build_target():
    llm = make_llm(temperature=0)
    graph = build_graph(llm, InMemorySaver(), InMemoryStore(), InMemoryTripRepository())

    def target(inputs: dict) -> dict:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": f"eval-{uuid.uuid4().hex[:8]}"},
               "recursion_limit": 25}
        state = graph.invoke({"messages": [HumanMessage(inputs["query"])]}, cfg)
        return {"tools": tools_called(state)}

    return target


def score(called: list[str], expected: list[str]) -> dict[str, float]:
    c, e = set(called), set(expected)
    return {
        "tool_recall": len(c & e) / len(e) if e else 1.0,
        "tool_precision": len(c & e) / len(c) if c else (1.0 if not e else 0.0),
        "exact_set_match": float(c == e),
    }


# LangSmith evaluator signature: (outputs, reference_outputs) -> list of metric dicts
def tool_selection(outputs: dict, reference_outputs: dict) -> list[dict]:
    s = score(outputs.get("tools", []), reference_outputs["expected_tools"])
    return [{"key": k, "score": v} for k, v in s.items()]


def run_local() -> None:
    target = build_target()
    totals = {"tool_recall": 0.0, "tool_precision": 0.0, "exact_set_match": 0.0}
    for row in DATA:
        called = target({"query": row["query"]})["tools"]
        s = score(called, row["expected_tools"])
        for k in totals:
            totals[k] += s[k]
        flag = "OK " if s["exact_set_match"] else "DIFF"
        print(f"[{flag}] {row['query'][:60]:60} expected={row['expected_tools']} got={called}")
    n = len(DATA)
    print("\n" + "  ".join(f"{k}={v / n:.2f}" for k, v in totals.items()), f"(n={n}, prompt={settings.prompt_version})")


def run_langsmith() -> None:
    from langsmith import Client, evaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        ds = client.create_dataset(DATASET_NAME, description="Expected tool calls for travel planner queries")
        client.create_examples(
            dataset_id=ds.id,
            examples=[{"inputs": {"query": r["query"]}, "outputs": {"expected_tools": r["expected_tools"]}} for r in DATA],
        )
        print(f"Created dataset {DATASET_NAME} with {len(DATA)} examples")
    results = evaluate(
        build_target(),
        data=DATASET_NAME,
        evaluators=[tool_selection],
        experiment_prefix=f"prompt-{settings.prompt_version}",
        metadata={"prompt_version": settings.prompt_version, "model": settings.openai_model},
        max_concurrency=4,
    )
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="run without uploading to LangSmith")
    args = parser.parse_args()
    run_local() if args.local else run_langsmith()
