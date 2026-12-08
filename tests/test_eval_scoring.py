import json
from pathlib import Path

from evals.run_eval import score, tool_selection
from travel_agent.tools import TOOL_NAMES


def test_score_perfect_and_partial():
    assert score(["a", "b"], ["a", "b"]) == {"tool_recall": 1.0, "tool_precision": 1.0, "exact_set_match": 1.0}
    s = score(["a", "c"], ["a", "b"])
    assert s["tool_recall"] == 0.5 and s["tool_precision"] == 0.5 and s["exact_set_match"] == 0.0
    assert score([], ["a"])["tool_recall"] == 0.0


def test_langsmith_evaluator_shape():
    out = tool_selection({"tools": ["get_weather"]}, {"expected_tools": ["get_weather"]})
    assert {m["key"] for m in out} == {"tool_recall", "tool_precision", "exact_set_match"}


def test_dataset_only_references_real_tools():
    rows = json.loads((Path(__file__).parents[1] / "evals" / "dataset.json").read_text())
    assert 15 <= len(rows) <= 20
    for row in rows:
        assert set(row["expected_tools"]) <= set(TOOL_NAMES), row
