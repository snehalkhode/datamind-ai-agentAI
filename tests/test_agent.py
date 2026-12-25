"""Agent workflow tests with a scripted fake LLM (no network, no API key)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import agent
from agent import fallback_plan, is_grounded, run_agent
from llm import GroqLLM, LLMError
from schemas import Plan
from tools import load_csv

DF = load_csv((Path(__file__).parents[1] / "data" / "sales.csv").read_bytes())


class FakeLLM:
    """Returns scripted planner replies and records the payloads it received."""

    def __init__(self, *replies, answer="Done."):
        self.replies, self.reply_text, self.payloads = list(replies), answer, []

    def plan(self, payload):
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def answer(self, question, results):
        return self.reply_text


def plan_json(*calls):
    return json.dumps({"tool_calls": [{"tool": t, "arguments": a} for t, a in calls], "rationale": "test"})


REGION = ("group_analyzer", {"group_by": "Region", "value": "Revenue", "agg": "sum"})


def test_three_tool_workflow():
    llm = FakeLLM(plan_json(("dataset_profiler", {}), ("data_quality_analyzer", {}), REGION))
    state = run_agent("Full review", DF, llm)
    assert state["source"] == "llm" and state["answer_source"] == "llm"
    assert [t["status"] for t in state["trace"]] == ["success"] * 3
    assert [t["validation"] for t in state["trace"]] == ["passed"] * 3


def test_more_than_three_tools_is_invalid():
    with pytest.raises(ValidationError):
        Plan.model_validate_json(plan_json(*[("dataset_profiler", {})] * 4))


def test_unknown_tool_is_invalid():
    with pytest.raises(ValidationError):
        Plan.model_validate_json(plan_json(("shell", {"cmd": "ls"})))


def test_malformed_json_is_retried_once():
    llm = FakeLLM("not json", plan_json(REGION))
    state = run_agent("Revenue by region", DF, llm)
    assert state["attempts"] == 2 and state["source"] == "llm"
    assert "previous_error" in llm.payloads[1]


def test_two_bad_plans_use_fallback():
    llm = FakeLLM("oops", plan_json(("group_analyzer", {"group_by": "Nope", "value": "Revenue"})))
    state = run_agent("Compare total revenue across regions.", DF, llm)
    assert state["source"] == "fallback" and state["attempts"] == 2
    assert state["results"] and state["notices"]


def test_rate_limit_is_not_retried():
    llm = FakeLLM(LLMError("Groq rate limit reached."))
    state = run_agent("Check for missing values", DF, llm)
    assert len(llm.payloads) == 1 and state["source"] == "fallback"
    assert state["answer_source"] == "template"


@pytest.mark.parametrize("question,tools", [
    ("Summarise this dataset.", ["dataset_profiler"]),
    ("Check for missing values and duplicate records.", ["data_quality_analyzer"]),
    ("Which product generates the highest revenue?", ["group_analyzer"]),
    ("Compare total revenue across regions.", ["group_analyzer"]),
    ("Generate a bar chart showing revenue by product.", ["group_analyzer", "chart_generator"]),
    ("Find correlations between numerical columns.", ["statistical_analyzer"]),
    ("Identify the lowest performing region and generate a chart.", ["group_analyzer", "chart_generator"]),
    ("Analyse data quality and summarise sales performance.", ["data_quality_analyzer", "group_analyzer"]),
    ("Summarise the dataset, check data quality and find the highest revenue region.",
     ["dataset_profiler", "data_quality_analyzer", "group_analyzer"]),
])
def test_fallback_routing(question, tools):
    state = run_agent(question, DF)
    assert [t["tool"] for t in state["trace"]] == tools
    assert state["source"] == "fallback"


@pytest.mark.parametrize("question", [
    "Predict next year's revenue", "What is the revenue in West?", "Tell me a joke",
])
def test_unsupported_questions(question):
    state = run_agent(question, DF)
    assert not state["results"] and "can't answer" in state["answer"]


def test_follow_up_uses_context():
    first = run_agent("Which region generates the highest revenue?", DF)
    second = run_agent("Show me a chart for that.", DF,
                       history=first["history"], context=first["context"])
    assert second["trace"][0]["parameters"]["x"] == "Region"
    assert fallback_plan("Show me a chart for that.", DF, {}).unsupported_reason


def test_invented_numbers_are_replaced():
    state = run_agent("Revenue by region", DF, FakeLLM(plan_json(REGION), answer="Revenue was 987654321."))
    assert state["answer_source"] == "template" and "987654321" not in state["answer"]


def test_grounding_allows_rounding():
    results = [{"value": 1234.5678}]
    assert is_grounded("About 1,234.57 in total.", results)
    assert not is_grounded("About 1,300.", results)


def test_llm_client_handles_empty_content():
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: reply)))
    with pytest.raises(LLMError):
        GroqLLM("test", "openai/gpt-oss-20b", client=client).plan({})


def test_failed_tool_is_retried_once(monkeypatch):
    real, calls = agent.run_tool, []

    def flaky(df, tool, arguments):
        calls.append(tool)
        if len(calls) == 1:
            raise RuntimeError("temporary failure")
        return real(df, tool, arguments)

    monkeypatch.setattr(agent, "run_tool", flaky)
    state = run_agent("Revenue by region", DF, FakeLLM(plan_json(REGION), plan_json(REGION)))
    assert [t["validation"] for t in state["trace"]] == ["failed", "passed"]
    assert state["attempts"] == 2 and len(state["results"]) == 1


def test_empty_question():
    with pytest.raises(ValueError):
        run_agent("   ", DF)
