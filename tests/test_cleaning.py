"""Tests for the data cleaning feature. No API key needed."""
import json

import pandas as pd
import pytest
from pydantic import ValidationError

from agent import compact, fallback_plan, run_agent
from tools import run_tool


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "Region": [" West", "West", "East", None, "East"],
        "Revenue": [100.0, 100.0, 50.0, 70.0, None],
    })


def test_defaults_trim_then_deduplicate_without_touching_original(df):
    original = df.copy()
    result = run_tool(df, "data_cleaner", {})
    assert (result["cells_trimmed"], result["duplicates_removed"], result["rows_after"]) == (1, 1, 4)
    assert result["missing_after"] == 2
    pd.testing.assert_frame_equal(df, original)


def test_drop_rows(df):
    result = run_tool(df, "data_cleaner", {"missing": "drop_rows"})
    assert result["rows_dropped_for_missing"] == 2 and result["missing_after"] == 0


def test_fill(df):
    result = run_tool(df, "data_cleaner", {"missing": "fill"})
    assert result["cells_filled"] == {"Region": 1, "Revenue": 1}
    assert result["fill_values"] == {"Region": "East", "Revenue": "70.0"}


def test_invalid_option(df):
    with pytest.raises(ValidationError):
        run_tool(df, "data_cleaner", {"missing": "guess"})


@pytest.mark.parametrize("question,missing,duplicates", [
    ("Clean the data and remove duplicate records.", "keep", True),
    ("Remove rows with missing values", "drop_rows", False),
    ("Fill the missing values", "fill", False),
])
def test_fallback_cleaning(df, question, missing, duplicates):
    call = fallback_plan(question, df, {}).tool_calls[0]
    assert call.tool == "data_cleaner"
    assert call.arguments["missing"] == missing
    assert call.arguments["remove_duplicates"] is duplicates


@pytest.mark.parametrize("question", ["Remove outliers", "Don't remove duplicates", "Delete West"])
def test_unsupported_edits(df, question):
    assert not fallback_plan(question, df, {}).tool_calls


def test_quality_check_does_not_clean(df):
    plan = fallback_plan("Check for missing values and duplicate records.", df, {})
    assert [c.tool for c in plan.tool_calls] == ["data_quality_analyzer"]


def test_rows_are_never_sent_to_llm(df):
    state = run_agent("Fill the missing values", df)
    sent = compact(state["results"][0])
    assert "cleaned" not in sent["data"] and "fill_values" not in sent["data"]
    assert "West" not in json.dumps(sent)


def test_later_tools_use_cleaned_copy(df):
    class Fake:
        def plan(self, payload):
            return json.dumps({"tool_calls": [
                {"tool": "data_cleaner", "arguments": {}},
                {"tool": "group_analyzer", "arguments": {"group_by": "Region", "value": "Revenue"}},
            ]})

        def answer(self, question, results):
            return "Done."

    state = run_agent("Clean and compare revenue by region", df, Fake())
    assert state["results"][1]["data"]["highest"] == {"group": "West", "value": 100.0}
