"""Tool tests on a tiny hand-checkable dataset. No API key needed."""
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from tools import ToolError, load_csv, run_tool

SAMPLE = Path(__file__).parents[1] / "data" / "sales.csv"


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "Region": ["West", "East", "West", "East", "East"],
        "Revenue": [100.0, 50.0, 300.0, None, 50.0],
        "Cost": [60.0, 30.0, 200.0, 10.0, 30.0],
    })


def test_profile(df):
    result = run_tool(df, "dataset_profiler", {})
    assert (result["total_rows"], result["total_columns"]) == (5, 3)
    assert result["numerical_columns"] == ["Revenue", "Cost"]
    assert result["categorical_columns"] == ["Region"]


def test_missing_and_duplicates(df):
    result = run_tool(df, "data_quality_analyzer", {})
    assert result["missing_counts"] == {"Revenue": 1}
    assert result["missing_percentages"] == {"Revenue": 20.0}
    assert result["duplicate_records"] == 1


def test_statistics_ignore_missing_values(df):
    result = run_tool(df, "statistical_analyzer", {"columns": ["Revenue", "Cost"]})
    revenue = result["statistics"]["Revenue"]
    assert (revenue["mean"], revenue["median"], revenue["min"], revenue["max"]) == (125, 75, 50, 300)
    assert revenue["std"] == pytest.approx(119.0238, abs=1e-3)
    assert result["correlations"][0]["r"] > 0.9
    assert "causation" in result["note"]


def test_group_sum(df):
    result = run_tool(df, "group_analyzer", {"group_by": "Region", "value": "Revenue"})
    assert result["highest"] == {"group": "West", "value": 400.0}
    assert result["lowest"] == {"group": "East", "value": 100.0}


def test_group_mean_and_count(df):
    mean = run_tool(df, "group_analyzer", {"group_by": "Region", "value": "Revenue", "agg": "mean"})
    count = run_tool(df, "group_analyzer", {"group_by": "Region", "agg": "count"})
    assert mean["highest"]["value"] == 200.0
    assert count["highest"] == {"group": "East", "value": 3.0}


@pytest.mark.parametrize("arguments", [
    {"chart_type": "bar", "x": "Region", "y": "Revenue", "agg": "sum"},
    {"chart_type": "line", "x": "Region", "y": "Cost"},
    {"chart_type": "scatter", "x": "Cost", "y": "Revenue"},
    {"chart_type": "histogram", "x": "Cost"},
])
def test_charts(df, arguments):
    result = run_tool(df, "chart_generator", arguments)
    assert result["figure"] is not None and result["points"] > 0


@pytest.mark.parametrize("tool,arguments", [
    ("group_analyzer", {"group_by": "Country", "value": "Revenue"}),
    ("group_analyzer", {"group_by": "Region", "value": "Region"}),
    ("chart_generator", {"chart_type": "histogram", "x": "Region"}),
    ("chart_generator", {"chart_type": "bar", "x": "Region", "agg": "sum"}),
    ("run_python", {}),
])
def test_invalid_calls_are_rejected(df, tool, arguments):
    with pytest.raises(ToolError):
        run_tool(df, tool, arguments)


def test_unexpected_argument_is_rejected(df):
    with pytest.raises(ValidationError):
        run_tool(df, "dataset_profiler", {"code": "import os"})


@pytest.mark.parametrize("data", [b"", b"a,b\n", b"\x00\x01binary", b'a,b\n"1,2\n'])
def test_bad_files(data):
    with pytest.raises(ToolError):
        load_csv(data)


def test_sample_dataset():
    df = load_csv(SAMPLE.read_bytes())
    assert df.shape == (300, 10)
    assert df.duplicated().sum() == 5
    assert df.isna().sum().sum() >= 10
