"""Pydantic models: the contract between the LLM and the tools."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_TOOL_CALLS = 3

ToolName = Literal[
    "dataset_profiler",
    "data_quality_analyzer",
    "statistical_analyzer",
    "group_analyzer",
    "chart_generator",
    "data_cleaner",
]


class StrictArgs(BaseModel):
    """Base class that rejects arguments a tool does not declare."""

    model_config = ConfigDict(extra="forbid")


class NoArgs(StrictArgs):
    pass


class StatsArgs(StrictArgs):
    columns: list[str] | None = None


class GroupArgs(StrictArgs):
    group_by: str
    value: str | None = None  # not needed when agg == "count"
    agg: Literal["sum", "mean", "count"] = "sum"


class ChartArgs(StrictArgs):
    chart_type: Literal["bar", "line", "scatter", "histogram"]
    x: str
    y: str | None = None
    agg: Literal["sum", "mean", "count"] | None = None


class CleanArgs(StrictArgs):
    remove_duplicates: bool = True
    missing: Literal["keep", "drop_rows", "fill"] = "keep"
    trim_whitespace: bool = True


class ToolCall(BaseModel):
    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class Plan(BaseModel):
    """Structured output expected from the planner."""

    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=MAX_TOOL_CALLS)
    rationale: str = ""
    unsupported_reason: str | None = None
