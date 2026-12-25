"""LangGraph workflow: plan -> execute -> validate -> (retry) -> respond -> remember."""
import json
import logging
import re
import time
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from llm import LLMError
from schemas import MAX_TOOL_CALLS, Plan, ToolCall
from tools import ToolError, categorical_columns, numeric_columns, run_tool, validate_call

logger = logging.getLogger(__name__)

MAX_HISTORY = 3
MAX_QUESTION_CHARS = 500


class AgentState(TypedDict, total=False):
    """Data passed between graph nodes."""

    question: str
    df: pd.DataFrame
    llm: Any  # GroqLLM, a test double, or None
    history: list[dict[str, Any]]
    context: dict[str, Any]  # last analysis, used for follow-ups
    plan: Plan
    source: str  # "llm" or "fallback"
    attempts: int
    error: str | None
    notices: list[str]
    results: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    executed: int
    answer: str
    answer_source: str  # "llm" or "template"


# ------------------------------------------------- deterministic fallback

UNSUPPORTED_WORDS = (
    "predict", "forecast", "anomal", "outlier", "clean", "delete", "remove",
    "merge", "join", "monthly", "weekly", "quarterly", "yearly", "why ",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
)


def _mentions(question: str, column: str) -> bool:
    name = column.lower().replace("_", " ")
    forms = {name, name + "s"}
    if name.endswith("y"):
        forms.add(name[:-1] + "ies")
    return any(re.search(rf"\b{re.escape(f)}\b", question) for f in forms)


def _has(question: str, *words: str) -> bool:
    return any(re.search(rf"\b{w}", question) for w in words)


_CLEANING = re.compile(
    r"\bclean(ing)?\b|\bdedup|\btrim\b|\b(remove|drop|delete)\b.*\b(duplicate|missing|null|blank)"
    r"|\b(fill|impute)\b.*\b(missing|null|blank)"
)


def cleaning_plan(q: str) -> Plan:
    """Fallback arguments for a cleaning request."""
    if _has(q, "not\\b", "don't", "without"):
        return Plan(unsupported_reason="Please say only what should be cleaned.")
    general = bool(re.search(r"\bclean", q))
    if re.search(r"\b(fill|impute)\b", q):
        missing = "fill"
    elif re.search(r"\b(remove|drop|delete)\b.*\b(missing|null|blank)", q):
        missing = "drop_rows"
    else:
        missing = "keep"
    arguments = {
        "remove_duplicates": general or "dup" in q,
        "missing": missing,
        "trim_whitespace": general or "trim" in q,
    }
    call = ToolCall(tool="data_cleaner", arguments=arguments, reason="Keyword match")
    return Plan(tool_calls=[call], rationale="Deterministic cleaning request.")


def fallback_plan(question: str, df: pd.DataFrame, context: dict[str, Any]) -> Plan:
    """Keyword routing for straightforward queries. No LLM involved."""
    q = " ".join(question.lower().replace("_", " ").split())
    numeric, categorical = numeric_columns(df), categorical_columns(df)

    def unsupported(reason: str) -> Plan:
        return Plan(unsupported_reason=reason)

    cleaning = bool(_CLEANING.search(q))
    blocked = [w for w in UNSUPPORTED_WORDS if not (cleaning and w in ("clean", "delete", "remove"))]
    if any(word in q for word in blocked) or re.search(r"\b(19|20)\d\d\b", q):
        return unsupported("This needs filtering, forecasting or another analysis the tools do not provide.")
    # A category value in the question (e.g. "in West") implies filtering.
    for column in categorical:
        values = df[column].dropna().astype(str).unique()
        if len(values) <= MAX_HISTORY * 10 and any(
            len(v) > 2 and re.search(rf"\b{re.escape(v.lower())}\b", q) for v in values
        ):
            return unsupported(f"Filtering to a specific {column} value is not supported.")

    if cleaning:
        return cleaning_plan(q)

    calls: list[ToolCall] = []

    def add(tool: str, **arguments: Any) -> None:
        calls.append(ToolCall(tool=tool, arguments=arguments, reason="Keyword match"))

    nums = [c for c in numeric if _mentions(q, c)]
    cats = [c for c in categorical if _mentions(q, c)]
    wants_chart = _has(q, "chart", "plot", "graph", "histogram", "scatter", "visuali", "distribution", "trend")

    # Follow-up: "show me a chart for that"
    if wants_chart and not cats and not nums and _has(q, "that", "previous", "this analysis", "those", "it\\b"):
        if not context.get("group_by"):
            return unsupported("There is no earlier grouped analysis to chart. Name the columns instead.")
        add("chart_generator", chart_type="bar", x=context["group_by"],
            y=context.get("value"), agg=context.get("agg", "sum"))
        return Plan(tool_calls=calls, rationale="Charted the previous grouped analysis.")

    # "summarise sales performance" asks for analysis, not a dataset profile.
    if _has(q, "summar", "overview", "profile", "describe") and (
        _has(q, "dataset", "data set") or not _has(q, "sales", "revenue", "performance")
    ):
        add("dataset_profiler")
    if _has(q, "missing", "duplicate", "quality", "null"):
        add("data_quality_analyzer")
    if _has(q, "correlat", "statistic", "median", "standard deviation", "std\\b"):
        add("statistical_analyzer", columns=nums or None)

    # Pick the value column: one the user named, else a revenue-like default.
    default = next((c for c in numeric if c.lower() in ("revenue", "sales", "amount")), None)
    value = nums[0] if nums else default
    group = cats[0] if cats else None
    if not group and _has(q, "performance", "performing"):
        group = next((c for c in categorical if c.lower() in ("region", "category", "product")), None)
    agg = "mean" if _has(q, "average", "mean\\b") else "count" if _has(q, "count", "how many", "number of") else "sum"
    ranking = _has(q, "highest", "lowest", "top\\b", "best", "worst", "most", "least",
                   "compare", "total", "average", "by\\b", "across", "per\\b", "performance", "performing")
    if _has(q, "missing", "duplicate") and not _has(q, "sales", "revenue", "performance"):
        ranking = False

    if wants_chart and _has(q, "scatter", "vs\\b", "versus") and len(nums) >= 2:
        add("chart_generator", chart_type="scatter", x=nums[0], y=nums[1])
    elif wants_chart and _has(q, "histogram", "distribution") and nums:
        add("chart_generator", chart_type="histogram", x=nums[0])
    elif wants_chart and _has(q, "line", "trend", "over time"):
        date = next((c for c in df.columns if "date" in c.lower()), None)
        if date and value:
            add("chart_generator", chart_type="line", x=date, y=value, agg="sum")
    elif group and (value or agg == "count") and (ranking or wants_chart):
        if ranking:
            add("group_analyzer", group_by=group, value=value, agg=agg)
        if wants_chart:
            add("chart_generator", chart_type="bar", x=group, y=value, agg=agg)

    if not calls:
        return unsupported("Fallback routing could not match this question. Try naming a column and an analysis.")
    return Plan(tool_calls=calls[:MAX_TOOL_CALLS], rationale="Deterministic keyword routing.")


# ------------------------------------------------------------ grounding

_NUMBER = re.compile(r"(?<![A-Za-z_\d.])\d[\d,]*(?:\.\d+)?")


def is_grounded(answer: str, results: list[dict[str, Any]]) -> bool:
    """True if every number in the answer appears (allowing rounding) in the results.

    This checks that numbers exist, not that each is attached to the right label.
    """
    allowed = [float(n.replace(",", "")) for n in _NUMBER.findall(json.dumps(results, default=str))]
    text = re.sub(r"(?m)^\s*\d+[.)]\s", "", answer)  # ignore list numbering
    for token in _NUMBER.findall(text):
        token = token.rstrip(",")
        decimals = len(token.partition(".")[2])
        number = float(token.replace(",", ""))
        if not any(abs(number - a) <= 0.5 * 10 ** -decimals + 1e-9 for a in allowed):
            return False
    return True


def compact(result: dict[str, Any]) -> dict[str, Any]:
    """Reduce a tool result to what may be sent to the external LLM."""
    data = {k: v for k, v in result["data"].items() if k not in ("figure", "cleaned", "fill_values")}
    if data.get("identifier_like"):
        for key in ("results", "highest", "lowest", "preview"):
            data.pop(key, None)
    elif "results" in data:
        data["results"] = data["results"][:10]
    return {"tool": result["tool"], "data": data}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.2f}".removesuffix(".00")


def template_answer(results: list[dict[str, Any]]) -> str:
    """Build an answer directly from tool output, with no LLM."""
    lines = []
    for item in results:
        tool, d = item["tool"], item["data"]
        if tool == "dataset_profiler":
            lines.append(f"{d['summary']} Columns: {', '.join(d['column_names'])}.")
        elif tool == "data_quality_analyzer":
            detail = ", ".join(
                f"{c}: {n} ({d['missing_percentages'][c]}%)" for c, n in d["missing_counts"].items()
            )
            lines.append(d["summary"] + (f" Missing by column: {detail}." if detail else ""))
        elif tool == "statistical_analyzer":
            top = ", ".join(f"{p['columns'][0]}/{p['columns'][1]} r={p['r']:.2f}" for p in d["correlations"][:3])
            lines.append(f"Statistics calculated for {len(d['statistics'])} numerical columns (table below).")
            if top:
                lines.append(f"Strongest correlations: {top}. {d['note']}")
        elif tool == "group_analyzer":
            label = "record count" if d["agg"] == "count" else f"{d['agg']} of {d['value']}"
            lines.append(
                f"By {d['group_by']}, {d['highest']['group']} has the highest {label} "
                f"({_fmt(d['highest']['value'])}) and {d['lowest']['group']} the lowest "
                f"({_fmt(d['lowest']['value'])})."
            )
            if d["excluded_rows_missing_group"]:
                lines.append(f"{d['excluded_rows_missing_group']} rows with no {d['group_by']} are excluded.")
            if d["duplicate_rows_included"]:
                lines.append(f"Totals include {d['duplicate_rows_included']} duplicate rows.")
        elif tool == "data_cleaner":
            lines.append(
                f"Prepared a cleaned copy: {d['rows_before']} rows to {d['rows_after']}. "
                f"Duplicates removed: {d['duplicates_removed']}. Rows dropped for missing values: "
                f"{d['rows_dropped_for_missing']}. Cells filled: {sum(d['cells_filled'].values())}. "
                f"Cells trimmed: {d['cells_trimmed']}. Missing values: {d['missing_before']} to "
                f"{d['missing_after']}. Your data is unchanged until you press Apply."
            )
        elif tool == "chart_generator":
            columns = d["x"] if d["y"] is None else f"{d['y']} by {d['x']}"
            lines.append(f"Created a {d['chart_type']} chart of {columns}.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------- nodes

def plan_node(state: AgentState) -> dict[str, Any]:
    df, llm = state["df"], state.get("llm")
    attempts = state["attempts"] + 1
    notices = list(state["notices"])

    if llm is not None:
        payload = {
            "question": state["question"],
            "columns": {str(c)[:60]: str(df[c].dtype) for c in df.columns},
            "rows": len(df),
            "recent_history": state["history"][-MAX_HISTORY:],
            "previous_analysis": state["context"],
        }
        if state.get("error"):
            payload["previous_error"] = state["error"][:300]
        try:
            plan = Plan.model_validate_json(llm.plan(payload))
            # Validate every call before executing any of them.
            for call in plan.tool_calls:
                validate_call(df, call.tool, call.arguments)
            if not plan.tool_calls and not plan.unsupported_reason:
                raise ToolError("The plan contained no tool calls.")
            return {"plan": plan, "source": "llm", "attempts": attempts, "error": None}
        except (ValidationError, ToolError) as exc:
            error, retryable = f"Invalid plan: {str(exc)[:300]}", True
        except LLMError as exc:
            error, retryable = exc.user_message, exc.retryable
        logger.warning("Planning attempt %s failed: %s", attempts, error)
        if retryable and attempts < 2:
            return {"plan": Plan(), "source": "llm", "attempts": attempts, "error": error}
        notices.append(error)
    else:
        notices.append("No Groq API key is configured.")

    plan = fallback_plan(state["question"], df, state["context"])
    return {"plan": plan, "source": "fallback", "attempts": attempts, "error": None, "notices": notices}


def execute_node(state: AgentState) -> dict[str, Any]:
    """Run the planned tools, never exceeding MAX_TOOL_CALLS per question."""
    results = list(state["results"])
    trace = list(state["trace"])
    executed, error = state["executed"], None
    done = {(r["tool"], json.dumps(r["arguments"], sort_keys=True)) for r in results}

    for call in state["plan"].tool_calls:
        if (call.tool, json.dumps(call.arguments, sort_keys=True)) in done:
            continue  # already succeeded before a retry
        if executed >= MAX_TOOL_CALLS:
            break
        executed += 1
        entry = {
            "tool": call.tool, "parameters": call.arguments, "reason": call.reason,
            "attempt": state["attempts"], "source": state["source"],
        }
        start = time.perf_counter()
        # Tools listed after a cleaning step analyse the cleaned copy.
        working = next(
            (r["data"]["cleaned"] for r in reversed(results) if r["tool"] == "data_cleaner"), state["df"]
        )
        try:
            data = run_tool(working, call.tool, call.arguments)
            results.append({"tool": call.tool, "arguments": call.arguments, "data": data})
            entry["status"] = "success"
        except Exception as exc:  # one bad tool must not crash the app
            logger.exception("Tool %s failed", call.tool)
            error = f"{call.tool}: {exc}"[:300]
            entry["status"] = "failed"
        entry["duration_ms"] = round((time.perf_counter() - start) * 1000, 1)
        entry["validation"] = "pending"
        trace.append(entry)
    return {"results": results, "trace": trace, "executed": executed, "error": error}


def is_usable(result: dict[str, Any]) -> bool:
    """A tool can run without raising and still return nothing meaningful."""
    data = result["data"]
    if result["tool"] == "statistical_analyzer":
        return any(s["mean"] is not None for s in data["statistics"].values())
    if result["tool"] == "group_analyzer":
        return data["highest"]["value"] is not None
    if result["tool"] == "chart_generator":
        return data["points"] > 0 and data["figure"] is not None
    return bool(data)


def validate_node(state: AgentState) -> dict[str, Any]:
    """Check that each successful tool returned something usable."""
    valid, rejected = [], set()
    for result in state["results"]:
        if is_usable(result):
            valid.append(result)
        else:
            rejected.add(result["tool"])
    trace = []
    for entry in state["trace"]:
        if entry["validation"] == "pending":
            passed = entry["status"] == "success" and entry["tool"] not in rejected
            entry = {**entry, "validation": "passed" if passed else "failed"}
        trace.append(entry)
    error = state.get("error")
    if rejected:
        error = f"Unusable result from: {', '.join(sorted(rejected))}"
    return {"results": valid, "trace": trace, "error": error}


def respond_node(state: AgentState) -> dict[str, Any]:
    plan, results = state["plan"], state["results"]
    notices = list(state["notices"])
    if not results:
        reason = plan.unsupported_reason or state.get("error") or "No tool produced a result."
        return {"answer": f"I can't answer that with the available tools. {reason}",
                "answer_source": "template", "notices": notices}

    # Only call the LLM again if it worked for planning.
    if state["source"] == "llm" and state.get("llm") is not None:
        try:
            sent = [compact(r) for r in results]
            answer = state["llm"].answer(state["question"], sent)
            if is_grounded(answer, sent):
                return {"answer": answer, "answer_source": "llm", "notices": notices}
            notices.append("The LLM answer contained a number not found in the tool results, so it was replaced.")
        except LLMError as exc:
            notices.append(exc.user_message)
    answer = template_answer(results)
    if state.get("error"):
        answer += f"\n\nPart of the request failed: {state['error']}"
    return {"answer": answer, "answer_source": "template", "notices": notices}


def memory_node(state: AgentState) -> dict[str, Any]:
    """Keep a short history and the last grouping for follow-up questions."""
    context = dict(state["context"])
    for r in state["results"]:
        args, data = r["arguments"], r["data"]
        if r["tool"] == "group_analyzer":
            context = {"group_by": args["group_by"], "value": data["value"], "agg": data["agg"]}
        elif r["tool"] == "chart_generator" and data["chart_type"] in ("bar", "line"):
            context = {"group_by": data["x"], "value": data["y"], "agg": data["agg"]}
    # Questions and tool names only: no dataset values are replayed to the LLM.
    turn = {"question": state["question"], "tools": [r["tool"] for r in state["results"]]}
    return {"context": context, "history": (state["history"] + [turn])[-MAX_HISTORY:]}


# ---------------------------------------------------------------- graph

def route_after_plan(state: AgentState) -> str:
    if state.get("error"):
        return "plan"  # invalid LLM plan: retry once
    return "execute" if state["plan"].tool_calls else "respond"


def route_after_validation(state: AgentState) -> str:
    can_retry = (
        state.get("error") and state["source"] == "llm"
        and state["attempts"] < 2 and state["executed"] < MAX_TOOL_CALLS
    )
    return "plan" if can_retry else "respond"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_node("validate", validate_node)
    graph.add_node("respond", respond_node)
    graph.add_node("memory", memory_node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan, ["plan", "execute", "respond"])
    graph.add_edge("execute", "validate")
    graph.add_conditional_edges("validate", route_after_validation, ["plan", "respond"])
    graph.add_edge("respond", "memory")
    graph.add_edge("memory", END)
    return graph.compile()


GRAPH = build_graph()


def run_agent(
    question: str,
    df: pd.DataFrame,
    llm: Any = None,
    history: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
) -> AgentState:
    """Answer one question and return the final agent state."""
    question = question.strip()[:MAX_QUESTION_CHARS]
    if not question:
        raise ValueError("Please enter a question.")
    return GRAPH.invoke({
        "question": question, "df": df, "llm": llm,
        "history": history or [], "context": context or {},
        "attempts": 0, "executed": 0, "error": None,
        "notices": [], "results": [], "trace": [],
    })
