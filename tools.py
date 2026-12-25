"""The analytical and cleaning tools and the registry that exposes them to the agent.

All numbers shown by the app are computed here with Pandas, never by the LLM.
"""
import io
import warnings
from collections.abc import Callable
from typing import Any

import pandas as pd
import plotly.express as px

from cleaning import clean_data
from schemas import ChartArgs, CleanArgs, GroupArgs, NoArgs, StatsArgs, StrictArgs

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_GROUPS = 50


class ToolError(ValueError):
    """Raised when a tool call or dataset is invalid. The message is user-safe."""


def load_csv(data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame, rejecting unusable files."""
    if not data.strip():
        raise ToolError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ToolError("The file is larger than the 5 MB limit.")
    if b"\x00" in data:
        raise ToolError("This does not look like a text CSV file.")
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ToolError("The file could not be parsed as CSV.") from exc
    if df.empty or len(df.columns) == 0:
        raise ToolError("The CSV has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ToolError("Column names must be unique.")
    return df


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    numeric = set(numeric_columns(df))
    return [c for c in df.columns if c not in numeric]


def _clean(value: Any) -> float | None:
    """Convert a NumPy number to a rounded float, or None if it is missing."""
    return None if pd.isna(value) else round(float(value), 4)


# ---------------------------------------------------------------- tools

def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    numeric, categorical = numeric_columns(df), categorical_columns(df)
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "column_names": list(df.columns),
        "data_types": {c: str(df[c].dtype) for c in df.columns},
        "numerical_columns": numeric,
        "categorical_columns": categorical,
        "summary": (
            f"{len(df)} rows and {len(df.columns)} columns: "
            f"{len(numeric)} numerical and {len(categorical)} categorical."
        ),
    }


def analyze_quality(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().sum()
    total_missing = int(missing.sum())
    duplicates = int(df.duplicated().sum())  # repeats after the first occurrence
    return {
        "total_missing_values": total_missing,
        "missing_counts": {c: int(n) for c, n in missing.items() if n},
        "missing_percentages": {
            c: round(float(n) / len(df) * 100, 2) for c, n in missing.items() if n
        },
        "duplicate_records": duplicates,
        "summary": (
            f"{total_missing} missing values and {duplicates} duplicate records "
            f"in {len(df)} rows."
        ),
    }


def analyze_statistics(df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
    cols = columns or numeric_columns(df)
    if not cols:
        raise ToolError("The dataset has no numerical columns.")
    # Pandas skips missing values in these calculations.
    stats = {
        c: {
            "mean": _clean(df[c].mean()),
            "median": _clean(df[c].median()),
            "min": _clean(df[c].min()),
            "max": _clean(df[c].max()),
            "std": _clean(df[c].std()),
        }
        for c in cols
    }
    pairs = []
    if len(cols) > 1:
        corr = df[cols].corr()  # pairwise-complete Pearson correlation
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                r = _clean(corr.loc[a, b])
                if r is not None:
                    pairs.append({"columns": [a, b], "r": r})
        pairs.sort(key=lambda p: abs(p["r"]), reverse=True)
    return {
        "statistics": stats,
        "correlations": pairs,
        "note": "Correlation does not imply causation.",
    }


def _aggregate(df: pd.DataFrame, group_by: str, value: str | None, agg: str) -> pd.Series:
    if agg == "count":
        return df.groupby(group_by).size()
    grouped = df.groupby(group_by)[value]
    # min_count=1 keeps a group with only missing values as NaN instead of 0.
    result = grouped.sum(min_count=1) if agg == "sum" else grouped.mean()
    return result.dropna()


def analyze_groups(
    df: pd.DataFrame, group_by: str, value: str | None = None, agg: str = "sum"
) -> dict[str, Any]:
    series = _aggregate(df, group_by, value, agg).sort_values(ascending=False, kind="stable")
    if series.empty:
        raise ToolError("There is no data to group.")
    rows = [{"group": str(k), "value": _clean(v)} for k, v in series.items()]
    return {
        "group_by": group_by,
        "value": value if agg != "count" else None,
        "agg": agg,
        "group_count": len(rows),
        "highest": rows[0],
        "lowest": rows[-1],
        "results": rows[:MAX_GROUPS],
        "excluded_rows_missing_group": int(df[group_by].isna().sum()),
        "duplicate_rows_included": int(df.duplicated().sum()),
        # Near-unique grouping columns (IDs) would expose individual records.
        "identifier_like": len(df) > 20 and len(rows) > 0.5 * len(df),
    }


def generate_chart(
    df: pd.DataFrame, chart_type: str, x: str, y: str | None = None, agg: str | None = None
) -> dict[str, Any]:
    preview: list[dict[str, Any]] = []
    if chart_type == "histogram":
        figure = px.histogram(df, x=x, title=f"Distribution of {x}")
        points = int(df[x].notna().sum())
    elif chart_type == "scatter":
        data = df[list(dict.fromkeys([x, y]))].dropna()
        figure = px.scatter(data, x=x, y=y, title=f"{y} vs {x}")
        points = len(data)
    else:  # bar and line charts are always aggregated
        agg = agg or ("count" if y is None else "sum")
        label = "count" if agg == "count" else y
        series = _aggregate(df, x, y, agg)
        data = series.rename("value").reset_index()
        data.columns = [x, label if label != x else f"{label} ({agg})"]
        label = data.columns[1]
        if chart_type == "bar":
            data = data.sort_values(label, ascending=False).head(MAX_GROUPS)
            figure = px.bar(data, x=x, y=label, title=f"{agg.title()} of {label} by {x}")
        else:
            with warnings.catch_warnings():  # pandas warns when guessing formats
                warnings.simplefilter("ignore")
                dates = pd.to_datetime(data[x], errors="coerce") if x not in numeric_columns(df) else None
            if dates is not None and dates.notna().all():
                data[x] = dates
            data = data.sort_values(x)
            figure = px.line(data, x=x, y=label, title=f"{agg.title()} of {label} by {x}")
        points = len(data)
        preview = [
            {"x": str(a), "value": _clean(b)} for a, b in data.head(10).itertuples(index=False)
        ]
    if points == 0:
        raise ToolError("There is no data to plot.")
    return {
        "chart_type": chart_type, "x": x, "y": y, "agg": agg,
        "points": points, "preview": preview,
        "identifier_like": len(df) > 20 and len(preview) > 0 and df[x].nunique() > 0.5 * len(df),
        "figure": figure,
    }


# ------------------------------------------------------------- registry

# Approved tool name -> (function, argument schema). Nothing else can be executed.
TOOL_REGISTRY: dict[str, tuple[Callable[..., dict[str, Any]], type[StrictArgs]]] = {
    "dataset_profiler": (profile_dataset, NoArgs),
    "data_quality_analyzer": (analyze_quality, NoArgs),
    "statistical_analyzer": (analyze_statistics, StatsArgs),
    "group_analyzer": (analyze_groups, GroupArgs),
    "chart_generator": (generate_chart, ChartArgs),
    "data_cleaner": (clean_data, CleanArgs),
}


def validate_call(df: pd.DataFrame, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Check tool name, argument types and columns before anything runs."""
    if tool not in TOOL_REGISTRY:
        raise ToolError(f"Unknown tool: {tool}")
    args = TOOL_REGISTRY[tool][1].model_validate(arguments).model_dump()
    numeric = numeric_columns(df)

    def require(column: str | None, must_be_numeric: bool = False) -> None:
        if column not in df.columns:
            raise ToolError(f"Column not found: {column}")
        if must_be_numeric and column not in numeric:
            raise ToolError(f"Column '{column}' must be numerical.")

    if tool == "statistical_analyzer":
        for column in args["columns"] or []:
            require(column, must_be_numeric=True)
    elif tool == "group_analyzer":
        require(args["group_by"])
        if args["agg"] != "count":
            require(args["value"], must_be_numeric=True)
            if args["value"] == args["group_by"]:
                raise ToolError("Grouping and value columns must differ.")
    elif tool == "chart_generator":
        kind = args["chart_type"]
        require(args["x"], must_be_numeric=kind in ("histogram", "scatter"))
        if kind == "scatter":
            require(args["y"], must_be_numeric=True)
        elif kind in ("bar", "line") and args["agg"] != "count" and args["y"] is not None:
            require(args["y"], must_be_numeric=True)
            if args["x"] == args["y"]:
                raise ToolError("X and Y columns must differ.")
        elif kind in ("bar", "line") and args["agg"] in ("sum", "mean"):
            raise ToolError("A y column is required for sum or mean.")
    return args


def run_tool(df: pd.DataFrame, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = validate_call(df, tool, arguments)
    return TOOL_REGISTRY[tool][0](df, **args)
