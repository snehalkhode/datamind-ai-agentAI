"""Basic, predictable data cleaning. Always returns a new copy of the data."""
from typing import Any

import pandas as pd


def clean_data(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    missing: str = "keep",
    trim_whitespace: bool = True,
) -> dict[str, Any]:
    """Trim text, drop duplicates, then handle missing values (in that order).

    missing: "keep" leaves them, "drop_rows" removes affected rows,
    "fill" uses the median (numbers) or most frequent value (other columns).
    """
    cleaned = df.copy()
    trimmed = removed = dropped = 0
    filled: dict[str, int] = {}
    fill_values: dict[str, str] = {}

    if trim_whitespace:
        for column in cleaned.columns:
            old = cleaned[column]
            if pd.api.types.is_numeric_dtype(old):
                continue
            new = old.map(lambda v: (v.strip() or None) if isinstance(v, str) else v)
            changed = int(((old != new) & old.notna()).sum())
            if changed:
                cleaned[column] = new
                trimmed += changed

    if remove_duplicates:
        removed = int(cleaned.duplicated().sum())
        cleaned = cleaned.drop_duplicates()

    if missing == "drop_rows":
        before = len(cleaned)
        cleaned = cleaned.dropna()
        dropped = before - len(cleaned)
    elif missing == "fill":
        for column in cleaned.columns:
            count = int(cleaned[column].isna().sum())
            present = cleaned[column].dropna()
            if not count or present.empty:  # nothing to fill, or nothing to learn from
                continue
            numeric = pd.api.types.is_numeric_dtype(present) and not pd.api.types.is_bool_dtype(present)
            value = present.median() if numeric else present.mode().iloc[0]
            cleaned[column] = cleaned[column].fillna(value)
            filled[column] = count
            fill_values[column] = str(value)

    cleaned = cleaned.reset_index(drop=True)
    return {
        "rows_before": len(df),
        "rows_after": len(cleaned),
        "duplicates_removed": removed,
        "rows_dropped_for_missing": dropped,
        "cells_trimmed": trimmed,
        "cells_filled": filled,
        "fill_values": fill_values,
        "missing_before": int(df.isna().sum().sum()),
        "missing_after": int(cleaned.isna().sum().sum()),
        "cleaned": cleaned,
    }
