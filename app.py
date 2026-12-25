"""Streamlit frontend and session management."""
import hashlib
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import run_agent
from llm import build_llm
from tools import ToolError, analyze_quality, categorical_columns, load_csv, numeric_columns

ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "sales.csv"
SAMPLE_QUESTIONS = [
    "Summarise this dataset.",
    "Check for missing values and duplicate records.",
    "Which product generates the highest revenue?",
    "Compare total revenue across regions.",
    "Generate a bar chart showing revenue by product.",
    "Find correlations between numerical columns.",
    "Identify the lowest performing region and generate a chart.",
    "Analyse data quality and summarise sales performance.",
    "Show me a chart for the previous analysis.",
    "Clean the data and remove duplicate records.",
    "Summarise the dataset, check data quality and find the highest revenue region.",
]

load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("datamind")


def reset_chat() -> None:
    st.session_state.update(turns=[], history=[], context={})


def set_dataset(data: bytes, name: str) -> None:
    """Load a dataset. Unchanged content keeps memory and any applied cleaning."""
    digest = hashlib.sha256(data).hexdigest()
    if digest == st.session_state.get("digest"):
        return
    df = load_csv(data)
    reset_chat()
    st.session_state.update(df=df, original_df=df, name=name, digest=digest, cleaned=False)
    st.session_state.version = st.session_state.get("version", 0) + 1


def use_data(df: pd.DataFrame, cleaned: bool) -> None:
    """Switch the working data; `version` expires older Apply buttons."""
    st.session_state.update(df=df, cleaned=cleaned, version=st.session_state.version + 1)


def safe_markdown(text: str) -> str:
    """Stop '$' rendering as maths and block remote images from untrusted text."""
    return text.replace("$", "\\$").replace("![", "[")


def show_results(turn: dict, index: int) -> None:
    for number, item in enumerate(turn["results"]):
        data = item["data"]
        if item["tool"] == "chart_generator":
            st.plotly_chart(data["figure"], key=f"chart-{index}-{number}")
        elif item["tool"] == "data_cleaner":
            cleaned = data["cleaned"]
            st.dataframe(cleaned.head(20), hide_index=True)
            if data["fill_values"]:
                st.caption("Filled with:")
                st.json(data["fill_values"])
            st.download_button(
                "Download cleaned CSV", cleaned.to_csv(index=False), "cleaned_data.csv",
                "text/csv", key=f"download-{index}-{number}",
            )
            if turn.get("version") == st.session_state.version and st.button(
                "Apply cleaned data", key=f"apply-{index}-{number}"
            ):
                use_data(cleaned, cleaned=True)
                st.rerun()
        elif item["tool"] == "group_analyzer":
            st.dataframe(pd.DataFrame(data["results"]), hide_index=True)
        elif item["tool"] == "statistical_analyzer":
            st.dataframe(pd.DataFrame(data["statistics"]).T)
            if data["correlations"]:
                st.dataframe(pd.DataFrame(
                    [{"pair": " / ".join(p["columns"]), "r": p["r"]} for p in data["correlations"]]
                ), hide_index=True)
                st.caption(data["note"])


def show_activity(turn: dict, expanded: bool) -> None:
    source = "LLM" if turn["source"] == "llm" else "Deterministic fallback"
    retry = "Retried once" if turn["attempts"] > 1 else "No retry"
    with st.expander(f"Agent activity: {source}, {len(turn['trace'])} tool call(s)", expanded=expanded):
        st.markdown(
            f"**Decision source:** {source}  \n**Retry status:** {retry}  \n"
            f"**Answer written by:** {'LLM' if turn['answer_source'] == 'llm' else 'Template (no LLM)'}"
        )
        if turn["rationale"]:
            st.markdown(safe_markdown(f"**Rationale:** {turn['rationale']}"))
        for step, entry in enumerate(turn["trace"], 1):
            st.markdown(
                f"**{step}. `{entry['tool']}`**: execution {entry['status']}, "
                f"validation {entry['validation']}, {entry['duration_ms']} ms"
            )
            st.json(entry["parameters"])
            if entry["reason"]:
                st.caption(safe_markdown(entry["reason"]))


def ask(question: str, llm) -> None:
    try:
        state = run_agent(
            question, st.session_state.df, llm, st.session_state.history, st.session_state.context
        )
    except Exception:
        logger.exception("Agent run failed")
        st.error("Something went wrong while answering. Please try rephrasing.")
        return
    st.session_state.history = state["history"]
    st.session_state.context = state["context"]
    st.session_state.turns.append({
        "question": state["question"], "answer": state["answer"], "results": state["results"],
        "trace": state["trace"], "source": state["source"], "attempts": state["attempts"],
        "answer_source": state["answer_source"], "notices": state["notices"],
        "rationale": state["plan"].rationale, "version": st.session_state.version,
    })


def main() -> None:
    st.set_page_config(page_title="DataMind", page_icon="📊", layout="wide")
    st.session_state.setdefault("upload_key", 0)
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("context", {})
    if "df" not in st.session_state:
        set_dataset(SAMPLE_PATH.read_bytes(), "Sample retail sales")
    llm = build_llm()

    with st.sidebar:
        uploaded = st.file_uploader("Upload a CSV", type="csv", key=f"upload-{st.session_state.upload_key}")
        if uploaded is not None:
            try:
                set_dataset(uploaded.getvalue(), uploaded.name)
            except ToolError as exc:
                st.error(f"{exc} The previous dataset is still loaded.")
        if st.button("Load sample dataset"):
            set_dataset(SAMPLE_PATH.read_bytes(), "Sample retail sales")
            use_data(st.session_state.original_df, cleaned=False)
            st.session_state.upload_key += 1  # empties the uploader
            st.rerun()
        df = st.session_state.df
        st.subheader("Dataset")
        st.text(st.session_state.name)
        if st.session_state.cleaned:
            st.caption("Cleaned version in use.")
            if st.button("Restore original data"):
                use_data(st.session_state.original_df, cleaned=False)
                st.rerun()
        st.caption(
            f"{len(numeric_columns(df))} numerical, {len(categorical_columns(df))} categorical columns"
        )
        st.subheader("LLM status")
        if llm:
            st.success(f"Key configured. Model: {llm.model}")
        else:
            st.warning("No API key. Using labelled fallback routing.")
        if st.button("Clear conversation"):
            reset_chat()

    st.title("DataMind – AI Data Analyst Agent")
    st.caption("An autonomous, tool-using AI agent for intelligent data analysis.")
    st.info(
        "Privacy: your question, column names and types, and limited aggregated results "
        "(including group labels and min/max values) are processed by Groq's external API. "
        "The full dataset is never sent."
    )

    quality = analyze_quality(df)
    cards = st.columns(4)
    cards[0].metric("Total records", f"{len(df):,}")
    cards[1].metric("Total columns", len(df.columns))
    cards[2].metric("Missing values", quality["total_missing_values"])
    cards[3].metric("Duplicate records", quality["duplicate_records"])
    with st.expander("Dataset preview", expanded=not st.session_state.turns):
        st.dataframe(df.head(20), hide_index=True)

    st.header("AI Analyst")
    pending = None
    with st.expander("Suggested questions", expanded=not st.session_state.turns):
        columns = st.columns(2)
        for i, question in enumerate(SAMPLE_QUESTIONS):
            if columns[i % 2].button(question, key=f"sample-{i}"):
                pending = question
    pending = st.chat_input("Ask about your data", max_chars=500) or pending
    if pending:
        with st.spinner("Agent is working..."):
            ask(pending, llm)

    for index, turn in enumerate(st.session_state.turns):
        with st.chat_message("user"):
            st.markdown(safe_markdown(turn["question"]))
        with st.chat_message("assistant"):
            if turn["source"] == "fallback":
                st.warning("Fallback response: tools were chosen by keyword rules, not the LLM.")
            for notice in turn["notices"]:
                st.caption(safe_markdown(notice))
            st.markdown(safe_markdown(turn["answer"]))
            show_results(turn, index)
            show_activity(turn, expanded=index == len(st.session_state.turns) - 1)


if __name__ == "__main__":
    main()
