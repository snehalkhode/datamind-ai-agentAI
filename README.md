# DataMind – AI Data Analyst Agent

An autonomous, tool-using AI agent for intelligent data analysis.

## Problem statement
Answering simple questions about a CSV usually needs spreadsheet or Pandas skills. A plain chatbot can answer in natural language but may invent numbers.

## Objective
Let an LLM decide **which** analysis to run, while Pandas computes **every** number.

## Features
- LLM tool selection with structured JSON, validated by Pydantic
- Five tools: profiler, data quality, statistics, group analysis, charts
- Up to three tool calls per question, with one retry
- Follow-up questions ("Show me a chart for that")
- Visible agent activity: tools, parameters, rationale, status, timing, decision source
- Labelled keyword fallback when Groq is unavailable
- Number grounding check on LLM answers

## Technology stack
Python 3.11, Streamlit, Groq, LangGraph, Pandas, Plotly, Pydantic, Pytest, python-dotenv.

## Architecture

```mermaid
flowchart TD
    U[User query] --> P[Plan: LLM selects tools]
    P -->|invalid plan, first attempt| P
    P -->|API failure or second bad plan| F[Keyword fallback]
    F --> E
    P -->|valid plan| E[Execute registered tools]
    P -->|unsupported| R
    E --> V[Validate results]
    V -->|failure, budget left| P
    V --> R[Respond and check grounding]
    R --> M[Update conversation memory]
```

The fallback is a function called inside the `plan` node, shown separately for clarity.

## Agent workflow
1. **Plan:** the LLM receives the question, column names and types, and recent context.
2. **Validate the plan:** tool name, arguments and columns are checked before anything runs.
3. **Execute:** tools come only from `TOOL_REGISTRY`. No generated code is ever run.
4. **Validate results:** empty or unusable output counts as a failure.
5. **Retry:** planning is repeated once, with the error as feedback.
6. **Respond:** the LLM writes from tool results. If it uses a number that is not in them, a template answer replaces it.
7. **Remember:** recent questions and the last grouping are kept in Streamlit session state.

A normal question uses two Groq calls (plan and answer). A retry adds one.

## Project structure
```
datamind-ai/
├── app.py            Streamlit UI and session state
├── agent.py          LangGraph workflow, fallback, grounding
├── tools.py          Five tools, registry, CSV loading
├── llm.py            Groq client, prompts, errors
├── schemas.py        Pydantic models
├── requirements.txt
├── data/             sales.csv and its generator
├── tests/            test_tools.py, test_agent.py
└── docs/             interview_guide.md
```

## Local installation (macOS, Apple Silicon)

Unzip, then open the folder in VS Code (**File > Open Folder**) and use **Terminal > New Terminal**.

```bash
cd ~/Downloads
unzip DataMind_AI_Agent.zip
cd datamind-ai
python3.11 --version          # if missing: brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Groq API configuration
1. Sign in at https://console.groq.com.
2. Open **API Keys**, choose **Create API Key** and copy it.
3. Edit `.env`:
```
GROQ_API_KEY=paste_your_key
GROQ_MODEL=openai/gpt-oss-20b
```
Stay on the free plan. Check current models and limits in the Groq console, since both change. If a model is retired, change `GROQ_MODEL`; `openai/gpt-oss-120b` is an alternative.

Environment variables take priority over Streamlit Secrets.

## Run
```bash
streamlit run app.py
```
Open http://localhost:8501.

## Testing
```bash
python -m pytest -q
```
Tests use a fake LLM, so they need no key and use no quota.

## Example queries
- Summarise this dataset.
- Check for missing values and duplicate records.
- Which product generates the highest revenue?
- Compare total revenue across regions.
- Generate a bar chart showing revenue by product.
- Find correlations between numerical columns.
- Identify the lowest performing region and generate a chart.
- Analyse data quality and summarise sales performance.
- Show me a chart for the previous analysis.
- **Three tools:** Summarise the dataset, check data quality and find the highest revenue region.

## GitHub setup
Create an **empty** repository on GitHub (no README or licence), then:
```bash
git init
git add .
git status                    # confirm .env and .venv are NOT listed
git commit -m "Add DataMind AI data analyst agent"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/datamind-ai.git
git push -u origin main
```

## Streamlit Community Cloud deployment
1. Sign in at https://share.streamlit.io with GitHub and authorise repository access.
2. Choose **Create app**, then deploy from GitHub.
3. Select your repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, select Python **3.11** and add these Secrets:
```toml
GROQ_API_KEY = "paste_your_key"
GROQ_MODEL = "openai/gpt-oss-20b"
```
5. Choose **Deploy**.
6. Open the public URL, ask the three-tool question and check that Agent activity says **LLM**.

Anyone who can open a public app uses your Groq quota.

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Check `requirements.txt` is at the repository root, then reboot the app |
| "No API key" | Check the Secrets names and TOML quotes, then reboot |
| "Model is unavailable" | Set `GROQ_MODEL` to a current model |
| Rate limit message | Wait; free limits are per minute and per day |
| Wrong Python version | Delete the app and redeploy, selecting 3.11 |

## Security and privacy
- Keys come from `.env` or Secrets and are never committed.
- The full dataset is never sent to Groq. Sent: your question, column names and types, recent questions, and limited tool results (group labels, aggregates, min/max). Group labels for ID-like columns are withheld.
- Do not upload confidential or personal data: group labels such as customer names could be sent.
- The LLM can only choose registered tools with validated arguments. Column names and data are treated as untrusted text.

## Known limitations
- No filtering ("revenue in West"), date bucketing, forecasting or joins.
- Duplicate rows are **included** in totals and statistics; the app reports them.
- The grounding check confirms numbers exist in the results, not that each is attached to the correct label.
- The fallback handles only simple keyword patterns and can misread unusual wording.
- Numbers stored as text (such as "₹1,200") are treated as categorical.
- One CSV at a time, up to 5 MB. Memory is lost when the session ends.

## Future enhancements
A validated filter tool, monthly aggregation, and an evaluation set that measures tool selection accuracy.

## Screenshots and live demo
Add your own screenshots here after running the app.

**Live URL:** not deployed yet.
