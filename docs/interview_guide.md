# Interview Guide

## Two-minute introduction
"DataMind is a data analyst agent. You upload a CSV and ask a question in plain English. An LLM on Groq reads the question and the column schema, not the full data, and returns a JSON plan naming up to three of five tools. Pydantic and column checks validate that plan before anything runs. Pandas does the calculations, so the model never does arithmetic.

The workflow is a LangGraph state graph: plan, execute, validate, respond and remember. If the plan is invalid or a tool fails, it replans once with the error as feedback. If Groq is unavailable, simple questions go to keyword routing, clearly labelled as fallback so it is never mistaken for AI. Finally, if the model's answer contains a number that isn't in the tool results, I replace it with a template built from those results.

The part I would point to is the boundary: the model decides what to do, and deterministic code decides whether it is allowed and computes the result."

## Three-minute demonstration
| Time | Do | Say |
|---|---|---|
| 0:00 | Show the header and metrics | "This sample has 300 synthetic sales rows with deliberate gaps and duplicates." |
| 0:30 | Ask the three-tool question | "Summarise the dataset, check data quality and find the highest revenue region." |
| 1:00 | Open Agent activity | "The LLM chose three tools. Here are arguments, validation and timing." |
| 1:40 | "Show me a chart for that." | "It reuses the previous grouping from session memory." |
| 2:10 | "Forecast next month's revenue." | "No tool can do this, so it says so." |
| 2:35 | Explain fallback and tests | "Without a key it uses labelled rules. Tests use a fake LLM." |

Rehearse with your key first. LLM choices can vary between runs.

## Source files
- **app.py**: draws the page, holds session state, calls `run_agent`.
- **agent.py**: graph state, nodes, routing, fallback rules, grounding check, memory.
- **tools.py**: CSV loading, five analysis functions, registry, call validation.
- **llm.py**: reads configuration, holds the two prompts, maps Groq errors to messages.
- **schemas.py**: the Pydantic models for plans and tool arguments.
- **data/generate_sales.py**: rebuilds the sample data with a fixed seed.
- **tests/**: tool results, validation, workflow, retry and fallback.

## One query, end to end
Query: *"Which region generates the highest revenue?"*
1. `app.py` passes the question, DataFrame, history and context to `run_agent`.
2. `plan_node` sends the question, column types and row count to Groq.
3. Groq should return something like `group_analyzer {group_by: Region, value: Revenue, agg: sum}`.
4. The JSON is parsed into `Plan`; `validate_call` checks both columns and that Revenue is numeric.
5. `execute_node` calls `analyze_groups`, which groups, sums and sorts with Pandas.
6. `validate_node` confirms there is a highest value.
7. `respond_node` sends the compact result to Groq. The sample answer is East, 5,445,520.
8. `is_grounded` checks the numbers. Duplicates are included in this total, and 4 rows with no region are excluded.
9. `memory_node` stores the grouping, so "chart that" works.
10. `app.py` shows the answer, table and trace.

## Questions and answers

1. **What is an AI agent?** Software that pursues a goal by choosing actions, running them and using the results.
2. **AI agent versus chatbot?** A chatbot mainly replies with text. An agent can call tools and control its next step.
3. **Agentic AI versus Generative AI?** Generative AI creates content. Agentic AI uses a model to decide and act. An agent often uses generative AI.
4. **What is an LLM?** A large language model: a neural network trained on text to predict the next tokens.
5. **What is Groq?** A company offering fast LLM inference through an API on its own LPU hardware. It is not the same as xAI's Grok.
6. **What is LangGraph?** A library for building stateful workflows as graphs of nodes and edges.
7. **Why use LangGraph?** It makes state, branching and the retry loop explicit. Plain Python would also work for something this small; the graph is easier to extend and explain.
8. **What is agent state?** The typed data passed between nodes: question, plan, attempts, results, trace and answer.
9. **What is tool calling?** The model names a function and its arguments, and the application runs it. Here I use JSON mode with my own schema rather than the API's native tool-calling feature.
10. **What is a tool registry?** A dictionary from approved names to functions and argument models. Anything else is rejected.
11. **How does autonomous tool selection work?** The prompt describes the tools and schema; the model chooses tools and columns for the question. No keyword mapping is used on that path.
12. **How is multi-step execution done?** The plan lists up to three calls, run in order. They are planned up front, so one tool's output does not choose the next. That is a deliberate simplification.
13. **What is structured JSON output?** A reply in a machine-readable format. JSON mode encourages valid JSON; my schema check enforces the shape.
14. **Why use Pydantic?** It rejects unknown tools, wrong types, extra arguments and more than three calls.
15. **What is conditional routing?** Choosing the next node from the state, such as retry, execute or respond.
16. **How does result validation work?** Tools raise errors for impossible input, and a second check rejects empty or all-missing output. It does not prove the chosen analysis answers the question.
17. **How does retry work?** One replan with the error included. Successful calls are not repeated, and executions never exceed three. API errors such as rate limits are not retried.
18. **What is deterministic fallback?** Fixed keyword rules that give the same output for the same input. They are used when the LLM cannot plan.
19. **What is prompt engineering?** Writing instructions and context so the model behaves reliably: tool list, output format, limits and unsupported cases.
20. **How does conversation memory work?** Session state keeps the last three questions with tool names, plus the last grouping.
21. **What is hallucination?** A fluent output that is false or unsupported.
22. **How is it reduced?** Pandas computes numbers, columns are validated, answers are grounded and number-checked. It is reduced, not eliminated.
23. **How are API keys secured?** `.env` locally and Streamlit Secrets in the cloud, both outside Git. Keys are never logged or displayed.
24. **How are API failures handled?** Each error type maps to a clear message, with a 20-second timeout and no hidden SDK retries.
25. **How does Streamlit work?** It reruns the script on each interaction. Session state keeps data between reruns.
26. **Why use Pandas?** Reliable, tested tabular operations that suit small CSV files.
27. **How are charts generated?** The planner picks type and columns, they are validated, and Plotly builds the figure. Bar and line data is aggregated first.
28. **How is it tested?** Pytest with a small hand-checkable table and a fake LLM covering success, bad JSON, rate limits and fallback.
29. **How is it deployed?** Code on GitHub, run by Streamlit Community Cloud with `app.py` as the entry point.
30. **How could it scale?** Separate the API from the UI, move data to a warehouse, add queues, authentication, persistent state, tracing and an evaluation suite.
31. **What about prompt injection?** A malicious column name could mislead the planner. The damage is limited because it can only choose read-only, validated tools.
32. **Why limit tool calls?** It bounds cost, latency and loops.
33. **Why temperature 0 for planning?** It makes tool choice more consistent, though not perfectly deterministic.
34. **What would you improve first?** A filter tool, because many real questions need one.

## Limitations and future work
No filtering, forecasting or joins; single CSV; session-only memory; simple fallback; duplicates included in totals. Next: filtering, monthly aggregation and measured tool-selection accuracy.

## Before the interview
Read `agent.py` until you can draw the graph from memory. Make one small change yourself, such as adding a `median` aggregation, and be open about using AI assistance if asked.
