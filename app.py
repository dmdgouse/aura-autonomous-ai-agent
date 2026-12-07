import ast
import datetime as dt
import io
import json
import operator
import os
from typing import Any

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# --------------------------- App configuration ---------------------------
st.set_page_config(page_title="AURA | Autonomous AI Agent", page_icon="🧠", layout="wide")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SUPERVISOR_INSTRUCTIONS = """
You are AURA, an advanced autonomous AI task agent.
You are the supervisor/orchestrator. Understand the user's objective, decide which tools
or specialist agents are needed, call them when useful, inspect their results, and then
produce a clear final answer. For complex requests, use the planner specialist first.
For uploaded-data requests, use the data analyst tool rather than guessing.
Use memory only when relevant. Save a memory only when the user explicitly asks you to
remember something. Never save credentials, API keys, passwords, financial account details,
or sensitive personal information. Never claim a tool completed an action unless it did.
Do not reveal private chain-of-thought. You may provide a short plan and a concise summary
of actions performed.
"""

PLANNER_INSTRUCTIONS = """
You are the Planning Specialist inside AURA, an AI agent system.
Convert the user's goal into a practical sequence of steps. Identify needed inputs,
tools, dependencies, risks and a way to verify completion. Do not claim to execute steps.
Return a concise structured plan with: Goal, Steps, Required inputs, Verification.
"""

# --------------------------- Safe calculator ---------------------------
_ALLOWED_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 8:
            raise ValueError("Exponent is too large.")
        result = _ALLOWED_BINOPS[type(node.op)](left, right)
        if abs(result) > 1e100:
            raise ValueError("Result is too large.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only basic arithmetic is allowed.")

def calculate(expression: str) -> str:
    """Calculate a basic arithmetic expression safely. Example: (1250*8)/100."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree))
    except Exception as exc:
        return f"Calculation error: {exc}"

def get_current_datetime() -> str:
    """Return the current local date, time and weekday."""
    return dt.datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M %p %Z")

# --------------------------- Memory tools ---------------------------
BLOCKED_MEMORY_TERMS = (
    "password", "passcode", "api key", "secret", "token", "credit card",
    "bank account", "diagnosis", "medical condition", "health record"
)

def save_memory(key: str, value: str) -> str:
    """Save a non-sensitive user preference or project fact for this browser session only. Use only when the user explicitly asks you to remember it."""
    combined = f"{key} {value}".lower()
    if any(term in combined for term in BLOCKED_MEMORY_TERMS):
        return "I cannot save credentials or sensitive personal information."
    if len(key) > 80 or len(value) > 500:
        return "Memory is too long. Keep the key under 80 characters and value under 500."
    st.session_state.agent_memory[key.strip()] = value.strip()
    st.session_state.agent_events.append(f"Memory saved for this session: {key.strip()}")
    return f"Saved '{key.strip()}' in session memory."

def recall_memory(query: str) -> str:
    """Search the current session memory for a relevant saved preference or project fact."""
    memories = st.session_state.agent_memory
    if not memories:
        return "There are no saved memories in this session."
    terms = [t for t in query.lower().split() if len(t) > 2]
    matches = {
        k: v for k, v in memories.items()
        if not terms or any(t in k.lower() or t in v.lower() for t in terms)
    }
    st.session_state.agent_events.append(f"Memory searched: {query}")
    return json.dumps(matches or {"message": "No matching session memory found."}, ensure_ascii=False)

# --------------------------- Specialist agents ---------------------------
def create_planner_agent(client: genai.Client):
    def planning_specialist(goal: str) -> str:
        """Delegate a complex goal to the Planning Specialist. Returns a step-by-step plan; does not execute the plan."""
        st.session_state.agent_events.append("Planning Specialist: creating task plan")
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=f"Create a plan for this goal:\\n{goal}",
                config=types.GenerateContentConfig(
                    system_instruction=PLANNER_INSTRUCTIONS,
                    temperature=0.2,
                    max_output_tokens=700,
                ),
            )
            return response.text or "Planner did not return a plan."
        except Exception as exc:
            return f"Planning Specialist error: {exc}"
    return planning_specialist

def create_data_analyst_agent(csv_bytes: bytes | None):
    def data_analyst_specialist(question: str) -> str:
        """Delegate a question about the uploaded CSV to the Data Analyst Specialist. Returns dataset structure, quality checks, statistics and sample rows."""
        if not csv_bytes:
            return "No CSV uploaded. Ask the user to upload a CSV file first."
        st.session_state.agent_events.append("Data Analyst Specialist: inspecting uploaded CSV")
        try:
            df = pd.read_csv(io.BytesIO(csv_bytes))
            if df.empty:
                return "The uploaded CSV contains no data rows."
            result: dict[str, Any] = {
                "user_question": question,
                "row_count": int(len(df)),
                "column_count": int(len(df.columns)),
                "columns": list(df.columns),
                "data_types": {str(k): str(v) for k, v in df.dtypes.items()},
                "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
                "duplicate_rows": int(df.duplicated().sum()),
                "sample_rows": df.head(5).fillna("").to_dict(orient="records"),
            }
            numeric = df.select_dtypes(include="number")
            if not numeric.empty:
                result["numeric_summary"] = numeric.describe().round(2).to_dict()
                result["correlation"] = numeric.corr().round(3).to_dict()
            categorical = df.select_dtypes(include=["object", "category"])
            if not categorical.empty:
                result["top_categories"] = {
                    str(col): df[col].value_counts(dropna=False).head(5).to_dict()
                    for col in categorical.columns[:8]
                }
            return json.dumps(result, default=str, ensure_ascii=False)
        except Exception as exc:
            return f"Data Analyst Specialist error: {exc}"
    return data_analyst_specialist

# --------------------------- Agent setup ---------------------------
def get_api_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

def get_client():
    key = get_api_key()
    return genai.Client(api_key=key) if key else None

st.title("🧠 AURA — Autonomous AI Agent")
st.caption("Supervisor + Planning Specialist + Data Analyst Specialist + tool-based memory")
st.markdown(
    "Give AURA a goal. It can plan multi-step work, select Python tools, analyze uploaded data, "
    "and remember explicitly saved project context during this session."
)

with st.sidebar:
    st.header("Agent control center")
    st.markdown("**Supervisor Agent** — coordinates the task")
    st.markdown("**Planning Specialist** — creates execution plans")
    st.markdown("**Data Analyst Specialist** — analyzes CSV files")
    st.markdown("**Toolbox** — calculator, date/time, session memory")
    st.divider()
    st.caption(f"Model: `{MODEL}`")
    st.caption("Session memory clears when the app session resets.")
    if st.button("Clear session memory"):
        st.session_state.agent_memory = {}
        st.session_state.agent_events.append("Session memory cleared by user.")

uploaded_file = st.file_uploader("Upload a CSV if you want the agent to analyze data", type=["csv"])
csv_bytes = uploaded_file.getvalue() if uploaded_file else None

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_memory" not in st.session_state:
    st.session_state.agent_memory = {}
if "agent_events" not in st.session_state:
    st.session_state.agent_events = []

# Show conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Describe a task for AURA...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        client = get_client()
        if client is None:
            answer = (
                "AURA needs a Gemini API key. Add `GEMINI_API_KEY` to your local "
                "`.streamlit/secrets.toml` file or to your deployed Streamlit app's Secrets settings."
            )
            st.warning(answer)
        else:
            planner = create_planner_agent(client)
            analyst = create_data_analyst_agent(csv_bytes)
            tools = [
                planner,
                analyst,
                calculate,
                get_current_datetime,
                save_memory,
                recall_memory,
            ]
            with st.spinner("AURA is planning, selecting tools and working..."):
                try:
                    contents = [
                        types.Content(
                            role="user" if item["role"] == "user" else "model",
                            parts=[types.Part.from_text(text=item["content"])],
                        )
                        for item in st.session_state.messages[-12:]
                    ]
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=SUPERVISOR_INSTRUCTIONS,
                            tools=tools,
                            temperature=0.25,
                            max_output_tokens=1800,
                            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                maximum_remote_calls=8
                            ),
                        ),
                    )
                    answer = response.text or "AURA did not return a final text response. Please try again."
                except Exception as exc:
                    answer = (
                        f"Agent error: {exc}\\n\\nCheck your API key, model access, "
                        "internet connection and installed package versions."
                    )
                    st.error(answer)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.expander("Agent activity log", expanded=False):
    if st.session_state.agent_events:
        for event in st.session_state.agent_events[-30:]:
            st.write(f"• {event}")
    else:
        st.caption("Tool activity will appear here after the agent works.")

with st.expander("Session memory", expanded=False):
    if st.session_state.agent_memory:
        st.json(st.session_state.agent_memory)
    else:
        st.caption("No memories saved. Ask AURA to remember a non-sensitive project preference.")

if st.button("Start a new conversation"):
    st.session_state.messages = []
    st.session_state.agent_events = []
    st.rerun()
