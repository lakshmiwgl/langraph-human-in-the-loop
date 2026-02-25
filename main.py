# app.py
# ──────────────────────────────────────────────────────────────────────────────
# AI SQL Agent (PostgreSQL) with Human-in-the-Loop review using LangGraph
# Streamlit UI
# ──────────────────────────────────────────────────────────────────────────────

import operator
import os
import re
from typing import TypedDict, Annotated, Optional, List, Any

import streamlit as st
from dotenv import load_dotenv
import psycopg2

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

# ─────────────────────────────────────────────
# ENV
# ─────────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
class AgentState(TypedDict):
    # Inputs
    user_request: str
    schema: str

    # LLM outputs / decisions
    generated_sql: Optional[str]
    final_sql: Optional[str]

    # Execution outputs
    preview_cols: Optional[List[str]]
    preview_rows: Optional[List[List[Any]]]
    rows_affected: Optional[int]

    # Logging/messages
    messages: Annotated[List[str], operator.add]
    status: str


# ─────────────────────────────────────────────
# SCHEMA (for the LLM)
# ─────────────────────────────────────────────
schema_str = """
Table: customers
- id (BIGSERIAL, PRIMARY KEY)
- name (TEXT)
- email (TEXT)
- created_at (TIMESTAMP)

Table: orders
- id (BIGSERIAL, PRIMARY KEY)
- customer_id (BIGINT, FOREIGN KEY -> customers.id)
- order_date (TIMESTAMP)
- total_amount (NUMERIC)
- status (TEXT: PENDING, COMPLETED, CANCELLED)
- created_at (TIMESTAMP)
""".strip()


# ─────────────────────────────────────────────
# LLM (Ollama)
# ─────────────────────────────────────────────
# Ensure the model is available in your local Ollama.
# You can change to any SQL-focused LLM you prefer.
llm = ChatOllama(
    model="duckdb-nsql:7b",
    temperature=0,
)

SYSTEM_PROMPT = """
You are a strict PostgreSQL SQL generator.

Rules:
- Return ONLY raw PostgreSQL SQL.
- No markdown.
- No explanations.
- Single statement only.
- DELETE and UPDATE must include WHERE.
- Never use DROP, TRUNCATE, ALTER.
- Never generate multiple statements.
- Use PostgreSQL syntax only.
- Use INTERVAL for date calculations.
""".strip()


# ─────────────────────────────────────────────
# SQL SAFETY VALIDATOR
# ─────────────────────────────────────────────
def validate_sql(sql: str):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("No SQL provided.")

    # Forbid destructive keywords
    forbidden = ["DROP", "TRUNCATE", "ALTER"]
    for word in forbidden:
        if re.search(rf"\b{word}\b", sql, re.IGNORECASE):
            raise ValueError(f"Forbidden keyword detected: {word}")

    # Enforce single statement (allow a single trailing semicolon)
    stripped = sql.strip()
    if ";" in stripped[:-1]:
        raise ValueError("Multiple statements detected.")

    # Enforce WHERE for UPDATE / DELETE
    upper = stripped.upper()
    if upper.startswith("UPDATE") or upper.startswith("DELETE"):
        if re.search(r"\bWHERE\b", upper) is None:
            raise ValueError("UPDATE/DELETE must include a WHERE clause.")


# ─────────────────────────────────────────────
# DB EXECUTION (PostgreSQL)
# ─────────────────────────────────────────────
def execute_sql(sql: str, preview: bool = False):
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
    )
    try:
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute(sql)

        # SELECT / preview path
        if preview:
            try:
                rows = cur.fetchall()  # empty result returns []
            except psycopg2.ProgrammingError:
                rows = []
            colnames = [desc[0] for desc in cur.description] if cur.description else []
            return {"cols": colnames, "rows": rows, "affected": None}

        # Mutation path
        return {"cols": None, "rows": None, "affected": cur.rowcount}
    finally:
        try:
            cur.close()
        except Exception:
            pass
        conn.close()


# ─────────────────────────────────────────────
# GRAPH NODES
# ─────────────────────────────────────────────
def sql_generator_node(state: AgentState):
    schema = state.get("schema", schema_str)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Database Schema:\n{schema}\n\nUser Request:\n{state['user_request']}\n"
        ),
    ]
    response = llm.invoke(messages)
    sql = (response.content or "").strip()

    # Soft guard: strip code fences if the model emits them
    if sql.startswith("```"):
        sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE | re.DOTALL).strip()

    return {
        "generated_sql": sql,
        "status": "generated",
        "messages": [f"Generated SQL:\n{sql}"],
    }


def human_review_node(state: AgentState):
    """
    Interrupt to request human review of the generated SQL.
    After user resumes, 'decision' will be whatever payload we pass via Command(resume=...).
    """
    decision = interrupt({"proposed_sql": state["generated_sql"]})
    # After resume, we receive the payload here:
    action = (decision or {}).get("action", "reject")

    if action == "approve":
        final_sql = state["generated_sql"]
    elif action == "edit":
        final_sql = (decision or {}).get("edited_sql") or ""
    else:
        # Explicit reject → jump to end
        return Command(goto="end_node", update={"status": "rejected", "messages": ["Query rejected."]})

    # Continue to execute
    return Command(update={"final_sql": final_sql}, goto="execute_node")


def execute_node(state: AgentState):
    sql = (state.get("final_sql") or "").strip()
    validate_sql(sql)

    is_select = sql.upper().startswith("SELECT")
    result = execute_sql(sql, preview=is_select)

    # Package results into state
    if is_select:
        cols = result["cols"] or []
        rows = result["rows"] or []
        msg = f"Preview returned {len(rows)} row(s)."
        return {
            "preview_cols": cols,
            "preview_rows": rows,
            "rows_affected": None,
            "messages": [msg],
            "status": "executed",
        }
    else:
        affected = result["affected"] if result["affected"] is not None else 0
        return {
            "preview_cols": None,
            "preview_rows": None,
            "rows_affected": affected,
            "messages": [f"Rows affected: {affected}"],
            "status": "executed",
        }


def end_node(state: AgentState):
    return {"messages": ["Ended."]}


# ─────────────────────────────────────────────
# BUILD GRAPH (STORE IN SESSION STATE)
# ─────────────────────────────────────────────
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("sql_generator", sql_generator_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("execute_node", execute_node)
    builder.add_node("end_node", end_node)

    builder.set_entry_point("sql_generator")

    # Normal flow
    builder.add_edge("sql_generator", "human_review")
    builder.add_edge("human_review", "execute_node")
    builder.add_edge("execute_node", "end_node")

    # Ensure end connects to END
    builder.add_edge("end_node", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory), memory


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────
st.set_page_config(page_title="AI SQL Agent — Human-in-the-Loop", page_icon="🧠", layout="centered")
st.title("🧠 AI SQL Agent — Human-in-the-Loop (PostgreSQL)")

# Init graph + memory once
if "graph" not in st.session_state:
    graph, memory = build_graph()
    st.session_state.graph = graph
    st.session_state.memory = memory
    st.session_state.interrupt_payload = None
    st.session_state.last_result = None

thread_id = "streamlit-thread"  # one thread per user session
config = {"configurable": {"thread_id": thread_id}}


def _get_interrupt_payload(result: dict):
    """Extract the interrupt payload robustly."""
    intr = result.get("__interrupt__")
    if not intr:
        return None
    # LangGraph can return a single Interrupt or a list
    if isinstance(intr, list) and intr:
        intr = intr[0]
    # Try common attr names
    return getattr(intr, "value", getattr(intr, "payload", intr))


with st.form("query_form", clear_on_submit=False):
    question = st.text_input("Ask your database question")
    submitted = st.form_submit_button("Generate SQL")
    if submitted and question.strip():
        # Initial run
        initial_state: AgentState = {
            "user_request": question.strip(),
            "schema": schema_str,
            "generated_sql": None,
            "final_sql": None,
            "preview_cols": None,
            "preview_rows": None,
            "rows_affected": None,
            "messages": [],
            "status": "start",
        }
        try:
            result = st.session_state.graph.invoke(initial_state, config=config)
            st.session_state.last_result = result
            st.session_state.interrupt_payload = _get_interrupt_payload(result)
        except Exception as e:
            st.error(f"Failed to generate SQL: {e}")


# ─────────────────────────────────────────────
# REVIEW UI (human-in-the-loop)
# ─────────────────────────────────────────────
if st.session_state.interrupt_payload:
    proposed_sql = st.session_state.interrupt_payload.get("proposed_sql", "") or ""
    st.subheader("🔎 Review Generated SQL")
    edited_sql = st.text_area("Edit if needed", proposed_sql, height=200)

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("✅ Approve & Execute"):
            try:
                result = st.session_state.graph.invoke(
                    Command(resume={"action": "approve"}),
                    config=config,
                )
                st.session_state.last_result = result
                st.success("SQL Approved & Executed")
            except Exception as e:
                st.error(f"Execution failed: {e}")
            finally:
                st.session_state.interrupt_payload = None

    with col2:
        if st.button("✏️ Edit & Execute"):
            try:
                result = st.session_state.graph.invoke(
                    Command(resume={"action": "edit", "edited_sql": edited_sql}),
                    config=config,
                )
                st.session_state.last_result = result
                st.success("Edited SQL Executed")
            except Exception as e:
                st.error(f"Execution failed: {e}")
            finally:
                st.session_state.interrupt_payload = None

    with col3:
        if st.button("🚫 Reject"):
            try:
                result = st.session_state.graph.invoke(
                    Command(resume={"action": "reject"}),
                    config=config,
                )
                st.session_state.last_result = result
                st.warning("Query Rejected")
            except Exception as e:
                st.error(f"Operation failed: {e}")
            finally:
                st.session_state.interrupt_payload = None


# ─────────────────────────────────────────────
# OUTPUT AREA
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📤 Output")

last = st.session_state.get("last_result") or {}
msgs = last.get("messages") or []
status = last.get("status")
final_sql = last.get("final_sql")

if final_sql:
    with st.expander("Final SQL used for execution", expanded=False):
        st.code(final_sql, language="sql")

if msgs:
    for m in msgs:
        st.info(m)

# Show table preview (SELECT)
cols = last.get("preview_cols")
rows = last.get("preview_rows")
if cols is not None and rows is not None:
    # Convert rows (list[tuple]) → list[dict] or DataFrame; Streamlit can take list of dicts directly
    try:
        import pandas as pd
        df = pd.DataFrame(rows, columns=cols)
        st.dataframe(df, use_container_width=True)
    except Exception:
        # Fallback
        st.write({"columns": cols, "rows": rows})

# Rows affected (mutations)
affected = last.get("rows_affected")
if affected is not None:
    st.success(f"Rows affected: {affected}")