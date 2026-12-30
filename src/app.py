"""Streamlit chat UI for the Superstore assistant, and CLI entry point.

Usage (from the project root, with Ollama running):
    streamlit run src/app.py                          # web UI
    python src/app.py --question "..." [--trace]      # CLI, same as python src/graph.py
"""

import html
import sqlite3
import time
import uuid

import pandas as pd
import streamlit as st
from streamlit import runtime

import graph
from config import DB_PATH, EMBEDDING_MODEL, MAX_SQL_ATTEMPTS, SMALL_MODEL, SQL_MODEL

# Label, icon and color of each route of the agent.
ROUTES = {
    "data_query": ("Data query", "🔎", "#00A396"),
    "concept": ("Concept", "📘", "#0B1B3A"),
    "report": ("Report", "📊", "#4D7C0F"),
}

EXAMPLE_QUESTIONS = {
    "data_query": [
        "Which products were sold most in California?",
        "¿Cuáles son los 5 clientes que más han comprado?",
    ],
    "concept": ["What does profit margin mean?"],
    "report": ["Dame un resumen de muebles en la región oeste"],
}

CAPABILITIES = [
    ("data_query", "Ask about the data",
     "Writes a SQL query, runs it read-only and explains the rows. Failed queries are retried."),
    ("concept", "Explain business terms",
     "Finds the right entries in a business glossary (RAG) and explains them in plain words."),
    ("report", "Build a short report",
     "Runs sales, shipping and profit queries in parallel and writes a summary."),
]

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 980px;}
.hero {background: linear-gradient(120deg, #0B1B3A 0%, #0F3050 60%, #0A5C63 100%);
       border-radius: 22px; padding: 28px 32px; color: #fff; margin-bottom: 18px;
       box-shadow: 0 18px 40px rgba(11, 27, 58, .22);}
.hero h1 {color: #fff; font-size: 2.1rem; margin: 0 0 6px; padding: 0;}
.hero h1 em {font-style: normal; color: #00BFAE;}
.hero p {margin: 0; opacity: .9; font-size: 1.02rem;}
.hero .chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero .chip {background: #B8F04F; color: #0B1B3A; font-weight: 600;
             border-radius: 999px; padding: 4px 12px; font-size: .82rem;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px;}
.stat {background: #E5FDF1; border: 1px solid #C8F5D1; border-radius: 16px; padding: 14px 16px;}
.stat .label {color: #416B75; font-size: .8rem;}
.stat .value {font-size: 1.45rem; font-weight: 700; color: #0B1B3A;}
.caps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 8px;}
.cap {background: #EBF7FA; border: 1px solid #D3ECF2; border-radius: 16px; padding: 16px;}
.cap .icon {font-size: 1.4rem; width: 40px; height: 40px; border-radius: 12px;
            display: flex; align-items: center; justify-content: center; margin-bottom: 8px;}
.cap b {display: block; margin-bottom: 4px;}
.cap span {color: #416B75; font-size: .88rem;}
.meta {display: flex; gap: 6px; flex-wrap: wrap; margin: 2px 0 10px;}
.badge {border-radius: 999px; padding: 2px 10px; font-size: .78rem; font-weight: 600;
        background: #EBF7FA; color: #0B1B3A;}
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {font-size: 1.08rem; font-weight: 700; padding: .6rem 0 .2rem;}
@media (max-width: 760px) {.stats {grid-template-columns: repeat(2, 1fr);}
                           .caps {grid-template-columns: 1fr;}}
</style>
"""


@st.cache_resource
def load_graph():
    """Build the graph once. All browser sessions share it; each one has its own thread_id,
    so the MemorySaver keeps their conversations apart."""
    return graph.build_graph()


@st.cache_data
def dataset_stats() -> dict | None:
    """Counts shown on the welcome screen, read from the database (read-only)."""
    if not DB_PATH.exists():
        return None
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        one = lambda sql: conn.execute(sql).fetchone()  # noqa: E731
        first, last = one("SELECT MIN(order_date), MAX(order_date) FROM orders")
        return {
            "Orders": f"{one('SELECT COUNT(*) FROM orders')[0]:,}",
            "Customers": f"{one('SELECT COUNT(*) FROM customers')[0]:,}",
            "Products": f"{one('SELECT COUNT(*) FROM products')[0]:,}",
            "Years": f"{first[:4]}–{last[:4]}",
        }


def badge(text: str, color: str | None = None) -> str:
    style = f' style="background:{color}1A;color:{color}"' if color else ""
    return f'<span class="badge"{style}>{html.escape(text)}</span>'


def show_header(show_welcome: bool) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>🛒 Retail <em>Insights</em> Agent</h1>'
        "<p>Ask business questions in English or Spanish about the Superstore retail dataset.</p>"
        '<div class="chips"><span class="chip">LangGraph agent</span>'
        '<span class="chip">Text-to-SQL</span><span class="chip">Glossary RAG</span>'
        '<span class="chip">Local models via Ollama</span></div></div>',
        unsafe_allow_html=True,
    )
    if not show_welcome:
        return
    stats = dataset_stats()
    if stats:
        tiles = "".join(f'<div class="stat"><div class="label">{label}</div>'
                        f'<div class="value">{value}</div></div>' for label, value in stats.items())
        st.markdown(f'<div class="stats">{tiles}</div>', unsafe_allow_html=True)
    cards = ""
    for route, title, text in CAPABILITIES:
        _, icon, color = ROUTES[route]
        cards += (f'<div class="cap"><div class="icon" style="background:{color}1A">{icon}</div>'
                  f"<b>{title}</b><span>{text}</span></div>")
    st.markdown(f'<div class="caps">{cards}</div>', unsafe_allow_html=True)
    st.caption("Pick an example in the sidebar or type your own question below.")


def show_meta(turn: dict) -> None:
    """One line of badges: route, time, LLM calls and SQL attempts."""
    label, icon, color = ROUTES.get(turn["route"], (turn["route"] or "unknown", "•", "#416B75"))
    parts = [badge(f"{icon} {label}", color), badge(f"⏱ {turn['latency_s']} s"),
             badge(f"{turn['llm_calls']} LLM calls")]
    if turn["route"] == "data_query":
        parts.append(badge(f"SQL attempt {turn['attempts']} of {MAX_SQL_ATTEMPTS}"))
    st.markdown(f'<div class="meta">{"".join(parts)}</div>', unsafe_allow_html=True)


def show_details(turn: dict) -> None:
    """Show how the agent got the answer: SQL and rows, glossary text or report tables."""
    with st.expander("How I got this answer"):
        if turn["route"] == "data_query":
            result_tab, sql_tab = st.tabs(["Result", "SQL"])
            with result_tab:
                if turn["results"]:
                    st.dataframe(pd.DataFrame(turn["results"]), hide_index=True, width="stretch")
                else:
                    st.write("No rows.")
            with sql_tab:
                if turn["sql"]:
                    st.code(turn["sql"], language="sql", wrap_lines=True)
                if turn["sql_error"]:
                    st.warning(f"Last SQL error: {turn['sql_error']}")
        elif turn["route"] == "concept":
            st.markdown("**Glossary entries used**")
            st.text(turn["context"] or "")
        elif turn["route"] == "report":
            filters = turn["filters"] or {}
            chips = [badge(f"{key}: {value}", "#4D7C0F") for key, value in filters.items() if value]
            st.markdown('<div class="meta">Filters: ' + ("".join(chips) or badge("none")) + "</div>",
                        unsafe_allow_html=True)
            tables = turn["report_tables"] or {}
            if tables:
                tabs = st.tabs([name.capitalize() for name in tables])
                for tab, table in zip(tabs, tables.values(), strict=True):
                    with tab:
                        st.text(table)


def show_answer(turn: dict) -> None:
    show_meta(turn)
    st.markdown(turn["answer"] or "")
    show_details(turn)


def run_question(question: str) -> dict:
    """Ask the agent and keep only what the UI needs to show this turn again later."""
    start = time.perf_counter()
    state = graph.ask(load_graph(), question, st.session_state.thread_id)
    keys = ["answer", "route", "sql", "sql_error", "attempts", "results", "context",
            "filters", "report_tables", "llm_calls"]
    turn = {key: state.get(key) for key in keys}
    turn["latency_s"] = round(time.perf_counter() - start, 1)
    return turn


def sidebar() -> str | None:
    """Example questions grouped by route, model info and a reset button."""
    clicked = None
    with st.sidebar:
        st.subheader("Try a question")
        for route, questions in EXAMPLE_QUESTIONS.items():
            label, icon, _ = ROUTES[route]
            st.caption(f"{icon} {label}")
            for question in questions:
                if st.button(question, key=f"ex-{question}", width="stretch"):
                    clicked = question
        st.divider()
        if st.button("✨ New conversation", width="stretch", type="primary"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.turns = []
            st.rerun()
        with st.expander("Models"):
            st.markdown(f"- Router and answers: `{SMALL_MODEL}`\n- SQL: `{SQL_MODEL}`\n"
                        f"- Embeddings: `{EMBEDDING_MODEL}`")
        st.caption(f"Conversation: {st.session_state.thread_id[:8]}")
    return clicked


def main_ui():
    st.set_page_config(page_title="Retail Insights Agent", page_icon="🛒")

    # One thread_id per browser session = one conversation memory.
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.turns = []  # list of (question, turn) for display

    clicked = sidebar()
    question = st.chat_input("Ask about products, orders, customers...") or clicked
    show_header(show_welcome=not st.session_state.turns and not question)

    # Show the conversation so far.
    for past_question, turn in st.session_state.turns:
        with st.chat_message("user", avatar="🧑‍💼"):
            st.write(past_question)
        with st.chat_message("assistant", avatar="🛒"):
            show_answer(turn)

    if not question:
        return

    with st.chat_message("user", avatar="🧑‍💼"):
        st.write(question)
    with st.chat_message("assistant", avatar="🛒"):
        with st.spinner("Thinking... (on CPU this can take 20-60 seconds)"):
            try:
                turn = run_question(question)
            except Exception as error:  # e.g. Ollama is not running
                st.error(f"The agent failed: {error}. Is Ollama running (`ollama serve`)?")
                return
        show_answer(turn)
    st.session_state.turns.append((question, turn))


if __name__ == "__main__":
    if runtime.exists():  # started with `streamlit run`
        main_ui()
    else:                 # started with `python src/app.py`
        graph.main()
