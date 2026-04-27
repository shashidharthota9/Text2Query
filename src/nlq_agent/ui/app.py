"""Streamlit chat UI: chat-first, connections live in Advanced Settings."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from nlq_agent.agent import build_agent, build_text2query_agent
from nlq_agent.config import load_registry, load_settings
from nlq_agent.connectors import build_connector

st.set_page_config(page_title="NL → Query Agent", page_icon="🦜", layout="wide")

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _get_connector(conn_name: str):
    registry = load_registry()
    spec = next((c for c in registry.connections if c.name == conn_name), None)
    if spec is None:
        raise ValueError(f"Unknown connection: {conn_name!r}")
    return build_connector(spec)


def _probe(conn_name: str) -> tuple[bool, str]:
    """Try to reach the DB. Returns (ok, message)."""
    try:
        _get_connector.clear()           # force fresh attempt
        conn = _get_connector(conn_name)
        conn.list_entities()
        return True, "Connected"
    except Exception as exc:            # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


@st.cache_resource(show_spinner=False)
def _get_agent(active_conn: str | None, model: str, base_url: str):
    if active_conn is None:
        return build_text2query_agent(model=model, base_url=base_url)
    return build_agent(_get_connector(active_conn), model=model, base_url=base_url)


def _render_tool_result(content: str) -> None:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        st.code(content)
        return
    if isinstance(parsed, dict) and "rows" in parsed and "columns" in parsed:
        rows: list[dict[str, Any]] = parsed.get("rows", [])
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        meta = [f"rows: {parsed.get('row_count', len(rows))}"]
        if parsed.get("truncated"):
            meta.append("⚠️ truncated")
        st.caption(" · ".join(meta))
    else:
        st.code(content)


# ── sidebar ───────────────────────────────────────────────────────────────────

def _sidebar() -> tuple[str | None, str, str]:
    """Render sidebar. Returns (active_conn | None, model, base_url)."""
    settings = load_settings()

    # mode badge at the top
    active = st.session_state.get("active_conn", None)
    if active:
        st.sidebar.success(f"⚡ Connected: **{active}**")
    else:
        st.sidebar.info("✏️ Text2Query mode — no DB connected")

    # ── Advanced Settings expander ────────────────────────────────────────────
    with st.sidebar.expander("⚙️ Advanced Settings", expanded=False):
        model = st.text_input("Ollama model", value=settings.ollama_model, key="model_input")
        base_url = st.text_input("Ollama base URL", value=settings.ollama_base_url, key="baseurl_input")

        st.divider()
        st.caption("**Database Connections**")

        # load registry — silent if not configured yet
        try:
            registry = load_registry()
            conn_specs = registry.connections
        except FileNotFoundError:
            st.warning("No `connections.yaml` found. Copy `connections.example.yaml` to get started.")
            conn_specs = []

        if "conn_status" not in st.session_state:
            st.session_state["conn_status"] = {}

        for spec in conn_specs:
            name = spec.name
            status = st.session_state["conn_status"].get(name, "untested")
            is_on = st.session_state.get("active_conn") == name

            col_toggle, col_label, col_btn = st.columns([1, 3, 2])
            toggled = col_toggle.toggle("", value=is_on, key=f"toggle_{name}", label_visibility="collapsed")
            col_label.markdown(f"**{name}**  \n`{spec.kind}`")

            if col_btn.button("Test", key=f"test_{name}", use_container_width=True):
                ok, msg = _probe(name)
                st.session_state["conn_status"][name] = "ok" if ok else "failed"
                if ok:
                    st.toast(f"✓ {name}: {msg}", icon="✅")
                else:
                    st.toast(f"✗ {name}: {msg}", icon="❌")
                st.rerun()

            if status == "ok":
                st.caption("● Connected")
            elif status == "failed":
                st.caption("✗ Failed")
            else:
                st.caption("— Not tested")

            # handle toggle change
            if toggled and not is_on:
                # turning ON: probe first
                ok, msg = _probe(name)
                if ok:
                    st.session_state["active_conn"] = name
                    st.session_state["conn_status"][name] = "ok"
                    _get_agent.clear()
                    st.rerun()
                else:
                    st.session_state["conn_status"][name] = "failed"
                    st.error(f"Cannot connect to **{name}**: {msg}")
                    st.rerun()
            elif not toggled and is_on:
                # turning OFF
                st.session_state["active_conn"] = None
                _get_agent.clear()
                st.rerun()

        st.divider()
        if st.button("Reset chat", use_container_width=True):
            st.session_state.pop("messages", None)
            st.rerun()

    model_val = st.session_state.get("model_input", settings.ollama_model)
    base_url_val = st.session_state.get("baseurl_input", settings.ollama_base_url)
    return st.session_state.get("active_conn", None), model_val, base_url_val


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    active_conn, model, base_url = _sidebar()

    # mode-aware subtitle
    if active_conn:
        subtitle = f"Ask in plain English — I'll query **{active_conn}** and return real results."
    else:
        subtitle = "Describe your schema and ask a question — I'll generate SQL or Cypher for you."

    st.title("🦜 NL → Query Agent")
    st.caption(subtitle)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # render chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for tc in msg.get("tool_calls", []):
                with st.expander(f"🔧 {tc['name']}"):
                    st.code(json.dumps(tc.get("args", {}), indent=2), language="json")
                    if tc.get("result") is not None:
                        _render_tool_result(tc["result"])

    question = st.chat_input(
        "e.g. Show top 5 customers by revenue"
        if active_conn else
        "e.g. Write a query to get top 5 customers — paste your schema first if needed"
    )
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        agent = _get_agent(active_conn, model, base_url)
    except Exception as exc:            # noqa: BLE001
        st.error(f"Failed to build agent: {exc}")
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        tool_calls: list[dict[str, Any]] = []
        final_text = ""

        with st.spinner("Thinking…"):
            try:
                result = agent.invoke({"messages": [HumanMessage(content=question)]})
            except Exception as exc:    # noqa: BLE001
                st.error(f"Agent error: {exc}")
                return

        pending: dict[str, dict[str, Any]] = {}
        for msg in result["messages"]:
            if isinstance(msg, AIMessage):
                if msg.content:
                    final_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                for tc in getattr(msg, "tool_calls", []) or []:
                    pending[tc["id"]] = {"name": tc["name"], "args": tc.get("args", {})}
            elif isinstance(msg, ToolMessage):
                entry = pending.pop(msg.tool_call_id, {"name": msg.name or "tool", "args": {}})
                entry["result"] = (
                    msg.content if isinstance(msg.content, str)
                    else json.dumps(msg.content, default=str)
                )
                tool_calls.append(entry)

        placeholder.markdown(final_text or "_(no answer)_")
        for tc in tool_calls:
            with st.expander(f"🔧 {tc['name']}"):
                st.code(json.dumps(tc.get("args", {}), indent=2), language="json")
                if tc.get("result") is not None:
                    _render_tool_result(tc["result"])

    st.session_state["messages"].append(
        {"role": "assistant", "content": final_text, "tool_calls": tool_calls}
    )


main()
