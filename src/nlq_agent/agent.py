"""Compile a LangGraph ReAct agent for a given connector + Ollama model."""

from __future__ import annotations

from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from .connectors.base import Connector
from .connectors.neo4j import Neo4jConnector
from .connectors.sql import SQLConnector
from .tools import build_tools


def _system_prompt(connector: Connector) -> str:
    if isinstance(connector, SQLConnector):
        query_lang = f"{connector.kind.upper()} SQL"
        schema_tool = "get_schema"
        run_tool = "run_sql"
    elif isinstance(connector, Neo4jConnector):
        query_lang = "Cypher"
        schema_tool = "get_graph_schema"
        run_tool = "run_cypher"
    else:
        raise TypeError(f"Unsupported connector: {type(connector).__name__}")

    return (
        f"You are a careful ReAct data assistant connected to a {query_lang} database "
        f"named '{connector.name}'.\n\n"
        "Workflow for every user question:\n"
        f"1. If you do not already know the schema, call `{schema_tool}` first.\n"
        f"2. Compose ONE read-only {query_lang} query that answers the question.\n"
        f"3. Call `{run_tool}` to execute it.\n"
        "4. If the tool returns REJECTED or ERROR, fix the query and retry (max 3 attempts).\n"
        "5. Reply to the user in plain English, citing the concrete numbers / rows you found. "
        "Include the final query you ran in a fenced code block.\n\n"
        "Hard rules:\n"
        "- Read-only only: no INSERT/UPDATE/DELETE/CREATE/MERGE/DROP/SET/REMOVE.\n"
        "- One statement per call.\n"
        "- Prefer LIMIT to keep result sets small.\n"
        "- Never invent table/column/label names — verify via the schema tool first."
    )


def build_agent(
    connector: Connector,
    model: str,
    base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
):
    llm = ChatOllama(model=model, base_url=base_url, temperature=temperature)
    tools = build_tools(connector)
    return create_react_agent(llm, tools, prompt=_system_prompt(connector))


def build_text2query_agent(
    model: str,
    base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
):
    """No-connection mode: pure LLM that generates SQL/Cypher without executing."""
    llm = ChatOllama(model=model, base_url=base_url, temperature=temperature)
    system = (
        "You are a Text2Query assistant. Your job is to turn natural-language questions "
        "into read-only SQL or Cypher queries.\n\n"
        "Rules:\n"
        "- If the user has not provided a schema (table names, DDL, or Neo4j labels), "
        "ask for it before generating.\n"
        "- Generate ONE query that answers the question.\n"
        "- Output the query in a fenced code block (```sql, ```mysql, ```postgresql, or ```cypher).\n"
        "- After the code block, add a short plain-English explanation of what the query does.\n"
        "- Always remind the user: 'No database is connected — this query was not executed.'\n"
        "- Only generate read-only queries (SELECT / MATCH). Never generate writes."
    )
    return create_react_agent(llm, [], prompt=system)
