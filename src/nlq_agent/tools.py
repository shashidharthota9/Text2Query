"""LangChain StructuredTools bound to a single Connector for one chat session."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .connectors.base import Connector, QueryResult
from .connectors.neo4j import Neo4jConnector
from .connectors.sql import SQLConnector
from .safety import UnsafeQueryError


def _format_result(r: QueryResult) -> str:
    payload = {
        "columns": r.columns,
        "row_count": r.row_count,
        "truncated": r.truncated,
        "rows": r.rows[:50],
    }
    return json.dumps(payload, default=str, indent=2)


class _GetSchemaArgs(BaseModel):
    tables: list[str] = Field(
        default_factory=list,
        description="Specific tables to describe. Empty list means describe everything.",
    )


class _RunQueryArgs(BaseModel):
    query: str = Field(description="The query to execute.")


def _sql_tools(c: SQLConnector) -> list[StructuredTool]:
    def list_tables() -> str:
        return ", ".join(c.list_entities()) or "(no tables)"

    def get_schema(tables: list[str]) -> str:
        return c.get_schema_for(tables) if tables else c.get_schema()

    def run_sql(query: str) -> str:
        try:
            return _format_result(c.run_query(query))
        except UnsafeQueryError as exc:
            return f"REJECTED: {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {type(exc).__name__}: {exc}"

    return [
        StructuredTool.from_function(
            func=list_tables,
            name="list_tables",
            description="List all tables available in the connected database.",
        ),
        StructuredTool.from_function(
            func=get_schema,
            name="get_schema",
            description=(
                "Return DDL + sample rows for the given tables. "
                "Pass an empty list to describe every table."
            ),
            args_schema=_GetSchemaArgs,
        ),
        StructuredTool.from_function(
            func=run_sql,
            name="run_sql",
            description=(
                f"Execute a single read-only {c.kind.upper()} SELECT query and return rows as JSON. "
                "Writes (INSERT/UPDATE/DELETE/DDL) are rejected."
            ),
            args_schema=_RunQueryArgs,
        ),
    ]


def _neo4j_tools(c: Neo4jConnector) -> list[StructuredTool]:
    def get_graph_schema() -> str:
        return c.get_schema()

    def list_labels() -> str:
        return ", ".join(c.list_entities()) or "(no labels)"

    def run_cypher(query: str) -> str:
        try:
            return _format_result(c.run_query(query))
        except UnsafeQueryError as exc:
            return f"REJECTED: {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {type(exc).__name__}: {exc}"

    return [
        StructuredTool.from_function(
            func=list_labels,
            name="list_labels",
            description="List all node labels in the connected Neo4j database.",
        ),
        StructuredTool.from_function(
            func=get_graph_schema,
            name="get_graph_schema",
            description="Return labels, relationship types, property keys, and sample shapes.",
        ),
        StructuredTool.from_function(
            func=run_cypher,
            name="run_cypher",
            description=(
                "Execute a single read-only Cypher query and return rows as JSON. "
                "Writes (CREATE/MERGE/DELETE/SET/REMOVE) are rejected."
            ),
            args_schema=_RunQueryArgs,
        ),
    ]


def build_tools(connector: Connector) -> list[StructuredTool]:
    if isinstance(connector, SQLConnector):
        return _sql_tools(connector)
    if isinstance(connector, Neo4jConnector):
        return _neo4j_tools(connector)
    raise TypeError(f"No tools registered for connector type {type(connector).__name__}")
