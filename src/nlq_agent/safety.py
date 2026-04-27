"""Read-only guardrails for generated SQL and Cypher."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

DEFAULT_ROW_LIMIT = 500


class UnsafeQueryError(ValueError):
    """Raised when a generated query is not safe to execute."""


_CYPHER_WRITE_KEYWORDS = (
    "create",
    "merge",
    "delete",
    "detach delete",
    "set",
    "remove",
    "drop",
    "load csv",
    "foreach",
)


def _strip_cypher_comments(query: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", " ", no_block)
    return no_line


def ensure_safe_sql(query: str, dialect: str | None = None) -> str:
    """Validate that the query is a single read-only SELECT/WITH and apply a row cap.

    Returns the (possibly LIMIT-augmented) SQL ready to execute.
    """
    statements = [s for s in sqlglot.parse(query, read=dialect) if s is not None]
    if len(statements) != 1:
        raise UnsafeQueryError("Only a single statement is allowed.")

    stmt = statements[0]

    if not isinstance(stmt, (exp.Select, exp.Union, exp.With)):
        raise UnsafeQueryError(
            f"Only SELECT / WITH queries are permitted (got {type(stmt).__name__})."
        )

    forbidden = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.AlterTable,
        exp.Create,
        exp.TruncateTable,
        exp.Merge,
    )
    for node in stmt.walk():
        target = node[0] if isinstance(node, tuple) else node
        if isinstance(target, forbidden):
            raise UnsafeQueryError(
                f"Disallowed clause: {type(target).__name__}. Read-only mode."
            )

    select_node = stmt.find(exp.Select) or (stmt if isinstance(stmt, exp.Select) else None)
    if select_node is not None and not select_node.args.get("limit"):
        select_node.set("limit", exp.Limit(expression=exp.Literal.number(DEFAULT_ROW_LIMIT)))

    return stmt.sql(dialect=dialect)


def ensure_safe_cypher(query: str) -> str:
    """Reject any Cypher that mutates the graph."""
    cleaned = _strip_cypher_comments(query).lower()
    for kw in _CYPHER_WRITE_KEYWORDS:
        if re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", cleaned):
            raise UnsafeQueryError(f"Cypher keyword '{kw}' is not allowed (read-only mode).")
    if re.search(r"call\s+apoc\.[a-z.]*(create|merge|delete|set|remove)", cleaned):
        raise UnsafeQueryError("APOC write procedures are not allowed (read-only mode).")
    return query
