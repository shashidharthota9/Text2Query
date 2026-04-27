"""Neo4j connector."""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase
from neo4j.graph import Node, Path, Relationship

from ..safety import ensure_safe_cypher
from .base import Connector, QueryResult

DEFAULT_ROW_LIMIT = 500


def _serialize(value: Any) -> Any:
    if isinstance(value, Node):
        return {
            "_type": "node",
            "labels": list(value.labels),
            "properties": dict(value),
        }
    if isinstance(value, Relationship):
        return {
            "_type": "relationship",
            "type": value.type,
            "start": value.start_node.element_id if value.start_node else None,
            "end": value.end_node.element_id if value.end_node else None,
            "properties": dict(value),
        }
    if isinstance(value, Path):
        return {
            "_type": "path",
            "nodes": [_serialize(n) for n in value.nodes],
            "relationships": [_serialize(r) for r in value.relationships],
        }
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    return value


class Neo4jConnector(Connector):
    kind = "neo4j"

    def __init__(self, name: str, uri: str, user: str, password: str, database: str = "neo4j"):
        self.name = name
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    def list_entities(self) -> list[str]:
        with self._driver.session(database=self._database) as session:
            result = session.run("CALL db.labels()")
            return sorted([r["label"] for r in result])

    def get_schema(self) -> str:
        with self._driver.session(database=self._database) as session:
            labels = [r["label"] for r in session.run("CALL db.labels()")]
            rel_types = [
                r["relationshipType"] for r in session.run("CALL db.relationshipTypes()")
            ]
            prop_keys = [r["propertyKey"] for r in session.run("CALL db.propertyKeys()")]

            sample_lines: list[str] = []
            for label in labels[:20]:
                rec = session.run(
                    f"MATCH (n:`{label}`) RETURN n LIMIT 1"
                ).single()
                if rec is None:
                    continue
                node = rec["n"]
                props = ", ".join(sorted(dict(node).keys())) or "(no properties)"
                sample_lines.append(f"  ({label}) properties: {props}")

            rel_lines: list[str] = []
            for rel in rel_types[:20]:
                rec = session.run(
                    f"MATCH ()-[r:`{rel}`]->() RETURN r LIMIT 1"
                ).single()
                if rec is None:
                    continue
                r_obj = rec["r"]
                props = ", ".join(sorted(dict(r_obj).keys())) or "(no properties)"
                rel_lines.append(f"  -[:{rel}]-> properties: {props}")

        parts = [
            f"Labels ({len(labels)}): {', '.join(labels) or '(none)'}",
            f"Relationship types ({len(rel_types)}): {', '.join(rel_types) or '(none)'}",
            f"Property keys ({len(prop_keys)}): {', '.join(prop_keys) or '(none)'}",
        ]
        if sample_lines:
            parts.append("Node samples:\n" + "\n".join(sample_lines))
        if rel_lines:
            parts.append("Relationship samples:\n" + "\n".join(rel_lines))
        return "\n\n".join(parts)

    def run_query(self, query: str) -> QueryResult:
        ensure_safe_cypher(query)
        with self._driver.session(database=self._database) as session:
            result = session.run(query)
            cols = list(result.keys())
            raw_rows = list(result)
        truncated = False
        if len(raw_rows) > DEFAULT_ROW_LIMIT:
            raw_rows = raw_rows[:DEFAULT_ROW_LIMIT]
            truncated = True
        rows = [{k: _serialize(rec[k]) for k in cols} for rec in raw_rows]
        return QueryResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            notes=[f"executed: {query}"],
        )

    def close(self) -> None:
        self._driver.close()
