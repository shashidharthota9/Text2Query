"""SQL connector for PostgreSQL and MySQL."""

from __future__ import annotations

from typing import Any

from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ..safety import ensure_safe_sql
from .base import Connector, QueryResult

_DIALECT_BY_KIND = {"postgres": "postgres", "mysql": "mysql"}


class SQLConnector(Connector):
    def __init__(self, name: str, kind: str, dsn: str):
        if kind not in _DIALECT_BY_KIND:
            raise ValueError(f"SQLConnector does not support kind={kind}")
        self.name = name
        self.kind = kind
        self._engine: Engine = create_engine(dsn, pool_pre_ping=True)
        self._db = SQLDatabase(engine=self._engine, sample_rows_in_table_info=3)

    @property
    def dialect(self) -> str:
        return _DIALECT_BY_KIND[self.kind]

    def get_schema(self) -> str:
        return self._db.get_table_info()

    def get_schema_for(self, tables: list[str]) -> str:
        return self._db.get_table_info(table_names=tables)

    def list_entities(self) -> list[str]:
        return sorted(self._db.get_usable_table_names())

    def run_query(self, query: str) -> QueryResult:
        safe = ensure_safe_sql(query, dialect=self.dialect)
        with self._engine.connect() as conn:
            result = conn.execute(text(safe))
            cols = list(result.keys())
            rows: list[dict[str, Any]] = [dict(r._mapping) for r in result]
        return QueryResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=False,
            notes=[f"executed: {safe}"],
        )

    def close(self) -> None:
        self._engine.dispose()
