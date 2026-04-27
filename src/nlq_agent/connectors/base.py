"""Connector ABC. Adding a new DB = subclass + register in factory.KIND_REGISTRY."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool = False
    notes: list[str] = field(default_factory=list)


class Connector(ABC):
    kind: str
    name: str

    @abstractmethod
    def get_schema(self) -> str:
        """Human-readable schema summary that the LLM can read."""

    @abstractmethod
    def list_entities(self) -> list[str]:
        """Tables (SQL) or labels (graph)."""

    @abstractmethod
    def run_query(self, query: str) -> QueryResult:
        """Execute a read-only query."""

    def close(self) -> None:  # default no-op
        return None
