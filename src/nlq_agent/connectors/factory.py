"""Build a Connector from a ConnectionSpec. Add new DBs by extending KIND_REGISTRY."""

from __future__ import annotations

from typing import Callable

from ..config import ConnectionSpec, MySQLSpec, Neo4jSpec, PostgresSpec, env_or_die
from .base import Connector
from .neo4j import Neo4jConnector
from .sql import SQLConnector


def _build_postgres(spec: PostgresSpec) -> Connector:
    return SQLConnector(name=spec.name, kind="postgres", dsn=env_or_die(spec.dsn_env))


def _build_mysql(spec: MySQLSpec) -> Connector:
    return SQLConnector(name=spec.name, kind="mysql", dsn=env_or_die(spec.dsn_env))


def _build_neo4j(spec: Neo4jSpec) -> Connector:
    return Neo4jConnector(
        name=spec.name,
        uri=env_or_die(spec.uri_env),
        user=env_or_die(spec.user_env),
        password=env_or_die(spec.password_env),
        database=spec.database,
    )


KIND_REGISTRY: dict[str, Callable[[ConnectionSpec], Connector]] = {
    "postgres": _build_postgres,  # type: ignore[dict-item]
    "mysql": _build_mysql,  # type: ignore[dict-item]
    "neo4j": _build_neo4j,  # type: ignore[dict-item]
}


def build_connector(spec: ConnectionSpec) -> Connector:
    builder = KIND_REGISTRY.get(spec.kind)
    if builder is None:
        raise ValueError(f"No connector registered for kind={spec.kind!r}")
    return builder(spec)
