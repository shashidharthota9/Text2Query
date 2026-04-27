"""Load environment + connection registry into typed specs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Union

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class _Base(BaseModel):
    name: str
    kind: str


class PostgresSpec(_Base):
    kind: Literal["postgres"]
    dsn_env: str


class MySQLSpec(_Base):
    kind: Literal["mysql"]
    dsn_env: str


class Neo4jSpec(_Base):
    kind: Literal["neo4j"]
    uri_env: str
    user_env: str
    password_env: str
    database: str = "neo4j"


ConnectionSpec = Annotated[
    Union[PostgresSpec, MySQLSpec, Neo4jSpec],
    Field(discriminator="kind"),
]


class Registry(BaseModel):
    connections: list[ConnectionSpec]


class Settings(BaseModel):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    connections_file: Path = Path("connections.yaml")


def load_settings() -> Settings:
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
        connections_file=Path(os.getenv("CONNECTIONS_FILE", "connections.yaml")),
    )


def load_registry(path: Path | None = None) -> Registry:
    settings = load_settings()
    target = path or settings.connections_file
    if not target.exists():
        raise FileNotFoundError(
            f"Connection registry not found at {target}. "
            "Copy connections.example.yaml -> connections.yaml and edit."
        )
    raw = yaml.safe_load(target.read_text())
    try:
        return Registry.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid connections.yaml: {exc}") from exc


def env_or_die(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Required env var {name} is not set (check your .env)")
    return val
