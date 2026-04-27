# NL → Query Agent

A local ReAct agent that turns natural-language questions into **read-only**
SQL or Cypher and executes them against a configured database.

- **Frameworks**: LangChain + LangGraph (`create_react_agent`)
- **LLM**: any Ollama model (default `qwen2.5-coder:7b`)
- **Databases**: PostgreSQL, MySQL, Neo4j (extensible — add a connector + a YAML entry)
- **UI**: Streamlit chat with a per-session DB picker
- **Safety**: SQL parsed by `sqlglot` (only `SELECT`/`WITH`, auto `LIMIT`); Cypher rejects write keywords.

## Layout

```
src/nlq_agent/
├── config.py              # .env + connections.yaml -> ConnectionSpec
├── connectors/
│   ├── base.py            # Connector ABC + QueryResult
│   ├── sql.py             # Postgres + MySQL via SQLAlchemy
│   ├── neo4j.py           # Neo4j via official driver
│   └── factory.py         # KIND_REGISTRY -> add new DBs here
├── safety.py              # read-only guardrails
├── tools.py               # StructuredTools bound to a Connector
├── agent.py               # build_agent(connector, model)
└── ui/app.py              # Streamlit chat
```

## Setup

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Pull the model + run Ollama
ollama pull qwen2.5-coder:7b
ollama serve   # leave running

# 3. Configure
cp .env.example .env                          # fill DSNs / Neo4j creds
cp connections.example.yaml connections.yaml  # name your connections
```

## Run

```bash
streamlit run src/nlq_agent/ui/app.py
# or, after `pip install -e .`:
nlq-ui
```

Pick a connection from the sidebar, ask a question, and the agent will:
1. Inspect the schema (`get_schema` / `get_graph_schema`)
2. Generate one read-only query
3. Execute it (rejected if it tries to write)
4. Reply with the answer + the query it ran

## Adding a new database

1. Subclass `Connector` in `src/nlq_agent/connectors/<your_db>.py`.
2. Register it in `connectors/factory.py::KIND_REGISTRY`.
3. Add a discriminator to `config.py` (new `Spec` model under the `ConnectionSpec` union).
4. Bind tools for it in `tools.py::build_tools` (or reuse an existing tool set if the
   query language matches).
5. Reference it in `connections.yaml`.

## Notes / out of scope

- Read-only by design. To allow writes you would need to relax `safety.py` — not
  recommended without a confirmation step.
- One DB per chat turn (selected in the sidebar). No cross-DB joins.
- Neo4j results are rendered as a flat table in v1; graph viz is a TODO.
