# The Duxx Stack

Duxx AI and DuxxDB are two halves of one stack. This page explains what each
half does, which parts of DuxxDB Duxx AI uses today, and when you need DuxxDB
at all.

## Two layers

```mermaid
flowchart TB
    subgraph PY["Duxx AI (Python, this project)"]
        A[Agents and tools]
        G[Graphs and crews]
        M[MemoryManager]
        T[Tracer]
        S[self_improving]
        D[debug]
    end
    subgraph DB["DuxxDB (Rust engine)"]
        E[Embedded wheel: duxxdb.MemoryStore]
        R[duxx-server daemon: RESP protocol]
    end
    M -->|DuxxBackend| E
    M -->|DuxxServerBackend| R
    T -->|DuxxExporter: TRACE.RECORD| R
    S -->|PROMPT.* and EVAL.*| R
    D -->|REPLAY.*| R
```

- **Duxx AI** is the code your agent runs in: agents, tools, graphs, crews,
  guardrails, routing, tracing.
- **DuxxDB** is a storage and retrieval engine written in Rust. It ships as a
  Python wheel you embed in-process (`duxxdb`) and as a network daemon
  (`duxx-server`) that speaks the Redis wire protocol (RESP). See the
  [DuxxDB documentation](https://duxxdb.readthedocs.io/en/latest/).

The two projects ship and version independently. Duxx AI works without
DuxxDB: by default memory lives in Python dictionaries and traces stay in
process.

## What Duxx AI uses from DuxxDB

| Duxx AI feature | DuxxDB surface | How it connects | Install |
|---|---|---|---|
| `DuxxBackend` memory backend | Embedded `duxxdb.MemoryStore` (vector + keyword recall, persistence) | In-process wheel | `duxx-ai[duxxdb]` |
| `DuxxServerBackend` memory backend | `REMEMBER` / `RECALL` commands | RESP over TCP via `redis-py` | `duxx-ai[duxxdb-server]` |
| `DuxxExporter` trace exporter | `TRACE.RECORD` | RESP via `redis-py` | `duxx-ai[duxxdb-server]` |
| `duxx_ai.self_improving` | `PROMPT.*`, `EVAL.*` | You pass a `redis.Redis` client | `duxx-ai[duxxdb-server]` |
| `duxx_ai.debug` replay debugger | `REPLAY.*` | You pass a `redis.Redis` client | `duxx-ai[duxxdb-server]` |

DuxxDB's server has more primitives (datasets, cost ledger, more trace
queries). Duxx AI has no Python wrapper for those yet; call them with
`client.execute_command(...)` on a `redis.Redis` client. The command
reference is in the DuxxDB docs.

## Choose a setup

| You want | Use |
|---|---|
| A script or notebook, nothing persistent | Duxx AI alone. Default in-process memory. |
| One process with vector recall that survives restarts | `pip install "duxx-ai[duxxdb]"` and `DuxxBackend(storage="dir:./data")`. |
| Several workers sharing memory and traces | Run `duxx-server`, `pip install "duxx-ai[duxxdb-server]"`, use `DuxxServerBackend` and `DuxxExporter`. |
| Prompt versioning, continuous evaluation, replay | A `duxx-server` daemon plus `self_improving` / `debug`. |

!!! note "DuxxDB versions"
    The `duxxdb` extra installs duxxdb 0.5.x, which scopes recall to the
    agent key. The server backends only need `redis`. Run duxx-server 0.5.0
    or later so that recall is scoped per agent, and 0.5.1 or later to use
    redis-py 8 without `?protocol=2` in the URL. See
    [Using DuxxDB](../guides/duxxdb.md#version-compatibility).

## A minimal end-to-end example

Embedded memory, no server needed. `embed()` stands for any function that
returns a vector of the configured dimension:

```python
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxBackend

memory = MemoryManager(
    backend=DuxxBackend(dim=1536, storage="dir:./.duxxdb", embedder=embed),
    agent_id="alice",
)
memory.remember("I lost my wallet at the cafe")
print([e.content for e in memory.recall("wallet", k=3)])
```

With a server (start `duxx-server` first, see the DuxxDB installation guide):

```python
from duxx_ai import MemoryManager, Tracer
from duxx_ai.memory.storage import DuxxServerBackend
from duxx_ai.observability.duxx_exporter import DuxxExporter

url = "redis://:YOUR_TOKEN@localhost:6379/0"   # placeholder token
memory = MemoryManager(backend=DuxxServerBackend(url), agent_id="alice")
tracer = Tracer(exporters=[DuxxExporter(url, thread_id="session-42")])
```

The full wiring, including limits, is on [Using DuxxDB](../guides/duxxdb.md).

## DuxxDB documentation

- [DuxxDB overview](https://duxxdb.readthedocs.io/en/latest/)
- [Installing DuxxDB and duxx-server](https://duxxdb.readthedocs.io/en/latest/getting-started/installation/)
- [Memory primitive](https://duxxdb.readthedocs.io/en/latest/primitives/memory/)
- [Traces primitive](https://duxxdb.readthedocs.io/en/latest/primitives/traces/)
- [Prompts primitive](https://duxxdb.readthedocs.io/en/latest/primitives/prompts/)
- [Eval primitive](https://duxxdb.readthedocs.io/en/latest/primitives/eval/)
- [Python surface (embedded wheel)](https://duxxdb.readthedocs.io/en/latest/surfaces/python/)
- [RESP surface (duxx-server)](https://duxxdb.readthedocs.io/en/latest/surfaces/resp/)
