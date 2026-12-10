# Using DuxxDB

This guide shows exactly how Duxx AI connects to DuxxDB: the embedded memory
backend, the `duxx-server` memory backend, the trace exporter, and the
server features you reach through a Redis client. It also states what works
with the versions pinned today. For the big picture, read
[The Duxx Stack](../getting-started/duxx-stack.md) first.

## Version compatibility

| Package | Pinned by Duxx AI | Tested with |
|---|---|---|
| `duxxdb` (embedded wheel), via `duxx-ai[duxxdb]` | `>=0.5.0,<0.6` | 0.5.0 |
| `redis` (client for `duxx-server`), via `duxx-ai[duxxdb-server]` | `>=5.0` | redis-py 8.2 against duxx-server 0.5.0 (memory backend and exporter) |

Duxx AI 0.31.0 and earlier pinned `duxxdb>=0.1.1,<0.2.0`. That pin kept
pip on duxxdb 0.1.x, whose recall ignored the agent key.

What this means:

- **Embedded backend (`DuxxBackend`)**: uses `MemoryStore` (`remember`,
  `recall`, `open_at`, `set_max_rows`, `forget`) and is tested against
  duxxdb 0.5.0, including per-agent isolation. The 0.5 floor is what
  scopes recall to one `agent_id`.
- **Server backends (`DuxxServerBackend`, `DuxxExporter`, `self_improving`,
  `debug`)**: depend only on `redis`, so they talk to whatever `duxx-server`
  version you run. They use the commands listed below; check that your
  server supports them in the
  [RESP surface reference](https://duxxdb.readthedocs.io/en/latest/surfaces/resp/).
  CI runs the `DuxxServerBackend` and `DuxxExporter` tests against the
  `ghcr.io/bankyresearch/duxxdb:v0.5.0` image with redis-py 8. Locally they
  run when `DUXX_SERVER_URL` points at a server.

## Embedded DuxxDB memory

Install:

```bash
pip install "duxx-ai[duxxdb]"
```

Wire it in:

```python
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxBackend

memory = MemoryManager(
    backend=DuxxBackend(dim=1536, storage="dir:./.duxxdb", embedder=embed),
    agent_id="alice",
)
memory.remember("I lost my wallet at the cafe")
hits = memory.recall("wallet", k=5)
```

- You supply embeddings: pass an `embedder` function, or `embedding=` and
  `query_embedding=` on each call. `dim` must match.
- `storage="dir:<path>"` creates a directory with the DuxxDB index files
  (`hnsw/`, `tantivy/`, `store.redb`). Omit `storage` for in-memory only.
- `max_memories=N` caps rows; the oldest are evicted.
- Only text, vector and owner key are persisted. Memory type, importance,
  metadata and TTL live in the Python process and are lost on restart.
  Details in [Memory tiers](memory.md#duxxbackend-embedded-duxxdb).
- The wheel is in-process: two Python processes should not open the same
  directory. Use the server for multiple workers.

See the DuxxDB [Python surface](https://duxxdb.readthedocs.io/en/latest/surfaces/python/)
and [memory primitive](https://duxxdb.readthedocs.io/en/latest/primitives/memory/) docs.

## Remote memory with duxx-server

Start a `duxx-server` (see
[DuxxDB installation](https://duxxdb.readthedocs.io/en/latest/getting-started/installation/)),
then:

```bash
pip install "duxx-ai[duxxdb-server]"
```

```python
import os
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxServerBackend

url = os.environ["DUXX_SERVER_URL"]   # e.g. redis://:<token>@duxx-host:6379/0  or rediss://... for TLS
memory = MemoryManager(backend=DuxxServerBackend(url, agent_id="alice"), agent_id="alice")
memory.remember("Customer prefers email")
print([e.content for e in memory.recall("contact preference", k=3)])
```

!!! warning "redis-py 8 needs duxx-server 0.5.1, or `?protocol=2`"
    redis-py 8 negotiates RESP3 by default. duxx-server 0.5.1 and later handle that fully. With an earlier server, append `/0?protocol=2` to the URL, or pass `protocol=2` when you build a `redis.Redis` client yourself:

    - 0.4.x fails the handshake: `ConnectionError: Could not reach duxx-server at ...: 'list' object has no attribute 'get'`.
    - 0.5.0 connects, but any command that replies nil (for example `PROMPT.GET` for a missing prompt) hangs until the socket timeout with `TimeoutError: Timeout reading from ...`. `DuxxServerBackend` and `DuxxExporter` don't send such commands; `self_improving`, `debug` and your own `execute_command` calls can.


| Duxx AI call | RESP command sent |
|---|---|
| `DuxxServerBackend(url)` | `PING` (raises `ConnectionError` on failure) |
| `remember(text)` | `REMEMBER <agent_id> <text>` |
| `recall(query, k)` | `RECALL <agent_id> <query> <k>` (k times 5 when filtering by `memory_type`) |

Limits on this branch:

- The server embeds text itself with the provider configured at server
  start. `dim`, `embedder` and any embeddings you pass are not sent.
- `memory_type`, importance, metadata and TTL are kept only in the client
  process that stored the entry. Other workers see recalled rows as
  `memory_type="semantic"`.
- `delete()` only forgets client-side metadata; there is no row delete
  command. Rely on the server's eviction settings.
- Calls are blocking (synchronous redis-py).
- `agent_id` is sent as the DuxxDB memory key, and duxx-server 0.5.0 and
  later scope `RECALL` to that key, so agents sharing a server do not recall
  each other's memories. duxx-server 0.4.x and earlier searched every key;
  upgrade the server, or run one server per agent or tenant. See
  [Memory](https://duxxdb.readthedocs.io/en/latest/primitives/memory/) in
  the DuxxDB docs.

The authentication token is the password part of the URL. Keep it in an
environment variable or secret store, never in code.

## Export traces to DuxxDB

```python
import os
from duxx_ai import Agent, AgentConfig, Tracer
from duxx_ai.observability.duxx_exporter import DuxxExporter

exporter = DuxxExporter(
    os.environ["DUXX_SERVER_URL"],
    thread_id="user-42-session",   # optional: groups traces of one conversation
    timeout=5.0,
    drop_on_error=True,            # log and drop on errors instead of raising
)
agent = Agent(AgentConfig(name="support"), tracer=Tracer(exporters=[exporter]))
```

When a trace finishes, each span is sent as one `TRACE.RECORD` command with
the trace id, span id, parent id (`-` for the root), name, attributes as JSON
(span events included under `"events"`), start and end time in nanoseconds,
status (`ok` or `error`), kind (`internal`) and thread id. Query them from
any Redis client:

```bash
redis-cli -a "$DUXX_TOKEN" TRACE.GET <trace_id>
redis-cli -a "$DUXX_TOKEN" TRACE.THREAD user-42-session
redis-cli -a "$DUXX_TOKEN" PSUBSCRIBE "trace.*"
```

With `drop_on_error=True`, the first failing span stops the export of the
rest of that trace and logs a warning. More in [Tracing](tracing.md) and the
DuxxDB [traces primitive](https://duxxdb.readthedocs.io/en/latest/primitives/traces/).

## Prompts, evaluation and replay

Two Duxx AI modules are built on DuxxDB server primitives. Both take a
`redis.Redis` client you create:

| Module | Commands used | Guide |
|---|---|---|
| `duxx_ai.self_improving` | `PROMPT.PUT`, `PROMPT.GET`, `PROMPT.TAG`, `PROMPT.UNTAG`, `EVAL.START`, `EVAL.SCORE`, `EVAL.SCORES`, `EVAL.CLUSTER_FAILURES` | [Self-improving loop](self-improving.md) |
| `duxx_ai.debug` | `REPLAY.CAPTURE`, `REPLAY.RECORD`, `REPLAY.START`, `REPLAY.STEP`, `REPLAY.COMPLETE`, `REPLAY.DIFF`, `REPLAY.GET_RUN`, `REPLAY.GET_SESSION` | [Trace replay debugger](debug-replay.md) |

DuxxDB references: [prompts](https://duxxdb.readthedocs.io/en/latest/primitives/prompts/),
[eval](https://duxxdb.readthedocs.io/en/latest/primitives/eval/).

## Server features without a Python wrapper

Datasets, the cost ledger and other server primitives have no Duxx AI
wrapper yet (a facade is planned for 0.32). Call them directly:

```python
import os
import redis

client = redis.Redis.from_url(os.environ["DUXX_SERVER_URL"], decode_responses=True)
version = client.execute_command("PROMPT.PUT", "support-greeting", "Hello, how can I help?")
client.execute_command("PROMPT.TAG", "support-greeting", str(version), "prod")
```

`DuxxServerBackend.client` and `DuxxExporter.client` expose the same kind of
client if you already have one. Command names and arguments are documented
in the [RESP surface reference](https://duxxdb.readthedocs.io/en/latest/surfaces/resp/).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImportError: DuxxBackend requires the 'duxxdb' package` | `pip install "duxx-ai[duxxdb]"`. |
| `ImportError: ... requires the 'redis' package` | `pip install "duxx-ai[duxxdb-server]"`. |
| `ConnectionError: ... 'list' object has no attribute 'get'` | redis-py 8 against a duxx-server 0.4.x, which doesn't answer `HELLO 3`. Upgrade the server, or add `/0?protocol=2` to the URL. |
| `TimeoutError: Timeout reading from ...` on some commands | redis-py 8 against duxx-server 0.5.0, which sends nil replies in a form RESP3 clients can't read. Upgrade the server to 0.5.1, or add `/0?protocol=2` to the URL. |
| `ConnectionError: Could not reach duxx-server at ...` | Server not running, wrong host/port, TLS mismatch (`redis://` vs `rediss://`) or wrong token. |
| `ValueError: embedding has dim ...` | Your embedder's output length differs from `dim`. |
| Recalled entries have the wrong `memory_type` after restart | Expected: tier metadata is not persisted (see above). |

More in [Troubleshooting](../operations/troubleshooting.md).
