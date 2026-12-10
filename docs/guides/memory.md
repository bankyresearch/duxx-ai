# Memory tiers

`MemoryManager` gives agents somewhere to keep information between turns and
sessions. It has five memory tiers and an optional storage backend that
decides where entries live and how they are searched. This guide covers both,
plus the three backends that ship with Duxx AI.

!!! info "Status"
    `memory` is **Stable** with a backend (`InProcessBackend`, `DuxxBackend`).
    The legacy tier classes are kept for backward compatibility.

## Memory is explicit

The agent loop does not read or write memory on its own. You decide what to
store and when to recall it: in your application code, inside a tool, or in
a graph node. A common pattern:

```python
hits = memory.recall(user_message, k=5)
context = "\n".join(f"- {h.content}" for h in hits)
answer = await agent.run(f"Relevant memories:\n{context}\n\nUser: {user_message}")
memory.remember(f"User asked: {user_message}. Answer: {answer}", memory_type="episodic")
```

## The five tiers

| Tier | `memory_type` | Intended for | Legacy class |
|---|---|---|---|
| Working | `"working"` | The current task; short-lived. | `WorkingMemory` (max 50 items, 1-hour TTL, least-recently-used eviction) |
| Episodic | `"episodic"` | What happened: past interactions and results. | `EpisodicMemory` (keyword + recency + importance scoring, optional JSON-lines file) |
| Semantic | `"semantic"` | Facts and domain knowledge. | `SemanticMemory` (key-value with substring search) |
| Procedural | `"procedural"` | How to do things: named step lists. | `ProceduralMemory` |
| Shared | `"shared"` | State shared between agents, with simple locks. | `SharedMemory` |

Each entry is a `MemoryEntry` with `id`, `content`, `memory_type`,
`agent_id`, `timestamp`, `metadata`, `embedding`, `importance` (0 to 1),
`access_count`, `last_accessed` and `ttl` (seconds or `None`).

## The unified API: `remember()` and `recall()`

```python
from duxx_ai import MemoryManager

memory = MemoryManager(agent_id="support")

memory.remember("Customer prefers email over phone", memory_type="semantic", importance=0.8)
memory.remember("Resolved ticket 812 by resetting the password")    # episodic by default

for entry in memory.recall("password reset", k=3):
    print(entry.memory_type, entry.content)
```

`MemoryManager(storage_dir=None, *, backend=None, agent_id="")`:

- `storage_dir`: if set, the legacy episodic tier appends to
  `<storage_dir>/episodic.jsonl`. It is not read back on start-up.
- `backend`: a `MemoryBackend`. When set, `remember()` and `recall()` go
  through it.
- `agent_id`: default owner for entries; override per call.

`remember(content, *, memory_type="episodic", importance=0.5, embedding=None, metadata=None, ttl=None, agent_id=None)`
returns the stored `MemoryEntry`.

`recall(query, *, k=10, memory_type=None, query_embedding=None, agent_id=None)`
returns up to `k` entries, best first.

### Without a backend

`remember()` writes to the matching legacy tier:

- `episodic` goes to `EpisodicMemory.record()`.
- `semantic`, `working` and `shared` use `metadata["key"]` as the key if
  present, otherwise a generated key.
- `procedural` and unknown types are stored in the semantic tier.

`recall()` then searches only the **episodic and semantic** tiers (via
`recall_all()`), ignores `memory_type`, and orders results by importance and
recency. Working, procedural and shared entries are not returned; read them
from the tier objects directly.

### With a backend

Every tier is stored in the backend, `memory_type` and `agent_id` become
filters, and ordering is the backend's own relevance score. This is the
recommended mode.

## Use the tiers directly

The tier objects are always available on the manager and do not use the
backend:

```python
memory = MemoryManager()

memory.working.store("current_task", "Analysing Q4 data")
memory.working.recall("current_task")              # 'Analysing Q4 data'

memory.semantic.store("company_revenue", "Revenue was 10M in 2025")
memory.semantic.search("revenue")                  # list of MemoryEntry

memory.episodic.record("Sent the Q4 report", agent_id="analyst", importance=0.6)
memory.episodic.recall("Q4 report", top_k=5)

memory.procedural.record_procedure("report", [{"step": "gather"}, {"step": "write"}])
memory.procedural.get_procedure("report")

memory.shared.write("project", "Alpha", agent_id="planner")
memory.shared.lock("project", "planner")           # True; other agents now get ValueError on write
memory.shared.read("project")                      # 'Alpha'
memory.shared.unlock("project", "planner")
```

Tier values are strings. Serialise dicts or lists yourself (for example with
`json.dumps`) before storing them.

`memory.auto_store(content, agent_id="", context="task")` picks a tier from
`context`: `"task"` (working), `"result"` (episodic), `"fact"` (semantic) or
`"procedure"` (procedural).

## Storage backends

| Backend | Import | Install | Search | Persistence | Best for |
|---|---|---|---|---|---|
| `InProcessBackend` | `duxx_ai.memory` | built in | Cosine similarity when both sides have embeddings, otherwise keyword + recency + importance | Optional append-only JSON-lines file | Tests, local development, one process |
| `DuxxBackend` | `duxx_ai.memory.storage` | `duxx-ai[duxxdb]` | DuxxDB hybrid recall (vector + keyword), embedding required | `storage="dir:<path>"` | One process that needs fast recall and on-disk storage |
| `DuxxServerBackend` | `duxx_ai.memory.storage` | `duxx-ai[duxxdb-server]` | Server-side `RECALL`; the server embeds | In the `duxx-server` daemon | Several workers sharing memory |

`DuxxBackend` and `DuxxServerBackend` are loaded lazily, so importing
`duxx_ai.memory` never requires their extras.

### InProcessBackend

```python
from duxx_ai.memory import InProcessBackend, MemoryManager

memory = MemoryManager(
    backend=InProcessBackend(storage_path="./memory.jsonl", max_items=1000),
    agent_id="alice",
)
memory.remember("I lost my wallet at the cafe", embedding=embed("I lost my wallet at the cafe"))
memory.recall("wallet", k=3, query_embedding=embed("wallet"))
```

- `storage_path`: each stored entry is appended as one JSON line and the
  file is loaded on start-up. Deletes and evictions are not written to the
  file, so deleted entries come back after a restart.
- `max_items`: per-`memory_type` cap; the least recently accessed entry is
  evicted.
- Entries without an `agent_id` match every agent filter.

### DuxxBackend (embedded DuxxDB)

```python
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxBackend

memory = MemoryManager(
    backend=DuxxBackend(
        dim=1536,                      # must match your embedding model
        storage="dir:./.duxxdb",       # omit (None) for in-memory
        max_memories=100_000,          # optional hard cap, oldest evicted
        embedder=embed,                # optional: str -> list[float]
    ),
    agent_id="alice",
)
```

Every stored entry and every query needs a vector of length `dim`: either
pass `embedding=` / `query_embedding=`, or give the backend an `embedder`.
Otherwise you get `ValueError: embedding not provided ...`. A wrong length
raises `ValueError: embedding has dim N, store expects M`.

`DuxxBackend(*, dim=1536, capacity=100_000, storage=None, max_memories=None, embedder=None)`.

The tested behaviour, using a 16-dimensional toy embedder:

```python
import hashlib


def toy_embed(text: str, dim: int = 16) -> list[float]:
    # Deterministic bag-of-words hashing. Use a real embedding model in practice.
    vec = [0.0] * dim
    for word in text.lower().split():
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return vec


m = MemoryManager(backend=DuxxBackend(dim=16, storage="dir:./.duxxdb_demo", embedder=toy_embed),
                  agent_id="alice")
m.remember("I lost my wallet at the cafe")
m.remember("Order A100 shipped on Monday", memory_type="semantic")
[(h.memory_type, h.content) for h in m.recall("wallet", k=2)]
# [('episodic', 'I lost my wallet at the cafe'), ('semantic', 'Order A100 shipped on Monday')]
[h.content for h in m.recall("wallet", k=2, memory_type="semantic")]
# ['Order A100 shipped on Monday']
```

!!! warning "What survives a restart"
    DuxxDB stores the text, vector and owner key on disk. The rest of each
    `MemoryEntry` (memory type, importance, metadata, TTL, timestamps) is
    kept in a Python dict inside the backend and is lost when the process
    exits. After reopening the same directory, recalled entries come back
    with `memory_type="semantic"` and a `metadata["score"]`, so tier filters
    and TTLs no longer apply to old rows. Keep `memory_type` filters for data
    written in the current process, or store the tier in the text itself.

Other details:

- The `agent_id` (or `"default"`) is the DuxxDB key; recall is scoped to one
  key at a time.
- `delete(id)` removes the local metadata and calls DuxxDB `forget()` when
  the wheel provides it (duxxdb 0.1.2 does).
- `stats()` returns `count` (entries known in this process), `recalls` and
  `rows` (rows in the DuxxDB store).

### DuxxServerBackend (remote duxx-server)

```python
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxServerBackend

backend = DuxxServerBackend(
    "redis://:YOUR_TOKEN@localhost:6379/0?protocol=2",   # placeholder; rediss:// for TLS
    agent_id="alice",
    timeout=5.0,
)
memory = MemoryManager(backend=backend, agent_id="alice")
```

The constructor sends `PING` and raises `ConnectionError` if the server is
unreachable. `remember()` sends `REMEMBER <agent_id> <text>` and `recall()`
sends `RECALL <agent_id> <query> <k>`; the server computes embeddings with
the provider it was started with. Embeddings you pass and the `embedder` and
`dim` arguments are not sent. As with `DuxxBackend`, entry metadata is kept
only in the client process, `delete()` only drops that local metadata, and
`backend.client` gives you the underlying `redis.Redis` client for other
commands. Wiring and limits: [Using DuxxDB](duxxdb.md).

## Write your own backend

Any object with these five methods satisfies the `MemoryBackend` protocol
(checked with `isinstance(obj, MemoryBackend)`):

```python
class MyBackend:
    def store(self, entry) -> str: ...
    def get(self, id: str): ...
    def recall(self, query, *, agent_id=None, memory_type=None, k=10, query_embedding=None) -> list: ...
    def delete(self, id: str) -> bool: ...
    def stats(self) -> dict[str, int]: ...
```

All methods are synchronous.

## See also

- [Using DuxxDB](duxxdb.md)
- [The Duxx Stack](../getting-started/duxx-stack.md)
- [DuxxDB memory primitive](https://duxxdb.readthedocs.io/en/latest/primitives/memory/)
- See the API reference: [Memory](../reference/memory.md)
