# Graphs

Use a graph when a task has a fixed shape: steps that run in order, branch on a
condition, fan out and merge, or pause for a person to approve. Each step is a
Python function (which may call an [agent](agents.md), a [tool](tools.md) or
anything else); the graph decides which step runs next and carries a shared
state between them.

Duxx AI ships two graph engines:

| Engine | Module | State | Best for |
|---|---|---|---|
| `Graph` | `duxx_ai.orchestration.graph` | A `GraphState` object with a free-form `data` dict | DAG workflows with conditional routing, parallel branches, map-reduce, human approval steps and checkpoint replay |
| `FlowGraph` | `duxx_ai.orchestration.state_graph` | A plain `dict`, optionally described by a `TypedDict` schema | Typed-state flows where nodes return partial updates, with `Route` jumps, `interrupt()` pauses, streaming and pluggable snapshot stores |

!!! warning "Beta"
    `orchestration.graph` is **Beta**: it works and is covered by tests, but
    the API may change before 1.0. `FlowGraph` lives alongside it with the same
    maturity. Read the [Known limitations](#known-limitations) section before
    relying on parallel branches, loops or reducers.

!!! note "Import paths"
    `duxx_ai.orchestration` has an empty `__init__.py`, so
    `from duxx_ai.orchestration import Graph` fails. Import from the package
    root (`from duxx_ai import Graph`) or from the module
    (`from duxx_ai.orchestration.graph import Graph`). `FlowGraph` is only
    available from `duxx_ai.orchestration.state_graph`.

All examples on this page use plain Python functions, need no API key, and were
run against duxx-ai 0.31.0. The printed output is the real output.

## Build your first graph

A `Graph` starts with two built-in nodes, `__start__` and `__end__`. You add
your own nodes, connect them with edges, and mark where execution enters and
leaves.

Node handlers must be `async` functions that take a `GraphState`. A handler can
either mutate and return the state, or return any other value, which is stored
under `state.data[<node_id>]`.

```python
import asyncio
from duxx_ai import Graph
from duxx_ai.orchestration.graph import GraphState


async def classify(state: GraphState) -> GraphState:
    text = state.get("text", "")
    state.set("label", "long" if len(text) > 20 else "short")
    return state


async def summarize(state: GraphState) -> GraphState:
    state.set("result", state.get("text")[:20] + "...")
    return state


async def echo(state: GraphState) -> GraphState:
    state.set("result", state.get("text"))
    return state


def route(state: GraphState) -> str:
    return state.get("label")


graph = Graph("triage")
graph.add_node("classify", classify)
graph.add_node("summarize", summarize)
graph.add_node("echo", echo)

graph.set_entry_point("classify")
graph.add_conditional_edge("classify", route, {"long": "summarize", "short": "echo"})
graph.set_exit_point("summarize")
graph.set_exit_point("echo")


async def main():
    for text in ["hello", "a much longer piece of text to shorten"]:
        state = await graph.run({"text": text})
        print(state.status, "|", state.data["result"], "|", state.history)


asyncio.run(main())
```

Output:

```text
completed | hello | ['classify', '_cond_classify_1785019969312', 'echo']
completed | a much longer piece ... | ['classify', '_cond_classify_1785019969312', 'summarize']
```

```mermaid
graph LR
    S((__start__)) --> classify
    classify --> C{route}
    C -->|long| summarize
    C -->|short| echo
    summarize --> E((__end__))
    echo --> E
```

!!! tip "Always set an entry point"
    `run()` starts at `__start__` and follows its outgoing edges. If you never
    call `set_entry_point()` (or `add_edge("__start__", ...)`), the graph
    finishes immediately with status `completed` and runs nothing.

### What `run()` returns

`await graph.run(initial_state=None)` returns a `GraphState` with these fields:

| Field | Type | Meaning |
|---|---|---|
| `data` | `dict` | The shared state. Read with `state.get(key, default)`, write with `state.set(key, value)`. |
| `status` | `str` | `"running"`, `"completed"`, `"interrupted"` or `"error"` |
| `history` | `list[str]` | Node IDs in execution order (includes generated conditional-node IDs) |
| `current_node` | `str` | Last node visited |
| `iteration` | `int` | Loop iterations used; execution stops at `graph.max_iterations` (default `50`) |

If an edge points at a node ID that does not exist, `status` becomes `"error"`
and `data["error"]` holds the message.

## Graph building API

| Method | Signature | Notes |
|---|---|---|
| `add_node` | `add_node(node_id, handler=None, node_type=NodeType.AGENT, **config)` | Extra keyword arguments are stored in `node.config` (for example `prompt=` on a human node). Pass `node_type` as a `NodeType` member or its lowercase value (`"human"`); `"HUMAN"` fails validation. |
| `add_edge` | `add_edge(source, target, condition=None, priority=0, allow_cycle=False)` | Raises `ValueError` if the edge would create a cycle, unless `allow_cycle=True`. Higher `priority` edges are evaluated first. |
| `set_entry_point` | `set_entry_point(node_id)` | Same as `add_edge("__start__", node_id)` |
| `set_exit_point` | `set_exit_point(node_id)` | Same as `add_edge(node_id, "__end__")` |
| `add_conditional_edge` | `add_conditional_edge(source, condition_fn, path_map=None)` | `condition_fn(state)` (sync or async) returns a key; `path_map` maps keys to node IDs. |
| `set_state_reducer` | `set_state_reducer(key, reducer)` | Controls how parallel branches merge `key`. |
| `add_map_reduce_node` | `add_map_reduce_node(node_id, map_handler, reduce_handler=None, items_key="items", result_key=None, max_concurrency=10)` | Fan out over a list in state. |
| `add_subgraph` | `add_subgraph(node_id, subgraph, input_mapping=None, output_mapping=None, isolated=True)` | Run another `Graph` as one node. |
| `add_deferred_node` | `add_deferred_node(node_id, handler, wait_for=None)` | Handler only runs once every node in `wait_for` is in `state.history`. |
| `visualize` | `visualize() -> str` | Text listing of all edges. |

`NodeType` values: `AGENT`, `TOOL`, `CONDITIONAL`, `PARALLEL`, `HUMAN`,
`MAP_REDUCE`, `START`, `END`. Only `HUMAN`, `CONDITIONAL` and `MAP_REDUCE`
change how the engine treats a node; the others are labels.

### Conditions on plain edges

Instead of a routing function you can attach an `EdgeCondition` to an edge.
It compares `state.data[key]` with `value`:

```python
from duxx_ai.orchestration.graph import EdgeCondition

graph.add_edge("classify", "simple", condition=EdgeCondition(key="category", value="simple"))
graph.add_edge("classify", "complex", condition=EdgeCondition(key="category", value="complex"))
```

`operator` is one of `"eq"` (default), `"neq"`, `"gt"`, `"lt"`, `"contains"`
or `"exists"`.

`add_conditional_edge` is built on the same mechanism: it inserts a hidden
`CONDITIONAL` node (ID `_cond_<source>_<number>`) that writes the chosen target
into `state.data["_next_node"]`. If `condition_fn` returns a key that is not in
`path_map`, no edge matches and the graph ends with status `completed`.

## Pause for human approval

Add a node with `node_type=NodeType.HUMAN`. When execution reaches it, the
graph saves a checkpoint and raises `GraphInterrupt`. Call `resume()` with the
human's input; it is merged into state, the human node's handler runs, and the
graph continues.

```python
import asyncio
from duxx_ai import Graph, GraphInterrupt
from duxx_ai.orchestration.graph import GraphState, NodeType


async def draft(state: GraphState) -> GraphState:
    state.set("draft", f"Reply to: {state.get('ticket')}")
    return state


async def review(state: GraphState) -> GraphState:
    # Runs on resume, after the human input has been merged into state.
    state.set("reviewed", True)
    return state


async def send(state: GraphState) -> GraphState:
    state.set("sent", state.get("approved", False))
    return state


graph = Graph("approval")
graph.add_node("draft", draft)
graph.add_node("review", review, node_type=NodeType.HUMAN, prompt="Approve this reply?")
graph.add_node("send", send)
graph.set_entry_point("draft")
graph.add_edge("draft", "review")
graph.add_edge("review", "send")
graph.set_exit_point("send")


async def main():
    try:
        await graph.run({"ticket": "Refund for order 42"})
    except GraphInterrupt as exc:
        print("paused at:", exc.node_id, "| prompt:", exc.prompt)

    state = await graph.resume(human_input={"approved": True})
    print(state.status, state.data)


asyncio.run(main())
```

Output:

```text
paused at: review | prompt: Approve this reply?
completed {'ticket': 'Refund for order 42', 'draft': 'Reply to: Refund for order 42', 'approved': True, 'reviewed': True, 'sent': True}
```

`GraphInterrupt` carries `node_id`, `prompt` and `metadata` (the node's
`config`). `resume(checkpoint_index=-1, human_input=None)` resumes from the
latest checkpoint by default.

You can also pause from inside any handler with
`duxx_ai.orchestration.graph.interrupt(value)`, which raises `GraphInterrupt`
with `node_id="__interrupt__"`. On `resume()`, the graph re-runs that node with
the human input merged into state, so the handler must check state before
calling `interrupt()` again. This only works if at least one node ran before
the interrupt; if the very first node interrupts there is no checkpoint and
`resume()` raises `ValueError("No checkpoints available to resume from")`.

!!! note "The graph object holds the paused run"
    Interrupt and resume state lives in `graph.checkpoints` on the `Graph`
    instance. To survive a process restart, persist it with
    `save_checkpoints(path)` and restore with `load_checkpoints(path)` (JSON;
    state values must be JSON-serialisable or they are stored as strings).

## Run branches in parallel and merge them

When a node has several unconditional outgoing edges, the targets run
concurrently with `asyncio.gather`, each on a copy of the state. Their results
are merged key by key. By default the last branch wins; register a reducer to
combine values instead.

```python
import asyncio
from duxx_ai import Graph, append_reducer, sum_reducer
from duxx_ai.orchestration.graph import GraphState


async def fan_out(state: GraphState) -> GraphState:
    return state


async def search_web(state: GraphState) -> GraphState:
    state.set("sources", ["web"])
    state.set("cost", 2)
    return state


async def search_docs(state: GraphState) -> GraphState:
    state.set("sources", ["docs"])
    state.set("cost", 1)
    return state


async def merge(state: GraphState) -> GraphState:
    return state  # pass-through fan-in node (see note below)


async def report(state: GraphState) -> GraphState:
    state.set("report", f"{len(state.get('sources'))} sources, cost {state.get('cost')}")
    return state


graph = Graph("research")
for name, fn in [("fan_out", fan_out), ("search_web", search_web),
                 ("search_docs", search_docs), ("merge", merge), ("report", report)]:
    graph.add_node(name, fn)

graph.set_entry_point("fan_out")
graph.add_edge("fan_out", "search_web")
graph.add_edge("fan_out", "search_docs")
graph.add_edge("search_web", "merge")
graph.add_edge("search_docs", "merge")
graph.add_edge("merge", "report")
graph.set_exit_point("report")

graph.set_state_reducer("sources", append_reducer)
graph.set_state_reducer("cost", sum_reducer)


async def main():
    state = await graph.run({"sources": [], "cost": 0})
    print(state.data)
    print(state.history)


asyncio.run(main())
```

Output:

```text
{'sources': ['web', 'docs'], 'cost': 3, 'report': '2 sources, cost 3'}
['fan_out', 'search_web', 'search_docs', 'report']
```

Built-in reducers (all importable from `duxx_ai` or
`duxx_ai.orchestration.graph`):

| Reducer | Behaviour |
|---|---|
| `replace_reducer` | Last write wins (the default when no reducer is set). Module import only. |
| `append_reducer` | Appends to a list; list values are concatenated. |
| `sum_reducer` | Adds numbers, treating `None` as `0`. |
| `merge_dict_reducer` | Shallow-merges two dicts (`dict.update`). |

A reducer is any `fn(current, incoming) -> merged`.

!!! warning "The fan-in node is skipped"
    Notice that `merge` is missing from `history`. After a parallel step the
    engine moves to the shared successor but does not execute it; it continues
    with that node's outgoing edges. Use a pass-through node (as above) as the
    fan-in point, and put real work in the node after it. When branches lead to
    different successors, only the alphabetically first one is followed.

## Fan out over a list (map-reduce)

`add_map_reduce_node` runs `map_handler(item, index)` for every item in
`state.data[items_key]` (at most `max_concurrency` at a time) and stores the
result, or `reduce_handler(results)` if given, under `result_key` (default
`"<node_id>_results"`).

```python
import asyncio
from duxx_ai import Graph


async def score(item, index):
    return len(item)


async def total(results):
    return sum(results)


graph = Graph("scoring")
graph.add_map_reduce_node(
    "score_all", score, total,
    items_key="docs", result_key="total_chars", max_concurrency=4,
)
graph.set_entry_point("score_all")
graph.set_exit_point("score_all")


async def main():
    state = await graph.run({"docs": ["alpha", "beta", "gamma"]})
    print(state.data)

    async for event in graph.stream({"docs": ["a", "bb"]}, mode="updates"):
        print(event)

    for cp in graph.list_checkpoints():
        print(cp)


asyncio.run(main())
```

Output:

```text
{'docs': ['alpha', 'beta', 'gamma'], 'total_chars': 14}
{'type': 'updates', 'node': 'score_all', 'changes': {'total_chars': 3}}
{'type': 'complete', 'status': 'completed', 'final_state': {'docs': ['a', 'bb'], 'total_chars': 3}}
{'index': 0, 'node': 'score_all', 'iteration': 1, 'status': 'running', 'keys': ['docs', 'total_chars']}
{'index': 1, 'node': 'score_all', 'iteration': 1, 'status': 'running', 'keys': ['docs', 'total_chars']}
```

## Stream progress

`graph.stream(initial_state=None, mode="updates")` is an async generator. It
yields one event per executed node, then a final
`{"type": "complete", "status": ..., "final_state": {...}}` event.

| `mode` | Event per node |
|---|---|
| `"updates"` | `{"type": "updates", "node", "changes"}` — only keys whose value changed |
| `"values"` | `{"type": "values", "node", "state"}` — the full `data` dict |
| `"debug"` | `{"type": "debug", "node", "node_type", "duration_ms", "changes", "full_state", "iteration"}` |

When a `HUMAN` node is reached, `stream()` yields
`{"type": "interrupt", "node", "state"}` and stops instead of raising. Note
that `stream()` runs nodes one at a time: it does not run parallel branches
(only the first matching edge is followed).

## Checkpoints, replay and fork

Every step appends a copy of the state to `graph.checkpoints`. Checkpoints
accumulate across `run()` and `stream()` calls on the same `Graph` instance, as
the output above shows.

| Method | What it does |
|---|---|
| `list_checkpoints()` | Summary dicts: `index`, `node`, `iteration`, `status`, `keys` |
| `get_checkpoint(index=-1)` | A copy of one checkpoint, or `None` |
| `save_checkpoints(path)` / `load_checkpoints(path)` | Write/read all checkpoints as JSON; return the count |
| `await replay(from_checkpoint=0)` | Re-run from a checkpoint; returns the list of states. Original checkpoints are restored afterwards. |
| `await fork(checkpoint_index, state_overrides)` | Re-run from a checkpoint with some state changed. Fork checkpoints are appended with `data["__forked_from__"]` set. |
| `get_state(config=None)` | Latest checkpoint, or the one at `config["configurable"]["checkpoint_id"]` (an `int`) |
| `get_state_history()` | All checkpoints, newest first |
| `enable_node_caching()` / `clear_cache()` | Present, but see [Known limitations](#known-limitations) |

## Compose graphs

`add_subgraph(node_id, subgraph, input_mapping=None, output_mapping=None, isolated=True)`
runs another `Graph` as a single node.

- `input_mapping` maps parent keys to subgraph keys.
- `output_mapping` maps subgraph keys back to parent keys.
- With `isolated=True` (default) the subgraph only sees mapped inputs. With
  `isolated=False` it receives a copy of the whole parent state, and if there
  is no `output_mapping`, all subgraph results are merged back.
- The subgraph's final status is written to `state.data["<node_id>_status"]`.

## Use an agent as a node

A node handler can call anything, including an [Agent](agents.md):

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.llm import LLMConfig

writer = Agent(config=AgentConfig(
    name="writer",
    system_prompt="Write a one-paragraph summary.",
    llm=LLMConfig(provider="openai", model="gpt-4o-mini"),  # reads OPENAI_API_KEY
))


async def write_summary(state):
    state.set("summary", await writer.run(state.get("text")))
    return state


graph.add_node("write_summary", write_summary)
```

## FlowGraph: typed state

`FlowGraph` takes a different approach: the state is a plain dict, nodes
receive that dict and **return a partial update** (a dict), and the compiled
flow keeps state in per-key *channels*. Handlers may be sync or async.

```python
import asyncio
from typing import TypedDict

from duxx_ai.orchestration.state_graph import (
    ENTRY, EXIT, EventMode, FlowGraph, FlowPause, Route, interrupt,
)


class TicketState(TypedDict):
    text: str
    priority: str
    status: str


def triage(state):
    if "urgent" in state["text"].lower():
        return Route(update={"priority": "high"}, goto="escalate")
    return {"priority": "normal"}


def answer(state):
    return {"status": "answered"}


def escalate(state):
    if state.get("approved") is None:
        interrupt({"question": "Escalate to on-call?", "text": state["text"]})
    return {"status": "escalated" if state["approved"] else "queued"}


def build():
    g = FlowGraph(TicketState, name="tickets")
    g.add_node("triage", triage)
    g.add_node("answer", answer)
    g.add_node("escalate", escalate)
    g.add_edge(ENTRY, "triage")
    g.add_edge("triage", "answer")
    g.add_edge("answer", EXIT)
    g.add_edge("escalate", EXIT)
    return g


async def main():
    normal = build().compile()
    print(await normal.invoke({"text": "How do I reset my password?"}))

    flow = build().compile()
    try:
        await flow.invoke({"text": "URGENT: site is down"})
    except FlowPause as pause:
        print("paused:", pause.value)
    print(await flow.resume({"approved": True}))

    async for event in build().compile().stream(
        {"text": "billing question"}, stream_mode=EventMode.UPDATES
    ):
        print(event.mode.value, event.node, event.data)

    print(build().compile().get_graph().to_mermaid())


asyncio.run(main())
```

Output:

```text
{'text': 'How do I reset my password?', 'priority': 'normal', 'status': 'answered'}
paused: {'question': 'Escalate to on-call?', 'text': 'URGENT: site is down'}
{'text': 'URGENT: site is down', 'priority': 'high', 'status': 'escalated', 'approved': True}
updates triage {'priority': 'normal'}
updates answer {'status': 'answered'}
graph TD
    __entry__ --> triage
    triage --> answer
    answer --> EXIT_NODE([End])
    escalate --> EXIT_NODE([End])
```

### FlowGraph building API

| Method | Notes |
|---|---|
| `FlowGraph(state_schema=None, *, name="graph")` | `state_schema` is usually a `TypedDict`; keys not in the schema are still accepted. |
| `add_node(node_id, handler=None, *, retry=None, cache=None, metadata=None)` | `retry` is a `RetryStrategy`, `cache` a `CacheStrategy`. |
| `add_edge(source, target)` | Use the constants `ENTRY` (`"__entry__"`) and `EXIT` (`"__exit__"`). There are no `START`/`END` constants. |
| `add_conditional_edges(source, path, path_map=None)` | `path(state)` returns a node ID, a key in `path_map`, a list of them, or a list of `Dispatch` objects. |
| `add_sequence(node_ids)` | Chains `a -> b -> c`. |
| `set_entry_point(node_id)` | Same effect as `add_edge(ENTRY, node_id)`. If no entry is defined, the first added node is used. |
| `compile(checkpointer=None, interrupt_before=None, interrupt_after=None)` | Returns a `CompiledFlow`. The default checkpointer is `MemorySnapshotStore()`. |

### What a node can return

| Return value | Effect |
|---|---|
| `dict` | Partial state update, written through the channels |
| `Route(update=None, goto=None)` | Apply `update`, then jump to `goto` (a node ID or list of IDs) instead of following static edges |
| `list[Dispatch]` | For each `Dispatch(node, arg)`: if `arg` is a dict it is written into the shared state, and `node` is queued |
| `Override(value)` as a dict value | Sets a key directly, bypassing its reducer |
| anything else | Ignored (no update) |

`Route` also has a `resume` field, which the engine currently ignores.

### Run a compiled flow

`CompiledFlow` methods (all async except `get_graph`):

| Method | Notes |
|---|---|
| `invoke(input_data, config=None) -> dict` | Runs to completion and returns the final state. |
| `stream(input_data, config=None, stream_mode=EventMode.VALUES)` | Yields `FlowEvent(mode, node, data, timestamp)`. `stream_mode` may be one `EventMode` or a list. `VALUES`, `UPDATES`, `MESSAGES` (last item of `state["messages"]`) and `DEBUG` are produced; `TASKS` and `CUSTOM` exist in the enum but nothing emits them. |
| `resume(input_data) -> dict` | Takes the latest snapshot, merges `input_data`, and calls `invoke()` again. |
| `get_state_history(limit=100)` | Snapshots, newest first (`FlowSnapshot`: `values`, `node`, `step`, `timestamp`, `snapshot_id`, `parent_snapshot_id`, `interrupts`, ...). |
| `replay_from(snapshot_id, input_data=None)` / `fork_from(snapshot_id, updates=None)` | Restore a snapshot's values (optionally changed) and run again. |
| `get_graph(xray=False)` | Returns a `GraphView` with `to_ascii()`, `to_mermaid()` and `to_dict()`. |

`max_iterations` (default `50`) caps the number of node executions per run.

### Pause and resume a FlowGraph

Call `interrupt(value)` or `pause(value)` inside a node. Both raise
`FlowPause`, which carries `value` and an `id`. The engine saves a snapshot
whose `interrupts` list records the value, then re-raises.

`resume(input_data)` restarts the flow **from the entry node** with the saved
state plus `input_data`. `interrupt()` does not return the resume value, so
write nodes that check state before pausing (as `escalate` does above) and keep
nodes before the pause point safe to run twice.

`compile(interrupt_before=[...])` and `interrupt_after=[...]` also raise
`FlowPause`, but because `resume()` re-runs from the entry, a node listed in
`interrupt_before` pauses again every time. Prefer an explicit `interrupt()`
call inside the node.

### Retry, cache and snapshot stores

```python
import asyncio

from duxx_ai.orchestration.state_graph import (
    ENTRY, EXIT, ChatState, FlowGraph, RetryStrategy,
)

attempts = {"n": 0}


def classify(state):
    last = state["messages"][-1]["content"]
    return {"intent": "refund" if "refund" in last.lower() else "other"}


def refund(state):
    attempts["n"] += 1
    if attempts["n"] < 2:
        raise ConnectionError("payments API timed out")
    return {"messages": [{"role": "assistant", "content": "Refund started."}]}


def other(state):
    return {"messages": [{"role": "assistant", "content": "Routing you to support."}]}


g = FlowGraph(ChatState, name="support")
g.add_node("classify", classify)
g.add_node("refund", refund, retry=RetryStrategy(max_attempts=3, initial_interval=0.1))
g.add_node("other", other)
g.add_edge(ENTRY, "classify")
g.add_conditional_edges("classify", lambda s: s["intent"], {"refund": "refund", "other": "other"})
g.add_edge("refund", EXIT)
g.add_edge("other", EXIT)

flow = g.compile()


async def main():
    result = await flow.invoke({"messages": [{"role": "user", "content": "I want a refund"}]})
    for m in result["messages"]:
        print(m["role"], ":", m["content"])
    print("refund attempts:", attempts["n"])
    history = await flow.get_state_history()
    print([(s.node, s.step) for s in history])


asyncio.run(main())
```

Output:

```text
user : I want a refund
assistant : Refund started.
refund attempts: 2
[('refund', 2), ('classify', 1)]
```

- `RetryStrategy(max_attempts=3, initial_interval=1.0, backoff_factor=2.0, max_interval=60.0, retry_on=(Exception,))`
  retries the node with exponential back-off. `FlowPause` is never retried.
- `CacheStrategy(ttl=None)` caches a node's dict result keyed on the node ID
  and the full input state; `ttl` is in seconds (`None` = never expires).
- `ChatState` is a built-in schema with a `messages` list that merges by
  message `id` (same `id` replaces, otherwise append) using
  `channels.merge_messages`.

Snapshot stores (pass one as `compile(checkpointer=...)`):

| Store | Constructor | Extra dependency |
|---|---|---|
| `MemorySnapshotStore` | `MemorySnapshotStore()` | none (default) |
| `SQLiteSnapshotStore` | `SQLiteSnapshotStore(db_path="duxx_checkpoints.db")` | none |
| `FileSnapshotStore` | `FileSnapshotStore(directory=".duxx_checkpoints")` | none |
| `PostgresSnapshotStore` | `PostgresSnapshotStore(connection_string, table_name="duxx_snapshots")` | `psycopg2` |
| `RedisSnapshotStore` | `RedisSnapshotStore(url="redis://localhost:6379", prefix="duxx:snapshot:")` | `redis` |
| `ValleySnapshotStore` | `ValleySnapshotStore(url="redis://localhost:6379", prefix="duxx:snap:")` | `redis` (for Valkey) |
| `MongoSnapshotStore` | `MongoSnapshotStore(connection_string="mongodb://localhost:27017", db_name="duxx_ai", collection="snapshots")` | `pymongo` |
| `DynamoDBSnapshotStore` | `DynamoDBSnapshotStore(table_name="duxx_snapshots", region="us-east-1")` | `boto3` |

Only the memory, SQLite and file stores are exercised by the test suite. To
write your own, subclass `SnapshotStore` and implement async `save`, `load`,
`list` and `get_latest`.

!!! note "A compiled flow keeps its state"
    Channel values live on the `CompiledFlow` object and persist between
    `invoke()` calls. With `ChatState` this behaves like a conversation thread:
    a second `invoke()` on the same compiled flow appends to the earlier
    messages. Call `graph.compile()` again for an independent run.

### Other FlowGraph helpers

- `@workflow(checkpointer=None, name=None, retry_policy=None, cache_policy=None)`
  wraps an async or sync function `fn(input_data)`; calling the wrapper runs it
  (with retries if `retry_policy` is set) and saves one snapshot.
- `@step(name=None, retry_policy=None, cache_policy=None)` adds retries to any
  function. `cache_policy` is accepted but not used by either decorator.
- `validate_graph(flow_graph)` returns a list of problems (missing handlers,
  unknown edge targets, nodes with no incoming edge, no entry point). It does
  not know about `Dispatch` targets, so it reports them as unreachable.
- `Store` is a simple in-memory namespaced key-value store (`put`, `get`,
  `delete`, `list_keys`, `list_namespaces`, `search`, `clear`). It is not
  wired into the engine; pass it to your nodes yourself.
- `StreamWriter`, `UIMessage`, `push_ui_message`, `delete_ui_message`,
  `RemoveMessage`, `IsLastStep` and `RemainingSteps` are data classes for your
  own use; the engine does not consume them. Each step's state does include
  `__is_last_step__` and `__remaining_steps__` keys.
- `create_react_agent(...)` returns a compiled `FlowGraph`, but its reasoning
  node is a placeholder that never calls a model (`model_config` is unused).
  Use [`Agent`](agents.md) or [`ReActAgent`](agents.md) for a working tool loop.

## Channels

`duxx_ai.orchestration.channels` defines how a `FlowGraph` stores each state
key:

| Channel | Behaviour |
|---|---|
| `LastValue` | Keeps the last value written (default) |
| `Topic` | Accumulates values into a list; list updates are extended |
| `BinaryOperatorAggregate(operator, typ=None, default=None)` | Combines old and new values with `operator`, for example `operator.add` |
| `EphemeralValue` | Value is visible for the step that wrote it and the next one (requires `advance_step()`) |
| `AnyValue` | Same as `LastValue` |
| `NamedBarrierValue(names)` | `update_named(name, value)`; `get()` returns a dict only once all names have arrived |

`merge_messages(left, right)` merges message lists by `id`, and
`channel_from_annotation(annotation)` picks a channel for a schema field.

!!! warning "Annotated reducers are not applied yet"
    The docstrings suggest declaring reducers with `typing.Annotated`, for
    example `total: Annotated[int, BinaryOperatorAggregate(operator.add)]` or
    `log: Annotated[list, Topic]`. In 0.31.0 these annotations are not
    detected and every such field silently falls back to `LastValue`. The only
    schema with a working reducer is the built-in `ChatState` (used directly,
    not subclassed). Until this is fixed, accumulate values inside your node
    (read the current value from `state`, return the combined value) or use
    `Graph` with `set_state_reducer`.

## Known limitations

These behaviours were confirmed by running the code in 0.31.0:

`Graph`

- Handlers must be `async`; a sync handler raises `TypeError` at run time.
- Cycles are rejected unless you pass `allow_cycle=True` to `add_edge`.
- After parallel branches the shared successor node is not executed (use a
  pass-through fan-in node), and only one successor is followed.
- `compile()` raises `AttributeError: 'Graph' object has no attribute 'entry_point'`,
  and `update_state()` raises `AttributeError` (`_state_reducers`). Do not call
  them; `run()` does not need compiling. The `checkpointer` and `store`
  arguments of `compile()`, `Command`, `InMemorySaver`, `SqliteCheckpointer`
  and the `@task` decorator exist in the module but are not used by `Graph`
  execution.
- `enable_node_caching()` sets a flag, but cache lookups never match, so nodes
  always execute.

`FlowGraph`

- Each node runs at most once per `invoke()`. Loops (a conditional edge or a
  `Route(goto=...)` back to an earlier node) stop after the first pass, and
  several `Dispatch` objects to the same node run it once, with the last
  `arg`.
- Nodes run sequentially in queue order; there is no concurrent execution.
- `Annotated` reducers fall back to `LastValue` (see above).
- `resume()` restarts from the entry node rather than the paused node.

## Analyse a graph

`duxx_ai.orchestration.analytics` (`WorkflowAnalyzer`) computes metrics such as
bottlenecks and critical paths and needs the optional `networkx` package. It is
covered in [Crews](crews.md#analyse-a-workflow).

## See also

- [Crews](crews.md) for role-based multi-agent teams.
- [Agents](agents.md) for the agents you call from nodes.
- [Importers](importers.md) to generate a `Graph` from an n8n workflow.
- See the API reference: [Orchestration](../reference/orchestration.md).
