# Module status

Duxx AI is alpha software (`Development Status :: 3 - Alpha`). Some modules
are wired end to end and tested, some work but are lightly tested, and some
are scaffolds. This page gives the status of every module so you know what
to rely on.

The status labels come from the project README. For this documentation each
module was checked against the code: it exists, it imports, and the
description matches what it does. Test counts are from the repository's
`tests/` directory on the 0.31.0 branch (130 passed, 4 skipped).

## What the labels mean

| Label | Meaning |
|---|---|
| **Stable** | Wired end to end, covered by tests, recommended for use today. |
| **Beta** | Works, lightly tested, the API may change before 1.0. |
| **Experimental** | Scaffolded. Expect rough edges, placeholders and API changes. |

## Status table

| Module | Status | What it does | Tests | Guide |
|---|---|---|---|---|
| `core` (Agent, AgentConfig, Tool, `@tool()`, Message, Role, LLM providers) | Stable | The agent loop, tool calling and provider clients. | 12 tests cover messages and tools; the agent loop itself has no unit test (it was run offline for these docs). | [Agents](../guides/agents.md) |
| `memory` with a backend (`InProcessBackend`, `DuxxBackend`) | Stable | Five-tier memory over a pluggable backend. | 32 tests across manager and backends. | [Memory tiers](../guides/memory.md) |
| `memory` with `DuxxServerBackend` | Stable (per README) | Same API against a remote `duxx-server`. | 3 tests, skipped unless a server is running. | [Using DuxxDB](../guides/duxxdb.md) |
| `observability.tracer` | Stable with `DuxxExporter` | Span collection plus console, JSON-lines, OpenTelemetry and DuxxDB exporters. | 9 exporter tests (1 needs a server). | [Tracing](../guides/tracing.md) |
| `debug` | Beta | Causal trace-replay debugger on DuxxDB `REPLAY.*`. | 18 tests. | [Trace replay debugger](../guides/debug-replay.md) |
| `orchestration.graph` | Beta | `Graph`: nodes, edges, conditional edges, reducers, interrupts. | Part of 6 orchestration tests. | [Graphs](../guides/graphs.md) |
| `orchestration.state_graph`, `channels` | Beta (not in README table) | `FlowGraph`: typed state, channels, checkpoints. | 15 tests. | [Graphs](../guides/graphs.md) |
| `orchestration.crew` | Beta | Role-based multi-agent crews (sequential, parallel, hierarchical). | Part of 6 orchestration tests. | [Crews](../guides/crews.md) |
| `orchestration.analytics` | Not rated | Workflow graph metrics; richer with `networkx`. | None. | [Crews](../guides/crews.md#analyse-a-workflow) |
| `tools` | Beta | Built-in tools. Several domain modules return placeholder data. | None for built-in tools. | [Tools](../guides/tools.md) |
| `tools.mcp` | Not rated | Model Context Protocol client, toolkit and server. | None. | [MCP tools](../guides/mcp.md) |
| `router` | Beta | Complexity-based model routing with a budget cap. | 7 tests. | [Model routing](../guides/routing.md) |
| `self_improving` | Beta | Closed-loop prompt improvement on DuxxDB. | 15 tests (against an in-memory fake). | [Self-improving loop](../guides/self-improving.md) |
| `core.autonomous`, `core.deep_agent`, `core.patterns` | Not rated | Goal-driven agents and reusable agent patterns. | None. | [Autonomous and deep agents](../guides/autonomous-agents.md), [Agents](../guides/agents.md#agent-patterns) |
| `core.middleware`, `core.parsers` | Not rated | Standalone middleware and output parsers. | None. | [Agents](../guides/agents.md) |
| `governance` | Experimental | Guardrails, RBAC, audit log. | 17 tests. | [Governance](../guides/governance.md) |
| `rag` | Experimental | Loaders, splitters, embedders, vector stores, retrievers. | None. | [RAG](../guides/rag.md) |
| `observability.evaluator` | Experimental | In-process evaluation runner. | None. | [Evaluation](../guides/evaluation.md) |
| `agents.qa_agent` | Experimental | QA test-case generator agent. | None. | See the [API reference](../reference/templates.md) |
| `templates` | Experimental | 14 pre-configured agents. | None. | [Agent templates](../guides/templates.md) |
| `importers.n8n`, `importers.workflow_codegen` | Experimental | Convert n8n workflow JSON (and canvas JSON) to Python code. | None. | [Workflow importers](../guides/importers.md) |
| `finetune` | Experimental | LoRA / QLoRA pipelines; needs the `finetune` extra. | None. | [Fine-tuning](../guides/fine-tuning.md) |
| `rl` | Experimental | Reinforcement-learning training loop. | None. | [Reinforcement learning](../guides/reinforcement-learning.md) |
| `cli` | Not rated | The `duxx-ai` command. | None. | [Command-line interface](../guides/cli.md) |

"Not rated" means the module is not in the README table. Treat these as
Beta at best.

## Known gaps found while writing these docs

These are differences between older examples (including README examples
from before 0.31.0, now corrected) and the code on this branch. The guides
document the code.

- Package-level imports: `duxx_ai.orchestration`, `duxx_ai.router`,
  `duxx_ai.governance` and `duxx_ai.observability` do not re-export their
  classes. Import from the top-level `duxx_ai` package
  (`from duxx_ai import Graph, Crew, AdaptiveRouter, Tracer`) or from the
  submodule (`from duxx_ai.orchestration.graph import Graph`).
- `Agent` has no `llm_config` argument. Put the model in
  `AgentConfig(llm=LLMConfig(...))`.
- `MemoryManager` has no `store()` method. Use `remember()`, or the tier
  objects (`memory.working.store(...)`, `memory.semantic.store(...)`).
- `Tracer(exporters=[...])` takes exporter objects, not strings.
- `Crew.run()` takes a dict, not a string.
- `AdaptiveRouter` takes `tiers=[ModelTier(...)]`; `route()` is synchronous
  and returns a decision, and `complete()` makes the call.
- `GuardrailChain` takes guardrail objects (`PIIGuardrail()`, ...), not
  dicts, and `RBACManager.assign_role()` needs a user added first with
  `add_user(User(id=...))`.
- Graph nodes need a `GraphState` handler and an entry point
  (`set_entry_point()`); pass `node_type=NodeType.HUMAN`, not `"HUMAN"`.
- Templates ignore the `llm_config` you pass to `create()` (see
  [Agent templates](../guides/templates.md)).

## Planned changes

The README roadmap lists, for future releases: a Python facade for the
DuxxDB server primitives (0.32), async memory backends and exporters (0.33),
and splitting fine-tuning, RL and the n8n importer into separate packages
(0.34). These are plans, not shipped features.

See the [changelog](../project/changelog.md) for released changes.
