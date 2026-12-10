# Comparison

This page describes what Duxx AI covers and how its approach differs
from other ways of building agents, so you can decide whether it fits
your project. It does not rank products. Other frameworks change
quickly; check their current documentation rather than relying on any
feature table, including this one.

!!! note
    The repository also contains `docs/COMPARISON.md` and
    `docs/UNIQUENESS_AND_BENEFITS.md`, which are positioning documents
    written for the "Duxx Stack" (Duxx AI plus DuxxDB). Some of their
    statements refer to planned DuxxDB features or to example projects
    that are no longer in the repository. This page sticks to what the
    code on `main` does.

## What Duxx AI is

Duxx AI is a Python framework for building LLM agents. Its main idea is
that the agent runtime and the data it produces (memory, traces,
prompts, evaluation scores, replay captures) can live in one store,
[DuxxDB](../guides/duxxdb.md), which speaks the Redis protocol (RESP).
Most of the framework also works without DuxxDB.

## Coverage by area

| Area | In Duxx AI | Status |
|---|---|---|
| Single agent with tools, retries and a fallback LLM | `core.Agent`, `@tool` | Stable |
| Autonomous and long-running agents, reasoning patterns | `core.AutonomousAgent`, `core.patterns` | see [Module status](../concepts/module-status.md) |
| Graph workflows with conditional edges, reducers, checkpoints and interrupts | `orchestration.graph.Graph`, `orchestration.state_graph.FlowGraph` | Beta |
| Multi-agent crews (sequential, parallel, hierarchical) | `orchestration.crew.Crew` | Beta |
| Memory (working, episodic, semantic, procedural, shared) | `memory`, optionally on DuxxDB | Stable with DuxxDB |
| Retrieval-augmented generation | `rag` | Experimental, many placeholder classes |
| MCP tools | `tools.mcp` | see [MCP](../guides/mcp.md) |
| Model routing with budget caps | `router.AdaptiveRouter` | Beta |
| Tracing | `observability.Tracer`, `DuxxExporter` | Stable with DuxxDB |
| Offline evaluation | `observability.evaluator` | Experimental |
| Guardrails, RBAC, audit log | `governance` | Experimental, in-process only |
| Prompt improvement from production scores | `self_improving` | Beta, needs a DuxxDB server |
| Replay of recorded LLM calls with overrides | `debug` | Beta, needs a DuxxDB server |
| Fine-tuning and RL helpers | `finetune`, `rl` | Experimental; see the guides for limits |

## How the approach differs

**One store for agent data.** In many setups, the agent framework, the
vector database, the tracing or evaluation service and the prompt
registry are separate products, joined through exports or webhooks.
With Duxx AI and DuxxDB, memory, traces, prompt versions, evaluation
scores and replay captures are kept in one server and share identifiers
such as the trace id and prompt version. The
[self-improving loop](../guides/self-improving.md) and the
[replay debugger](../guides/debug-replay.md) are built on this. The
trade-off is that you depend on DuxxDB, a young project, for those
features.

**Redis protocol.** DuxxDB is reached with any Redis client, so
non-Python services can read the same data without a dedicated SDK.

**Self-hosted and Apache 2.0.** Both projects are Apache 2.0 with no
paid licence tier for the code; see [Licensing](licensing.md).

## When something else may fit better

* You already use another framework (for example LangChain, LangGraph,
  CrewAI, AutoGen or Semantic Kernel) and are productive with it. Those
  projects are older, have larger communities and more tested
  integrations. Duxx AI is alpha software with a smaller user base.
* You need a production-grade integration with a particular vector
  database or embedding provider. Check that the Duxx AI class is a real
  adapter (see
  [RAG: what is real and what is a placeholder](../guides/rag.md#what-is-real-and-what-is-a-placeholder));
  a dedicated client library may be a safer choice.
* You need a managed, hosted observability or evaluation product with a
  user interface. Duxx AI provides libraries and a data store, not a
  hosted dashboard.
* You need stable APIs. Duxx AI is `0.x`, and minor releases can break
  APIs; see the [Changelog](changelog.md).

## Using Duxx AI alongside other tools

You do not have to adopt everything:

* Use DuxxDB as the memory backend or trace store and keep your own
  agent code.
* Use the `governance` guardrails or the evaluator on agents built with
  another framework by wrapping them in a function.
* Import n8n workflows into Duxx AI graphs with the
  [importer](../guides/importers.md).

## Performance

Duxx AI publishes no performance comparisons. See
[Benchmarks](../benchmarks/index.md) for what has been measured and how
to measure your own workload.
