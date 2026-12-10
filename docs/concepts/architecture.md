# Architecture

This page explains how the pieces of Duxx AI fit together: what an agent is
made of, how a run flows, and where memory, tracing, governance and DuxxDB
plug in.

## Package layout

```text
duxx_ai/
├── core/            Agent, AgentConfig, Tool, @tool(), Message, LLM providers,
│                    autonomous and deep agents, patterns, middleware, parsers
├── tools/           Built-in tools, tool registry, MCP client/server
├── orchestration/   Graph, FlowGraph (state_graph), channels, Crew, analytics
├── memory/          MemoryManager, five tiers, storage backends
├── observability/   Tracer and exporters, DuxxExporter, AgentEvaluator
├── governance/      Guardrails, RBAC, audit log
├── router/          AdaptiveRouter
├── rag/             Loaders, splitters, embedders, vector stores, retrievers
├── self_improving/  Closed-loop prompt improvement on DuxxDB
├── debug/           Trace capture and replay on DuxxDB
├── templates/       Pre-configured agents
├── importers/       n8n and canvas JSON to Python code
├── agents/          QA test-generation agent
├── finetune/, rl/   Training pipelines (optional dependencies)
└── cli/             The duxx-ai command
```

## The agent

An `Agent` combines five things:

```mermaid
flowchart LR
    C[AgentConfig<br/>name, system prompt,<br/>LLMConfig, limits] --> A[Agent]
    P[LLMProvider<br/>built from config.llm] --> A
    T[Tools] --> A
    G[GuardrailChain<br/>optional] --> A
    TR[Tracer] --> A
    A --> CV[Conversation<br/>message history]
    A --> S[AgentState<br/>iterations, tokens, cost]
```

- **Config** (`AgentConfig`): name, system prompt, model (`LLMConfig`),
  optional fallback model, retry policy and limits.
- **Provider** (`LLMProvider`): built from `config.llm` by `create_provider()`.
  You can replace `agent.provider` with any object that implements
  `complete()` and `stream()`.
- **Tools**: `Tool` objects keyed by name.
- **Guardrails** (`GuardrailChain`): optional input and output checks.
- **Tracer**: records spans for each run, model call and tool call.

The agent keeps its own `Conversation`, so consecutive `run()` calls share
history until you call `agent.reset()`.

## What happens in `Agent.run()`

```mermaid
flowchart TD
    start([run user_input]) --> add[Append user message]
    add --> trim[Compress history if over max_conversation_messages]
    trim --> ig{Input guardrails pass?}
    ig -- no --> blocked([Return 'Blocked by guardrail: ...'])
    ig -- yes --> llm[Call model with history, tools, system prompt<br/>retries, then fallback model]
    llm --> tc{Tool calls?}
    tc -- no --> og{Output guardrails pass?}
    og -- no --> blocked2([Return 'Response blocked by guardrail: ...'])
    og -- yes --> done([Return text])
    tc -- yes --> appr[Approval callback for tools with requires_approval]
    appr --> exec[Run tools concurrently]
    exec --> results[Append tool results]
    results --> limit{max_iterations reached?}
    limit -- no --> llm
    limit -- yes --> maxed([Return 'Agent reached maximum iterations...'])
```

Each step runs inside a tracer span: `agent.<name>.run`, then
`agent.<name>.llm_call` and `tool.<tool_name>` children.

## How the larger pieces compose

| Layer | Builds on | Purpose |
|---|---|---|
| Patterns (`ReActAgent`, `AgentHandoff`, `EvaluatorOptimizer`, ...) | `Agent` | Reusable multi-call strategies. |
| `AutonomousAgent` | two internal `Agent`s (executor and reflector) | Plan, execute, reflect, adapt toward a goal within a budget. |
| `DeepAgent` | an existing `Agent` | Adds a virtual file system and a planning tool. |
| `Graph` / `FlowGraph` | plain functions or agents as nodes | Explicit control flow with state. |
| `Crew` | `Agent`s bound to roles | Task lists run sequentially, in parallel or with a manager. |
| `AdaptiveRouter` | `LLMConfig` tiers | Picks a model tier per request. |

Memory is not wired into the agent loop. You call `MemoryManager.remember()`
and `recall()` from your own code, from a tool, or from a graph node. This
keeps memory explicit: nothing is stored unless you store it.

## Where DuxxDB plugs in

Duxx AI talks to DuxxDB through narrow interfaces so the rest of the code
does not depend on it:

| Interface | Default | DuxxDB implementation |
|---|---|---|
| `MemoryBackend` protocol (`store`, `get`, `recall`, `delete`, `stats`) | `MemoryManager` tier classes, or `InProcessBackend` | `DuxxBackend` (embedded), `DuxxServerBackend` (RESP) |
| `TracerExporter.export(trace)` | none (traces stay in `tracer.traces`) | `DuxxExporter` |
| A `redis.Redis` client passed in | not applicable | `self_improving`, `debug` |

All optional DuxxDB imports are lazy: importing `duxx_ai.memory` or
`duxx_ai.observability` works without `duxxdb` or `redis` installed. You get
an `ImportError` with an install hint only when you construct a DuxxDB class.
See [The Duxx Stack](../getting-started/duxx-stack.md).

## Sync and async

- `Agent.run()`, `Agent.stream()`, graph and crew runs, and providers are
  `async`. Use `asyncio.run(...)` from scripts, or `await` inside async code.
- Tool functions can be sync or async. Sync functions run in a thread pool.
- `MemoryManager`, memory backends and tracer exporters are synchronous.
  `DuxxServerBackend` and `DuxxExporter` make blocking network calls.

## Concurrency notes

- One `Agent` instance has one conversation. Do not share an instance across
  concurrent requests; create one per request or session, or use
  `agent.batch()`, which makes a fresh agent per input.
- `Tracer` keeps a single span stack per instance, so concurrent runs on the
  same tracer can interleave spans. Use one tracer per concurrent task if you
  need clean traces.
- The in-process memory tiers and `InProcessBackend` are plain Python
  objects without locks; for multiple workers use `DuxxServerBackend`.

See the API reference: [Core](../reference/core.md).
