# Duxx AI

Duxx AI is an open-source (Apache-2.0) Python framework for building,
orchestrating, governing and improving AI agents. You write agents and tools
in plain Python, connect them to any of 70+ model providers, combine them in
graphs or crews, and add guardrails, tracing and memory. For persistent
memory, traces, prompt versions and evaluation it can use
[DuxxDB](https://duxxdb.readthedocs.io/en/latest/), a Rust retrieval and
state engine, as a pluggable backend.

```bash
pip install duxx-ai
```

```python
import asyncio
from duxx_ai import Agent, AgentConfig, tool
from duxx_ai.core.llm import LLMConfig


@tool(name="get_order_status", description="Look up an order's shipping status.")
def get_order_status(order_id: str) -> str:
    return {"A100": "shipped"}.get(order_id, "unknown order")


agent = Agent(
    config=AgentConfig(name="support", llm=LLMConfig(provider="openai", model="gpt-4o-mini")),
    tools=[get_order_status],
)
print(asyncio.run(agent.run("Where is order A100?")))
```

Next: [Install](getting-started/installation.md), then the
[Quickstart](getting-started/quickstart.md) (it also runs offline, without an
API key).

!!! info "Project status"
    Duxx AI is **alpha** software. Version 0.31.0 (GitHub `main`) is
    documented here; PyPI currently has 0.30.0. Modules are marked Stable,
    Beta or Experimental; check [Module status](concepts/module-status.md)
    before you depend on one.

## Who it is for

Python developers who want to:

- build tool-using agents without adopting a large framework;
- choose or switch model providers through configuration;
- compose several agents into explicit workflows;
- keep agent memory and traces in a real store (DuxxDB) when a prototype
  becomes a service.

## When to use it, and when not to

| Use Duxx AI when | Consider something else when |
|---|---|
| You want a small, readable agent loop you can step through and extend. | You need a mature, widely deployed framework with a large integration ecosystem and long API stability. |
| You want agents, graphs, crews, guardrails and tracing in one package. | You only need a single LLM call; use the provider's SDK directly. |
| You plan to use DuxxDB for memory, traces, prompts and evaluation. | You need a hardened code-execution sandbox; Duxx AI tools run with your process's permissions ([Security](operations/security.md)). |
| You are comfortable with alpha software and pinning versions. | You need every built-in integration to be production-ready: several tool modules and templates are placeholders. |

For a positioning comparison with other frameworks, see
[Comparison](project/comparison.md).

## Feature map

| Area | What you get | Status | Guide |
|---|---|---|---|
| Agents | `Agent`, `AgentConfig`, tool calling, retries, fallback model, streaming, sub-agents, approvals | Stable | [Agents](guides/agents.md) |
| Model providers | OpenAI, Anthropic, Gemini, Bedrock, local servers and 60+ OpenAI-compatible APIs | Stable (core) | [LLM providers](concepts/llm-providers.md) |
| Agent patterns | ReAct, handoffs, evaluator-optimizer, orchestrator-worker, teachable agents | Not rated | [Agents](guides/agents.md#agent-patterns) |
| Autonomous agents | Goal, plan, execute, reflect, adapt within a budget; deep agents with a workspace | Not rated | [Autonomous and deep agents](guides/autonomous-agents.md) |
| Tools | `@tool()` decorator, registry, built-in tool modules | Beta | [Tools](guides/tools.md) |
| MCP | Use Model Context Protocol servers' tools; expose your tools | Not rated | [MCP tools](guides/mcp.md) |
| Graphs | DAG graphs with conditional edges, reducers, interrupts, checkpoints; typed `FlowGraph` | Beta | [Graphs](guides/graphs.md) |
| Crews | Role-based multi-agent task runs: sequential, parallel, hierarchical | Beta | [Crews](guides/crews.md) |
| Memory | Five tiers over in-process, embedded DuxxDB or `duxx-server` backends | Stable | [Memory tiers](guides/memory.md) |
| DuxxDB integration | Memory backends, trace exporter, prompts, eval and replay via RESP | Stable / Beta | [Using DuxxDB](guides/duxxdb.md) |
| Routing | Complexity-based model selection with a budget cap | Beta | [Model routing](guides/routing.md) |
| Tracing | Spans, console / JSON / OpenTelemetry / DuxxDB exporters | Stable | [Tracing](guides/tracing.md) |
| Governance | Guardrails, RBAC, audit log | Experimental | [Governance](guides/governance.md) |
| RAG | Loaders, splitters, embedders, vector stores, retrievers | Experimental | [RAG](guides/rag.md) |
| Evaluation | In-process evaluator | Experimental | [Evaluation](guides/evaluation.md) |
| Self-improving loop | Failure mining, candidate prompts, canary routing on DuxxDB | Beta | [Self-improving loop](guides/self-improving.md) |
| Replay debugger | Capture runs and replay them with overrides on DuxxDB | Beta | [Trace replay debugger](guides/debug-replay.md) |
| Fine-tuning and RL | LoRA / QLoRA pipelines, RL training loop | Experimental | [Fine-tuning](guides/fine-tuning.md), [Reinforcement learning](guides/reinforcement-learning.md) |
| Templates | 14 pre-configured role agents | Experimental | [Agent templates](guides/templates.md) |
| Importers | n8n workflow JSON to Python code | Experimental | [Workflow importers](guides/importers.md) |
| CLI | `duxx-ai init`, `run`, `templates`, `tools`, `finetune` | Not rated | [Command-line interface](guides/cli.md) |

"Not rated" means the module is not in the project's status table; treat it
as Beta at best. Definitions are on [Module status](concepts/module-status.md).

## How it fits with DuxxDB

Duxx AI is the Python half of the Duxx Stack; DuxxDB is the storage half.
You can use Duxx AI alone (memory and traces stay in process) and add DuxxDB
when you need persistence, shared state across workers, or server-side
prompts, evaluation and replay. Read [The Duxx Stack](getting-started/duxx-stack.md).

## Where to go next

- [Architecture](concepts/architecture.md): how the pieces fit together.
- [API reference](reference/index.md): every public class and function.
- [Deployment](operations/deployment.md) and [Security](operations/security.md)
  before you ship.
- [FAQ](project/faq.md), [Changelog](project/changelog.md),
  [Contributing](project/contributing.md), [Licensing](project/licensing.md).
