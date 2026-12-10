<p align="center">
  <strong>Duxx AI</strong><br>
  <em>The Python framework for building agents on the Duxx Stack</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/duxx-ai/"><img src="https://img.shields.io/pypi/v/duxx-ai?color=d6336c&label=PyPI" alt="PyPI"></a>
  <a href="https://github.com/bankyresearch/duxx-ai/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-green.svg" alt="Python"></a>
  <a href="https://duxx-ai.readthedocs.io/"><img src="https://img.shields.io/badge/docs-readthedocs-blue.svg" alt="Documentation"></a>
</p>

---

Duxx AI is a Python framework for building, orchestrating, and operating
AI agents. It's the upper half of the **Duxx Stack** — the Python code
your agent runs in. The lower half is [**DuxxDB**](https://github.com/bankyresearch/duxxdb),
a Rust engine that gives every agent persistent hybrid memory, agent
observability, prompt versioning, eval runs, deterministic replay,
and a cost ledger — all through one RESP-compatible daemon.

**Documentation:** [duxx-ai.readthedocs.io](https://duxx-ai.readthedocs.io/) · DuxxDB docs: [duxxdb.readthedocs.io](https://duxxdb.readthedocs.io/)

```
   ┌─ duxx-ai (Python) ────────────────────────────────────────┐
   │  agents · graphs · tools · governance · routing · RAG     │
   └──────────────────────┬────────────────────────────────────┘
                          │  pluggable backends
   ┌──────────────────────▼────────────────────────────────────┐
   │  DuxxDB (Rust)                                            │
   │  hybrid recall (HNSW + BM25) · trace store · prompts      │
   │  · datasets · eval · replay · cost · RESP / gRPC / MCP    │
   └───────────────────────────────────────────────────────────┘
```

Pair them or use just the framework half. They ship and version
independently.

---

## Quick start

```bash
pip install duxx-ai
```

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.llm import LLMConfig
from duxx_ai.core.tool import tool

@tool(name="search", description="Search the web")
def search(query: str) -> str:
    return f"results for: {query}"

agent = Agent(
    config=AgentConfig(
        name="researcher",
        system_prompt="You are a research assistant.",
    ),
    llm_config=LLMConfig(provider="openai", model="gpt-4o-mini"),
    tools=[search],
)

result = await agent.run("Find recent papers on RLHF.")
```

For a single-process script you're done. For multi-agent fleets or
production deployment, plug the DuxxDB backends in — see
[**Wiring DuxxDB in**](#wiring-duxxdb-in) below.

---

## Module status

Duxx AI is alpha software. Some modules are wired end-to-end, some are
scaffolds, some are experimental. Honest status per module:

| Module | Status | What it does |
|---|---|---|
| `core` | **Stable** | Agent, AgentConfig, Tool decorator, Message, Role |
| `memory` | **Stable** with `DuxxBackend` / experimental in-process | Five-tier memory (working, episodic, semantic, procedural, shared) over a pluggable backend |
| `observability.tracer` | **Stable** with `DuxxExporter` | OTel-shape spans + a DuxxDB exporter for persistence and tree-aware queries |
| `debug` | **Beta** (new) | Causal trace replay debugger. `CapturingChat` records; `TraceReplayer` re-executes with per-step overrides. See [Causal trace replay](#causal-trace-replay-debugger). |
| `orchestration.graph` | **Beta** | DAG graphs with conditional edges and reducers |
| `orchestration.crew` | **Beta** | Multi-agent runners (sequential, parallel, hierarchical) |
| `tools` | **Beta** | 40+ built-in tools across email / calendar / DB / API / docs / finance / security / devops / analytics |
| `router` | **Beta** | Adaptive model routing with budget caps |
| `self_improving` | **Beta** (new) | Closed-loop continuous prompt improvement on top of DuxxDB Phase 7. See [Self-improving agents](#self-improving-agents) above. |
| `governance` | **Experimental** | Guardrails + RBAC + audit log |
| `rag` | **Experimental** | Loaders, splitters, embedders, retrievers (BM25 / vector / hybrid / SVM / reranker) |
| `observability.evaluator` | **Experimental** | In-process eval runner; for persistent runs use DuxxDB |
| `agents.qa_agent` | **Experimental** | QA-test-generation agent |
| `templates` | **Experimental** | Pre-configured agents (researcher, banker, CFO, etc.) |
| `importers.n8n` | **Experimental** | Convert n8n workflow JSON into Duxx AI graphs |
| `finetune` | **Experimental** | QLoRA / LoRA fine-tuning pipelines (heavy optional deps) |
| `rl` | **Experimental** | Reinforcement-learning training loop |

**Stable** = wired end-to-end, covered by tests, recommended for use today.
**Beta** = works, lightly tested, API may shift before 1.0.
**Experimental** = scaffolded; expect rough edges and surface-area changes.

Optional dependency groups follow the same shape:

```bash
pip install duxx-ai                          # core framework only
pip install duxx-ai[duxxdb]                  # + embedded DuxxDB backend
pip install duxx-ai[duxxdb-server]           # + remote DuxxDB daemon client
pip install duxx-ai[tools]                   # + finance/PDF/etc. tool deps
pip install duxx-ai[finetune]                # + torch/transformers/peft/trl
pip install duxx-ai[dev]                     # + pytest/ruff/mypy
```

---

## Wiring DuxxDB in

The two integration points where DuxxDB gives you depth the framework
can't deliver on its own:

### Pluggable memory backend

By default `MemoryManager` keeps everything in a Python dict. Swap in
the `DuxxBackend` and you get sub-millisecond hybrid recall (HNSW +
BM25 + Reciprocal Rank Fusion), persistence, importance-decay
eviction, and the option to share memory across worker processes.

```python
# pip install duxx-ai[duxxdb]
from duxx_ai.memory import MemoryManager
from duxx_ai.memory.storage import DuxxBackend

memory = MemoryManager(
    backend=DuxxBackend(
        dim=1536,
        storage="dir:./.duxxdb",   # persistent; "memory:_" for in-memory
    ),
    agent_id="alice",
)

memory.remember(
    "I lost my wallet at the cafe",
    memory_type="episodic",
    embedding=embed("I lost my wallet at the cafe"),
)

hits = memory.recall("wallet", k=5, query_embedding=embed("wallet"))
```

For multi-worker fleets that share state, swap `DuxxBackend` for
`DuxxServerBackend` and point it at a running `duxx-server` daemon.

### Trace exporter

`Tracer` is the local span collector. Adding `DuxxExporter` makes
every finished trace land in DuxxDB, where any RESP client can query
it (full trees, subtrees, multi-turn threads) or live-tail it via
`PSUBSCRIBE`.

```python
# pip install redis>=5  (or duxx-ai[duxxdb-server])
from duxx_ai.observability import Tracer
from duxx_ai.observability.duxx_exporter import DuxxExporter

exporter = DuxxExporter(
    url=f"redis://:{DUXX_TOKEN}@localhost:6379",
    thread_id="user-42-session",  # optional; enables TRACE.THREAD
)
tracer = Tracer(exporters=[exporter])
```

Then from any RESP client:

```bash
redis-cli TRACE.GET       <trace_id>           # full tree
redis-cli TRACE.SUBTREE   <span_id>            # descendants
redis-cli TRACE.THREAD    user-42-session      # multi-turn convo
redis-cli PSUBSCRIBE      "trace.*"            # live tail
```

### Other server-side primitives

The `duxx-server` daemon also exposes **prompts**, **datasets**, **eval
runs**, **deterministic replay**, and a **token + cost ledger** as
first-class RESP commands. Today you can reach these from Python via
`redis-py`; native Python facades land in duxx-ai 0.32.

```bash
redis-cli PROMPT.PUT          support-greeting "Hello, how can I help?"
redis-cli PROMPT.SEARCH       "warm greeting" 3
redis-cli DATASET.FROM_RECALL alice "refund" 5 regression-set eval
redis-cli EVAL.CLUSTER_FAILURES <run_id>
redis-cli COST.SET_BUDGET     acme daily 50.00 0.8
redis-cli COST.CLUSTER_EXPENSIVE - 0.7 5 50
redis-cli REPLAY.START        <trace_id> live
```

Every primitive shares one HNSW vector space, so semantic queries
cross primitive boundaries — find prompts that look like a failing
eval row, find expensive queries that match a memory cluster, replay
a failure with a different prompt version and compare scores. Full
details: [DuxxDB Phase 7](https://github.com/bankyresearch/duxxdb/blob/master/docs/ROADMAP.md).

---

## Core surface — by example

### Agent + tools

```python
from duxx_ai.core import Agent, AgentConfig, tool
from duxx_ai.core.llm import LLMConfig

@tool(name="db_query", description="Run a SQL query against the warehouse")
def db_query(sql: str) -> str:
    ...

agent = Agent(
    config=AgentConfig(name="analyst", system_prompt="..."),
    llm_config=LLMConfig(provider="openai", model="gpt-4o-mini"),
    tools=[db_query],
)
```

### Graph orchestration

```python
from duxx_ai.orchestration import Graph

graph = Graph("research-pipeline")
graph.add_node("gather",   gather_data)
graph.add_node("analyze",  analyze_data)
graph.add_node("review",   human_review, node_type="HUMAN")
graph.add_node("report",   generate_report)

graph.add_edge("gather", "analyze")
graph.add_conditional_edge("analyze", route_fn, {
    "needs_review": "review",
    "approved":     "report",
})

result = await graph.run()
```

### Multi-agent crew

```python
from duxx_ai.orchestration import Crew

crew = Crew(
    name="research-team",
    agents=[researcher, writer, reviewer],
    strategy="hierarchical",   # also: "sequential", "parallel"
)
result = await crew.run("Write a market analysis report")
```

### Memory (five tiers)

```python
from duxx_ai.memory import MemoryManager

memory = MemoryManager()
memory.store("working",    "current_task", "Analyzing Q4 data")
memory.store("episodic",   "last_meeting", {"topic": "Q4 review"})
memory.store("semantic",   "company_info", {"revenue": "10M"})
memory.store("procedural", "report_steps", ["gather", "analyze", "write"])
memory.store("shared",     "team_context", {"project": "Alpha"})
```

The five tiers map onto any backend — the in-process dict default, or
DuxxDB via `MemoryManager(backend=DuxxBackend(...))`.

### Observability

```python
from duxx_ai.observability import Tracer, AgentEvaluator

tracer = Tracer(exporters=["console", "json", "otlp"])
agent  = Agent(config=cfg, tracer=tracer)

evaluator = AgentEvaluator()
metrics   = evaluator.evaluate(agent, test_cases=[
    {"input": "What is 2+2?", "expected": "4"},
])
```

### Adaptive routing with budget

```python
from duxx_ai.router import AdaptiveRouter

router = AdaptiveRouter(
    providers=["openai", "anthropic", "local"],
    budget_limit=10.0,   # USD ceiling per session
)
response = await router.route("Summarize this paragraph.")
```

### Governance

```python
from duxx_ai.governance import GuardrailChain, RBACManager

guardrails = GuardrailChain([
    {"type": "pii_filter"},
    {"type": "prompt_injection"},
    {"type": "content_filter"},
    {"type": "hallucination_check"},
    {"type": "token_budget", "max_tokens": 10000},
])

rbac = RBACManager()
rbac.assign_role("user@company.com", "developer")
```

### Templates

```python
from duxx_ai.templates import DeepResearcherAgent

agent  = DeepResearcherAgent.create()
result = await agent.run("Analyze Q4 market trends")
```

Templates ship as starting points; expect to customize the system
prompt and tool list for any real use case.

---

## Self-improving agents

The piece that nobody else has end-to-end: a closed loop that
detects which prompts fail in production, drafts improvements,
canary-routes a slice of live traffic to them, and promotes
winners — automatically, while the agent serves real requests.

The loop wires four DuxxDB Phase 7 primitives — `PROMPT.*`,
`EVAL.*`, `TRACE.*`, `COST.*` — into one feedback path:

```
every agent turn ──► EVAL.SCORE                       (live continuous eval)
                       │
                       ▼
background tick ──► EVAL.CLUSTER_FAILURES             (mine semantic clusters)
                       │
                       ▼
                    LlmCandidateGenerator             (rewrites the prompt)
                       │
                       ▼
                    PROMPT.PUT + PROMPT.TAG canary    (registers the candidate)
                       │
                       ▼
next agent turn ──► PromptRouter steers ~10% to canary
                       │
                       ▼
enough samples? ──► compare canary vs prod pass-rate
                       │
                       ▼
                    PROMPT.TAG prod                   (promote the winner)
                    or PROMPT.UNTAG canary            (retire the loser)
```

Drop-in usage:

```python
import redis
from duxx_ai.self_improving import SelfImprovingAgent

client = redis.Redis(host="localhost", port=6379, decode_responses=True)
# One-time setup: seed v1 and tag it as prod.
v1 = int(client.execute_command(
    "PROMPT.PUT", "refund_classifier",
    "You are a refund classifier. Output REFUND or NOT_REFUND.",
))
client.execute_command("PROMPT.TAG", "refund_classifier", str(v1), "prod")

def chat(messages):
    return your_llm(messages)  # any provider

def scorer(user_input, agent_reply):
    return 1.0 if "REFUND" in agent_reply else 0.0  # caller-owned rubric

agent = SelfImprovingAgent(
    client=client,
    prompt_name="refund_classifier",
    chat=chat,
    scorer=scorer,
    canary_traffic_pct=0.10,        # 10% canary traffic
    # everything else has safe defaults
)

# Serve traffic normally. The loop runs in a daemon thread.
reply = agent.run("I want a refund for order #9910")
print(reply, agent.last_turn.score, agent.last_turn.prompt_tag)
```

The demo at `examples/self_improving_demo.py` runs end-to-end in
~2s and lifts pass-rate **+36.7%** (63.3% → 100%) on a synthetic
refund-classification workload, with no human in the loop.

Why this is unique: every other agent framework needs three or
four SaaS products (LangSmith for traces, a separate eval store,
a separate prompt registry, a separate routing layer) glued
together — and even then, the cluster-failures → mine → A/B →
promote chain isn't closeable because the data lives in different
databases with different APIs. DuxxDB puts all six Phase 7
primitives in one transactional store with a shared vector space,
and `duxx_ai.self_improving` is the thin orchestration on top.

See [`duxx_ai/self_improving/`](duxx_ai/self_improving) for the
module + tests + design notes.

---

## Causal trace replay (debugger)

`duxx_ai.debug` is a time-travel debugger for captured agent runs.
Wrap your chat/tool callables in `CapturingChat` / `CapturingTool`
during normal operation; every invocation flows to DuxxDB under a
stable `trace_id`. Later, open the trace in `TraceReplayer`,
inspect every step, and re-execute with per-step overrides
(swap model, swap prompt, inject output, set temperature, skip).

```python
from duxx_ai.debug import (
    CapturingChat,
    TraceReplayer,
    swap_prompt,
    inject_output,
)

# Phase 1 — record during the agent's normal run
chat = CapturingChat(
    base=your_real_chat,
    client=redis_client,
    trace_id="trace-2024-11-12-abc",
    model="gpt-4o-mini",
    prompt_name="refund_classifier",
    prompt_version=7,
)
chat([{"role": "user", "content": "I want a refund"}])

# Phase 2 — debug the run later
replayer = TraceReplayer(redis_client, "trace-2024-11-12-abc")

# What did the agent do?
for inv in replayer.invocations:
    print(inv.idx, inv.kind, inv.model, inv.prompt_version)

# What would v8 of the prompt have produced for this exact input?
result = replayer.replay(
    chat=your_real_chat,
    overrides=[
        swap_prompt(at_idx=0, prompt_name="refund_classifier",
                    prompt_version=8),
    ],
)

# Diff the alternate timeline against the original
diff = result.diff()
for step in diff.steps:
    if step.differs:
        print(f"idx={step.idx}\n  was: {step.original_output}"
              f"\n  now: {step.replayed_output}")
print(f"{diff.differing_count}/{len(diff.steps)} steps differ")
```

For an interactive REPL-style step debugger, use
[`replayer.walk()`](duxx_ai/debug/replay.py) — yields one step at
a time and accepts a custom output for each one (handy for tool
calls or human-in-the-loop debugging).

End-to-end demo: `examples/trace_replay_demo.py` (~1s, no real
LLM or daemon). Shows the full workflow:

1. A buggy tool returns the wrong city; the agent dutifully
   reports the wrong answer.
2. `TraceReplayer` lists every captured step.
3. Two `inject_output` overrides — one for the tool, one for the
   downstream summarizer — confirm the hypothesis: the tool
   really was the only bug. Diff shows exactly which steps
   changed.
4. A counterfactual `swap_model` audit run tags every LLM step
   with a different model for compliance / cost analysis.

Why this is unique: LangSmith stores traces but can't
re-execute them. LangGraph routes statically. The `REPLAY.*` wire
protocol lives in DuxxDB at the storage layer, and `duxx_ai.debug`
is the thin Pythonic interface on top. See
[`duxx_ai/debug/`](duxx_ai/debug) for the module + tests.

**Replay semantics — important:** Replay re-executes each
captured step with the *captured input* plus any overrides. It
does NOT re-derive downstream inputs from upstream outputs (that
would require re-running the agent's plan-construction logic).
To verify an end-to-end fix, override the broken step AND the
inputs of downstream steps that depend on it. That's deliberate:
it lets you pinpoint exactly which step is responsible without
the surrounding context drifting on you. See the demo for the
canonical pattern.

---

## Enterprise

The open-source SDK is complete on its own. Every enterprise
capability — managed cloud fine-tuning, model storage and serving,
the credentials manager, the hosted Studio, multi-tenant governance,
and the productized vertical agent fleet — is delivered through
**dxVerb**, the managed platform-as-a-service built on the Duxx Stack
(think Databricks for agentic AI). Commercial offering; contact us
for access.

Companion docs:

* [`docs/ENTERPRISE_CAPABILITIES.md`](docs/ENTERPRISE_CAPABILITIES.md)
  — every enterprise concern mapped to a concrete primitive in
  this repo or in DuxxDB.
* [`docs/COMPARISON.md`](docs/COMPARISON.md) — how the Duxx Stack
  positions against LangChain / LangGraph / CrewAI / AutoGen /
  Pinecone / Qdrant / Weaviate / LangSmith / Braintrust / Portkey /
  PromptLayer.
* [`docs/UNIQUENESS_AND_BENEFITS.md`](docs/UNIQUENESS_AND_BENEFITS.md)
  — what's structurally unique, how to widen the moat, who
  benefits (enterprises / mid-market / individuals).

---

## Layout

```
duxx_ai/
├── core/                 Agent, AgentConfig, Tool, Message, LLM config
├── memory/
│   ├── manager.py        MemoryManager + the five tier classes
│   └── storage/          MemoryBackend Protocol + in-process and
│                         DuxxBackend / DuxxServerBackend implementations
├── observability/
│   ├── tracer.py         Tracer + console/json/otlp exporters
│   ├── duxx_exporter.py  DuxxExporter for RESP-backed trace persistence
│   └── evaluator.py      Local AgentEvaluator (use DuxxDB for persistent runs)
├── debug/                Causal trace-replay debugger. CapturingChat
│                         records each LLM/tool call; TraceReplayer
│                         walks the run, edits any step (swap model /
│                         prompt / inject / skip), and diffs.
├── orchestration/
│   ├── graph.py          Graph + Node + Edge + reducers
│   ├── crew.py           Crew + CrewAgent (sequential/parallel/hierarchical)
│   ├── channels.py       Channel + state reducers
│   ├── state_graph.py    Typed FlowGraph with streaming + checkpointing
│   └── analytics.py      Optional graph metrics (requires networkx)
├── governance/           Guardrails, RBACManager, AuditLog
├── router/               AdaptiveRouter with budget caps
├── self_improving/       Closed-loop continuous-improvement agent.
│                         Mines failure clusters from DuxxDB, drafts
│                         candidate prompts, canary-routes, promotes
│                         winners — automatically.
├── rag/                  Loaders, splitters, embedders, vector store,
│                         retrievers (BM25, vector, hybrid, SVM, reranker)
├── tools/                40+ built-in tools across 9 domains
├── templates/            Pre-configured agents (Researcher, Banker,
│                         CFO, CMO, CHRO, Email, Finance, Compliance, …)
├── importers/n8n.py      n8n workflow JSON → Duxx AI Graph code
├── agents/qa_agent.py    QA test-case generator
├── finetune/             QLoRA / LoRA pipelines (optional)
├── rl/                   RL training loop (optional)
└── cli/                  duxx-ai CLI
```

---

## What duxx-ai is — and is not

**Is:** a Python framework that gives you agent runtime primitives
(Agent, Tool, Graph, Crew, Memory, Tracer) and an integration
surface for the DuxxDB engine. The interesting work lives at the
seams — pluggable memory backends, exporter-style observability,
deterministic replay over a captured trace.

**Is not:** a self-contained substitute for every piece of
infrastructure a production agent needs. The depth — sub-ms recall,
versioned prompts, eval clustering, cost-ledger semantics — lives in
DuxxDB. Use them together when you need that depth; use the
framework alone when you don't.

---

## Roadmap

The active work for the framework half of the stack:

- **0.32** — native Python facade for the Phase 7 RESP commands
  (prompts, datasets, eval, replay, cost) so calls look like
  `client.prompts.put(...)` instead of `redis_client.execute_command(...)`.
- **0.33** — async variants of `MemoryBackend` and `TracerExporter`.
- **0.34** — narrow the framework surface: split fine-tune / rl / n8n
  importer into separate `duxx-ai-*` packages.
- **1.0** — stable APIs; module status promotions ratchet up as test
  coverage lands.

DuxxDB roadmap (the engine half): [DuxxDB/docs/ROADMAP.md](https://github.com/bankyresearch/duxxdb/blob/master/docs/ROADMAP.md).

---

## License & Attribution

**[Apache License 2.0](LICENSE)** — every module in this Python SDK and every
crate in the single-node **[DuxxDB](https://github.com/bankyresearch/duxxdb)**
engine is permissively licensed under Apache 2.0.

* **Mandatory Credit (Apache 2.0 §4(d)):** Redistributions and commercial
  deployments must preserve **[NOTICE](NOTICE)** crediting **Bankatesh Choudhary /
  iChancellor's AI** (Duxx Stack — DxVerb & Gaelxe).
* **Trademarks:** Brand usage is governed by **[TRADEMARK.md](TRADEMARK.md)**.
* **Open-Core & Commercial Enterprise:** Managed cloud multi-tenancy, Raft HA,
  BYOC/Sovereign deployments, and enterprise governance are licensed commercially
  through **DuxxDB Cloud** (BUSL-1.1) and **DxVerb**; see
  **[LICENSING.md](LICENSING.md)** or contact `research@ichancellors.com`.
