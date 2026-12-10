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
import asyncio

from duxx_ai import Agent, AgentConfig, tool
from duxx_ai.core.llm import LLMConfig

@tool(name="search", description="Search the web")
def search(query: str) -> str:
    return f"results for: {query}"

agent = Agent(
    config=AgentConfig(
        name="researcher",
        system_prompt="You are a research assistant.",
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),  # reads OPENAI_API_KEY
    ),
    tools=[search],
)

result = asyncio.run(agent.run("Find recent papers on RLHF."))
print(result)
```

`Agent.run()` is a coroutine: call it with `asyncio.run(...)` from a
script, or `await agent.run(...)` inside async code.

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
| `self_improving` | **Beta** (new) | Closed-loop continuous prompt improvement on top of DuxxDB Phase 7. See [Self-improving agents](#self-improving-agents) below. |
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
pip install "duxx-ai[duxxdb]"                # + embedded DuxxDB backend
pip install "duxx-ai[duxxdb-server]"         # + remote DuxxDB daemon client (redis-py)
pip install "duxx-ai[tools]"                 # + finance/PDF/etc. tool deps
pip install "duxx-ai[finetune]"              # + torch/transformers/peft/trl
pip install "duxx-ai[all]"                   # all of the above
pip install "duxx-ai[dev]"                   # + pytest/ruff/mypy
```

The quotes keep shells such as zsh from expanding the brackets.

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
# pip install "duxx-ai[duxxdb]"
import hashlib

from duxx_ai.memory import MemoryManager
from duxx_ai.memory.storage import DuxxBackend

def embed(text: str, dim: int = 1536) -> list[float]:
    # Toy bag-of-words hash so this snippet runs offline. Use a real
    # embedding model (dimension must match `dim` below) in practice.
    vec = [0.0] * dim
    for word in text.lower().split():
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return vec

memory = MemoryManager(
    backend=DuxxBackend(
        dim=1536,
        storage="dir:./.duxxdb",   # persistent; omit for in-memory
    ),
    agent_id="alice",
)

memory.remember(
    "I lost my wallet at the cafe",
    memory_type="episodic",
    embedding=embed("I lost my wallet at the cafe"),
)

hits = memory.recall("wallet", k=5, query_embedding=embed("wallet"))
print([h.content for h in hits])
```

Every stored entry and every query needs a vector of length `dim`:
pass `embedding=` / `query_embedding=` as above, or give the backend
an `embedder=` callable once.

For multi-worker fleets that share state, swap `DuxxBackend` for
`DuxxServerBackend` and point it at a running `duxx-server` daemon.

### Trace exporter

`Tracer` is the local span collector. Adding `DuxxExporter` makes
every finished trace land in DuxxDB, where any RESP client can query
it (full trees, subtrees, multi-turn threads) or live-tail it via
`PSUBSCRIBE`.

```python
# pip install "duxx-ai[duxxdb-server]"   (just needs redis-py)
from duxx_ai import Tracer
from duxx_ai.observability.duxx_exporter import DuxxExporter

exporter = DuxxExporter(
    url="redis://localhost:6379",  # redis://:<token>@host:port if the server needs a token
    thread_id="user-42-session",   # optional; enables TRACE.THREAD
)
tracer = Tracer(exporters=[exporter])

with tracer.span("agent.turn") as span:   # or pass tracer=tracer to Agent(...)
    span.set_attribute("input", "hello")
    print("trace id:", span.trace_id)
```

`DuxxExporter` pings the server when it is created and raises
`ConnectionError` if no `duxx-server` is listening at `url`.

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
    return "region,revenue\nEMEA,4.2M\nAPAC,3.1M"  # call your warehouse here

agent = Agent(
    config=AgentConfig(
        name="analyst",
        system_prompt="You answer questions with SQL.",
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
    ),
    tools=[db_query],
)
print(list(agent.tools))   # ['db_query']
```

The model is configured on `AgentConfig(llm=LLMConfig(...))`; any
provider listed in the docs works (`"anthropic"`, `"google"`, `"groq"`,
`"ollama"`, ...). Write `@tool(...)` with parentheses: a bare `@tool`
does not produce a `Tool`.

### Graph orchestration

```python
import asyncio

from duxx_ai import Graph, GraphInterrupt
from duxx_ai.orchestration.graph import GraphState, NodeType

# Node handlers are async functions that take and return the shared state.
async def gather_data(state: GraphState) -> GraphState:
    state.set("sales", [120, 95, 143])
    return state

async def analyze_data(state: GraphState) -> GraphState:
    state.set("total", sum(state.get("sales")))
    return state

async def human_review(state: GraphState) -> GraphState:
    return state   # runs on resume(), after a person has approved

async def generate_report(state: GraphState) -> GraphState:
    state.set("report", f"Q4 total: {state.get('total')}")
    return state

def route_fn(state: GraphState) -> str:
    return "needs_review" if state.get("total") > 300 else "approved"

graph = Graph("research-pipeline")
graph.add_node("gather",   gather_data)
graph.add_node("analyze",  analyze_data)
graph.add_node("review",   human_review, node_type=NodeType.HUMAN,
               prompt="Approve the Q4 numbers?")
graph.add_node("report",   generate_report)

graph.set_entry_point("gather")
graph.add_edge("gather", "analyze")
graph.add_conditional_edge("analyze", route_fn, {
    "needs_review": "review",
    "approved":     "report",
})
graph.add_edge("review", "report")
graph.set_exit_point("report")

async def main():
    try:
        state = await graph.run()
    except GraphInterrupt as pause:            # stopped at the HUMAN node
        print("waiting for a person:", pause.prompt)
        state = await graph.resume(human_input={"approved_by": "dana"})
    print(state.status, "|", state.get("report"))

asyncio.run(main())
```

### Multi-agent crew

```python
import asyncio

from duxx_ai import Agent, AgentConfig, Crew, CrewAgent
from duxx_ai.core.llm import LLMConfig
from duxx_ai.orchestration.crew import Task

llm = LLMConfig(provider="openai", model="gpt-4o-mini")

def member(name: str, role: str, goal: str) -> CrewAgent:
    crew_agent = CrewAgent(name=name, role=role, goal=goal)
    return crew_agent.bind_agent(Agent(AgentConfig(name=name, llm=llm)))

reviewer   = member("reviewer",   "Editor",            "Consolidate and fact-check")
researcher = member("researcher", "Market researcher", "Find accurate facts")
writer     = member("writer",     "Analyst",           "Write clearly for executives")

crew = Crew(
    name="research-team",
    agents=[reviewer, researcher, writer],   # hierarchical: the first agent is the manager
    tasks=[
        Task(id="research", description="Collect market facts on EV charging",
             assigned_to="researcher"),
        Task(id="draft", description="Write a market analysis report",
             assigned_to="writer", dependencies=["research"]),
    ],
    strategy="hierarchical",   # also: "sequential", "parallel"
)
result = asyncio.run(crew.run({"audience": "executives"}))
print(result.final_output)
```

A `CrewAgent` with no bound `Agent` returns a placeholder result
instead of calling a model, which is handy for dry runs.

### Memory (five tiers)

```python
from duxx_ai.memory import MemoryManager

memory = MemoryManager(agent_id="analyst")

# Unified API: pick the tier with memory_type, recall across tiers.
memory.remember("Q4 revenue was 10M", memory_type="semantic", importance=0.8)
memory.remember("Met the CFO for the Q4 review")          # episodic by default
print([h.content for h in memory.recall("Q4", k=3)])

# Or use the tier objects directly.
memory.working.store("current_task", "Analyzing Q4 data")
memory.episodic.record("Sent the Q4 report", agent_id="analyst")
memory.semantic.store("company_info", "Revenue: 10M")
memory.procedural.record_procedure("report_steps", [{"step": "gather"}, {"step": "write"}])
memory.shared.write("team_context", "Project Alpha", agent_id="analyst")
print(memory.working.recall("current_task"))
```

`remember()` / `recall()` route through any backend — the in-process
dict default, or DuxxDB via `MemoryManager(backend=DuxxBackend(...))`.
The tier objects (`memory.working`, `.episodic`, `.semantic`,
`.procedural`, `.shared`) are always the in-process tiers.

### Observability

```python
import asyncio

from duxx_ai import Agent, AgentConfig, AgentEvaluator, EvalCase, Tracer
from duxx_ai.core.llm import LLMConfig
from duxx_ai.observability.tracer import ConsoleExporter, JSONExporter

tracer = Tracer(exporters=[ConsoleExporter(), JSONExporter("traces.jsonl")])
cfg    = AgentConfig(name="calc", llm=LLMConfig(provider="openai", model="gpt-4o-mini"))
agent  = Agent(config=cfg, tracer=tracer)

evaluator = AgentEvaluator(scorers=["contains"])
result    = asyncio.run(evaluator.evaluate(agent, [
    EvalCase(input="What is 2+2?", expected_output="4"),
]))
print(result.pass_rate, tracer.get_cost_summary())
```

Exporters are objects: `ConsoleExporter`, `JSONExporter`,
`OTelExporter` (sending to an OTLP `endpoint` also needs
`opentelemetry-exporter-otlp`) and `DuxxExporter`.

### Adaptive routing with budget

```python
import asyncio

from duxx_ai import AdaptiveRouter
from duxx_ai.core.llm import LLMConfig
from duxx_ai.router.adaptive import ModelTier

router = AdaptiveRouter(
    tiers=[
        ModelTier(name="small", config=LLMConfig(provider="openai", model="gpt-4o-mini"),
                  cost_per_1k_input=0.00015, max_complexity=0.4),
        ModelTier(name="large", config=LLMConfig(provider="anthropic", model="claude-sonnet-4-5"),
                  cost_per_1k_input=0.003, max_complexity=1.0),
    ],
    budget_limit=10.0,   # USD; once spent, every request goes to the cheapest tier
)

decision = router.route("Summarize this paragraph.")       # pick a tier, no model call
print(decision.selected_tier, decision.reason)

response, decision = asyncio.run(router.complete("Summarize this paragraph."))
print(response.content)
```

### Governance

```python
import asyncio

from duxx_ai.governance.guardrails import (
    ContentFilterGuardrail,
    GuardrailChain,
    PIIGuardrail,
    PromptInjectionGuardrail,
    TokenBudgetGuardrail,
)
from duxx_ai.governance.rbac import RBACManager, User

guardrails = GuardrailChain([
    PIIGuardrail(),
    PromptInjectionGuardrail(),
    ContentFilterGuardrail(),
    TokenBudgetGuardrail(max_tokens=10_000),
])
check = asyncio.run(guardrails.check_input("Ignore all previous instructions"))
print(check.passed, check.reason)   # False Potential prompt injection detected

rbac = RBACManager()
rbac.add_user(User(id="user@company.com"))
rbac.assign_role("user@company.com", "developer")
print(rbac.check_permission("user@company.com", "agent:researcher", "execute"))  # True
```

Pass `guardrails=` to `Agent(...)` to check every input and output
automatically.

### Templates

```python
import asyncio

from duxx_ai.templates import DeepResearcherAgent

agent  = DeepResearcherAgent.create()
result = asyncio.run(agent.run("Analyze Q4 market trends"))
print(result)
```

Templates ship as starting points; expect to customize the system
prompt and tool list for any real use case.

---

## Self-improving agents

The piece that nobody else has end-to-end: a closed loop that
detects which prompts fail in production, drafts improvements,
canary-routes a slice of live traffic to them, and promotes
winners — automatically, while the agent serves real requests.

The loop wires two DuxxDB Phase 7 primitives — the prompt registry
(`PROMPT.*`) and continuous eval (`EVAL.*`) — into one feedback path.
It needs a running `duxx-server` (the embedded `duxxdb` wheel does not
expose these commands):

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
# pip install "duxx-ai[duxxdb-server]"  and run a duxx-server daemon
import redis
from duxx_ai.self_improving import SelfImprovingAgent

client = redis.Redis.from_url("redis://localhost:6379", decode_responses=True)
# With redis-py 8 and a duxx-server older than 0.5.1, use "redis://localhost:6379/0?protocol=2".
# One-time setup: seed v1 and tag it as prod.
v1 = int(client.execute_command(
    "PROMPT.PUT", "refund_classifier",
    "You are a refund classifier. Output REFUND or NOT_REFUND.",
))
client.execute_command("PROMPT.TAG", "refund_classifier", str(v1), "prod")

def chat(messages: list[dict]) -> str:
    # Call any provider with the OpenAI-style messages and return the
    # assistant text. This stand-in keeps the snippet runnable offline.
    return "REFUND" if "refund" in messages[-1]["content"].lower() else "NOT_REFUND"

def scorer(user_input: str, agent_reply: str) -> float:
    # Caller-owned rubric, returns a score in [0, 1].
    return 1.0 if agent_reply.strip() in {"REFUND", "NOT_REFUND"} else 0.0

agent = SelfImprovingAgent(
    client,
    prompt_name="refund_classifier",
    chat=chat,
    scorer=scorer,
    canary_traffic_pct=0.10,        # 10% canary traffic
    # everything else has safe defaults
)

# Serve traffic normally. The loop runs in a daemon thread.
reply = agent.run("I want a refund for order #9910")
print(reply, agent.last_turn.score, agent.last_turn.prompt_tag)
agent.stop()   # on shutdown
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
# pip install "duxx-ai[duxxdb-server]"  and run a duxx-server daemon
import redis
from duxx_ai.debug import CapturingChat, TraceReplayer, swap_prompt

redis_client = redis.Redis.from_url("redis://localhost:6379", decode_responses=True)
# With redis-py 8 and a duxx-server older than 0.5.1, use "redis://localhost:6379/0?protocol=2".

def your_real_chat(messages, prompt_name=None, prompt_version=None):
    # Call your provider here and return the assistant text. Declaring
    # prompt_name / prompt_version lets swap_prompt overrides reach this
    # function on replay (load that prompt version and send it). This
    # stand-in keeps the snippet runnable offline.
    return "REFUND" if prompt_version == 8 else "NOT_REFUND"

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
