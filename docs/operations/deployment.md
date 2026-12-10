# Deployment

This page covers running Duxx AI agents in a production service:
configuration, environment variables, connecting to a DuxxDB server, and
what to watch when scaling. Duxx AI is a library, not a server: it has no
built-in HTTP API or worker process. You embed agents in your own
application (a web framework, a queue worker, a batch job).

!!! warning "Alpha software"
    Duxx AI is alpha (0.31.0). Pin the exact version you test with, read
    [Module status](../concepts/module-status.md), and review
    [Security](security.md) before exposing an agent to users.

## Install for production

```bash
pip install "duxx-ai[duxxdb-server]==0.31.0"     # once 0.31.0 is on PyPI
# until then:
pip install "duxx-ai[duxxdb-server] @ git+https://github.com/bankyresearch/duxx-ai.git@<commit-sha>"
```

Pin a commit SHA when installing from Git so builds are reproducible. Leave
out extras you do not use (`finetune` pulls in PyTorch).

## Configuration

Agents are configured with Pydantic models, so you can keep configuration in
JSON or YAML and validate it at start-up:

```python
import yaml
from duxx_ai import AgentConfig

with open("agent.yaml") as f:
    BASE_CONFIG = AgentConfig.model_validate(yaml.safe_load(f))
```

```yaml
# agent.yaml
name: support
system_prompt: You are a support assistant for Acme.
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.2
  max_tokens: 1024
fallback_llm:
  provider: anthropic
  model: claude-haiku-4-5
retry:
  max_retries: 3
  backoff_factor: 1.0
max_iterations: 6
max_conversation_messages: 60
```

Leave `api_key` out of config files; it is read from the environment.

## Environment variables

Duxx AI itself reads only provider keys and a few tool keys:

| Variable | Read by |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, ... | `LLMConfig.get_api_key()` when `api_key` is empty. Full list: [LLM providers](../concepts/llm-providers.md). |
| AWS credentials (`AWS_ACCESS_KEY_ID`, profiles, roles) | `boto3`, for the `bedrock` provider. |
| `FRED_API_KEY`, `ALPHA_VANTAGE_KEY`, `FMP_API_KEY`, `POLYGON_API_KEY`, `TIINGO_API_KEY`, `FINNHUB_API_KEY`, `INTRINIO_API_KEY` | `finagent` tools. |

There are no Duxx AI variables for the DuxxDB server URL, log level or
tracing. Pass those in code. These docs use `DUXX_SERVER_URL` as a
convention (it is the variable the test suite reads):

```python
import os
from duxx_ai.memory.storage import DuxxServerBackend

backend = DuxxServerBackend(os.environ["DUXX_SERVER_URL"], timeout=5.0)
```

Logging uses the standard `logging` module under the `duxx_ai.*` logger
names. Configure it like any other library:

```python
import logging
logging.getLogger("duxx_ai").setLevel(logging.INFO)
```

## Serve requests

Create an agent per request (or per conversation), because an `Agent`
holds conversation state and its tracer is not safe to share between
concurrent runs. Construction is cheap and makes no network calls.

```python
import asyncio
from duxx_ai import Agent, Tracer
from duxx_ai.tools.builtin import get_builtin_tools

TOOLS = get_builtin_tools(["calculator", "json_query"])


async def approve(tool_name: str, args: dict) -> bool:
    return False                                   # deny side effects by default


async def handle_request(session_history: list, user_text: str) -> str:
    agent = Agent(
        config=BASE_CONFIG.model_copy(deep=True),
        tools=TOOLS,
        tracer=Tracer(exporters=EXPORTERS),        # exporter objects can be shared
        approval_callback=approve,
    )
    for message in session_history:               # restore the conversation
        agent.conversation.add(message)
    reply = await asyncio.wait_for(agent.run(user_text), timeout=60)
    session_history[:] = agent.conversation.messages
    return reply
```

This pattern was run offline with two concurrent requests and with a
two-turn session. Store `session_history` (a list of `Message` objects; use
`m.model_dump()` / `Message.model_validate(...)` to serialise) wherever you
keep session state.

Call `handle_request()` from your framework's async request handler. In
synchronous code, use `asyncio.run(...)`.

## Connect to a DuxxDB server

For several workers or hosts, share memory and traces through one
`duxx-server`:

```python
import os
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxServerBackend
from duxx_ai.observability.duxx_exporter import DuxxExporter

DUXX_URL = os.environ["DUXX_SERVER_URL"]             # rediss://:<token>@duxx.internal:6379/0?protocol=2

memory_backend = DuxxServerBackend(DUXX_URL)          # one per worker process
EXPORTERS = [DuxxExporter(DUXX_URL, drop_on_error=True)]


def memory_for(user_id: str) -> MemoryManager:
    return MemoryManager(backend=memory_backend, agent_id=user_id)
```

- Both classes ping the server at construction and raise `ConnectionError`
  if it is unreachable, so create them at start-up to fail fast.
- Calls are synchronous. Inside an async service they block the event loop
  for one round trip each. For high throughput, run them in a thread:
  `await asyncio.to_thread(memory.recall, text, k=5)`.
- Memory metadata (tier, importance, TTL) stays in the worker that stored it;
  other workers see recalled rows as `semantic`. See
  [Using DuxxDB](../guides/duxxdb.md).
- Running and securing the server itself (TLS, auth tokens, persistence,
  metrics) is covered in the
  [DuxxDB documentation](https://duxxdb.readthedocs.io/en/latest/getting-started/installation/).

## Reliability settings

| Concern | What the code supports |
|---|---|
| Transient model errors | `AgentConfig.retry` retries on timeout, rate-limit and 5xx errors with exponential back-off. |
| Provider outage | `AgentConfig.fallback_llm` makes one call to a second provider. |
| Runaway loops | `max_iterations` caps model calls per run (default 10). |
| Slow model calls | Provider HTTP clients use a fixed 120-second timeout. Add `asyncio.wait_for` around `run()` for a request deadline. |
| Slow tools | `Tool.timeout_seconds` (default 30). |
| Rate limits | `CachedProvider(provider, rate_limit_rpm=...)` or `RateLimiter` ([LLM providers](../concepts/llm-providers.md#caching-rate-limiting-and-structured-output)). Limits are per process. |
| Long workflows | Graph checkpoints and snapshot stores (SQLite, file, Redis, Postgres, ...) in [Graphs](../guides/graphs.md). |
| Budgets | `AutonomousAgent` limits and `AdaptiveRouter(budget_limit=...)` are soft and per process. |

## Scaling notes

- **State is in process.** Conversations, tracer traces, router statistics,
  rate limiters, `AutonomousAgent` checkpoints and the default memory tiers
  live in Python objects. Use DuxxDB (memory, traces) and graph snapshot
  stores for anything that must survive a restart or be shared.
- **Memory growth.** A long-lived `Tracer` keeps every trace in
  `tracer.traces`; create tracers per request or clear the list.
- **CPU-bound work.** Sync tools run in the default thread pool;
  `python_exec` starts a new Python process per call.
- **Cost tracking** (`agent.state.total_cost`) is an estimate for a few
  model names only. Use your provider's billing data or the DuxxDB cost
  ledger for real numbers.

## Checklist

- [ ] Exact version pinned; extras limited to what you use.
- [ ] Keys in environment or secret store; none in config files or logs.
- [ ] Explicit tool lists; `approval_callback` set; code and shell tools
      removed unless isolated.
- [ ] One `Agent` and one `Tracer` per request or conversation.
- [ ] Request deadline around `agent.run()`.
- [ ] DuxxDB URL uses TLS (`rediss://`) and a token outside private networks.
- [ ] Traces and memory treated as sensitive data.

## See also

- [Security](security.md)
- [Troubleshooting](troubleshooting.md)
- [The Duxx Stack](../getting-started/duxx-stack.md)
