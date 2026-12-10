# Troubleshooting

Common errors and surprises, with their cause and fix. The error messages
below were reproduced on the 0.31.0 branch.

## Installation and imports

**`ImportError: cannot import name 'Graph' from 'duxx_ai.orchestration'`**
(also `Crew`, `AdaptiveRouter`, `GuardrailChain`, `Tracer` from their
packages)
:   Those subpackages do not re-export their classes. Import from the
    top-level package or the module:
    `from duxx_ai import Graph, Crew, AdaptiveRouter, GuardrailChain, Tracer`
    or `from duxx_ai.orchestration.graph import Graph`.

**`ImportError: DuxxBackend requires the 'duxxdb' package`**
:   `pip install "duxx-ai[duxxdb]"`.

**`ImportError: DuxxServerBackend requires the 'redis' package`** /
**`DuxxExporter requires the 'redis' package`**
:   `pip install "duxx-ai[duxxdb-server]"`.

**`ImportError: boto3 is required for Bedrock`**
:   `pip install boto3`.

**`DuxxBackend`, `DuxxExporter` or `InProcessBackend` not found after `pip install duxx-ai`**
:   They were added in 0.31.0. Upgrade with `pip install -U duxx-ai`.

**pip refuses to install a newer `duxxdb` with `duxx-ai[duxxdb]`**
:   The extra pins `duxxdb>=0.5.0,<0.6` (0.31.0 and earlier pinned
    `<0.2.0`). See [Using DuxxDB](../guides/duxxdb.md#version-compatibility).

## Model calls

**`httpx.LocalProtocolError: Illegal header value b'Bearer '`**
:   The API key is empty. Set the provider's environment variable (for
    example `OPENAI_API_KEY`) or `LLMConfig(api_key=...)`. Variable names are
    listed in [LLM providers](../concepts/llm-providers.md).

**`httpx.HTTPStatusError: Client error '401 Unauthorized'`** (or 403, 404)
:   Wrong key, wrong `base_url`, or a model name the provider does not know.
    4xx errors are not retried.

**`ValueError: Unknown provider: ...`**
:   The `provider` string is not in `duxx_ai.core.llm.PROVIDERS`. Check the
    spelling (keys are lower-case, for example `azure_openai`, `llama_api`).

**`KeyError: 'name'` with `provider="google"`**
:   Known bug: the Gemini provider fails when the agent has tools. Use it
    without tools or through `openrouter`.

**Requests go to a URL containing `YOUR_RESOURCE`, `{account_id}` or similar**
:   Providers such as `azure_openai`, `cloudflare`, `runpod`, `modal`,
    `baseten`, `snowflake_cortex` and `databricks` need `base_url` set.

**`RuntimeError: asyncio.run() cannot be called from a running event loop`**
:   You are in Jupyter or another async context. Use `await agent.run(...)`
    instead of `asyncio.run(...)`.

## Agents and tools

**`TypeError: Agent.__init__() got an unexpected keyword argument 'llm_config'`**
:   Put the model in the config: `Agent(config=AgentConfig(llm=LLMConfig(...)))`.

**`AttributeError: 'function' object has no attribute 'name'`** when creating an agent
:   A tool was decorated with bare `@tool`. Use `@tool()` or
    `@tool(name=..., description=...)`.

**The agent returns `Agent reached maximum iterations without a final response.`**
:   The model kept calling tools. Raise `AgentConfig.max_iterations`, make
    tool results clearer, or check that tools are not failing repeatedly
    (failures appear in the `tool.<name>` spans as `tool.error`).

**The agent returns `Blocked by guardrail: ...`**
:   An input or output guardrail rejected the text; this is returned as the
    answer, not raised. See [Governance](../guides/governance.md).

**A tool that requires approval ran without asking**
:   No `approval_callback` was set; the agent auto-approves and logs a
    warning. See [Agents](../guides/agents.md#approve-sensitive-tools).

**Tool returns `Tool timed out after 30.0s`**
:   Increase `Tool.timeout_seconds` on that tool.

**`python_exec` fails on Windows with `PermissionError: [WinError 32]`**
:   Known bug: the temporary script file is still open when the child
    process starts. Run on Linux/macOS or use your own code-execution tool.

**`finagent` or MCP tools fail inside an agent with a `TypeError`**
:   Known bug in how those tools are bound; see [Tools](../guides/tools.md)
    and [MCP tools](../guides/mcp.md) for the workaround.

**`agent.stream()` does not call tools or remember the reply**
:   By design on this branch; use `run()` for tool use.

**`agent.batch()` ignores the provider I assigned to `agent.provider`**
:   `batch()` and `spawn_subagent()` build new agents from the config.
    Register your provider class in `PROVIDERS` and reference it by name.

**A template uses `gpt-4o` even though I passed another model**
:   Known bug: templates drop `llm_config`. Set `agent.config.llm` and
    `agent.provider` after `create()`; see
    [Agent templates](../guides/templates.md#known-issue-llm_config-is-ignored).

## Memory

**`AttributeError: 'MemoryManager' object has no attribute 'store'`**
:   Use `memory.remember(...)`, or a tier: `memory.working.store(key, value)`.

**`ValueError: embedding not provided on MemoryEntry and no embedder configured on DuxxBackend`**
:   Pass `embedding=` and `query_embedding=`, or give `DuxxBackend` an
    `embedder` function.

**`ValueError: embedding has dim N, store expects M`**
:   Your embedding model's output size differs from `DuxxBackend(dim=...)`.

**`recall()` does not return working, procedural or shared entries**
:   Without a backend, `recall()` searches only the episodic and semantic
    tiers. Use a backend, or read those tiers directly.

**After a restart, recalled entries all have `memory_type="semantic"`**
:   Only text, vector and key are persisted in DuxxDB; tier and metadata are
    not. See [Memory tiers](../guides/memory.md#duxxbackend-embedded-duxxdb).

**Deleted entries come back after restarting with `InProcessBackend(storage_path=...)`**
:   The JSON-lines file is append-only; deletes are not recorded.

## DuxxDB server

**`ConnectionError: ... 'list' object has no attribute 'get'`**
:   redis-py 8 against a duxx-server 0.4.x, which doesn't answer the
    `HELLO 3` handshake. Upgrade the server to 0.5.1 or later, or add
    `/0?protocol=2` to the URL (or pass `protocol=2` to `redis.Redis`).

**`TimeoutError: Timeout reading from ...` on some commands**
:   redis-py 8 against duxx-server 0.5.0, which sends nil replies (a
    missing prompt, run or budget) in a form RESP3 clients can't read.
    Upgrade the server to 0.5.1, or add `/0?protocol=2` to the URL.

**`ConnectionError: Could not reach duxx-server at ...`**
:   Check the server is running, the host and port, `redis://` versus
    `rediss://` (TLS), and the token in the URL.

**Server tests are skipped**
:   They run only when `DUXX_SERVER_URL` is set and `redis` is installed.

## Tracing

**Log line `Exporter str failed: 'str' object has no attribute 'export'`**
:   `Tracer(exporters=["console"])` was given strings. Pass objects:
    `Tracer(exporters=[ConsoleExporter()])`.

**`OTLP exporter not available` warning and nothing reaches the collector**
:   `pip install opentelemetry-exporter-otlp`.

**Spans from different requests appear in one trace**
:   A tracer was shared by concurrent runs. Use one `Tracer` per run.

## Crews, graphs and routing

**`ValueError: dictionary update sequence element #0 has length 1; 2 is required`** from `Crew.run`
:   `Crew.run()` takes a dict. Use `crew.run({"topic": "..."})`.

**`TypeError: object RoutingDecision can't be used in 'await' expression`**
:   `AdaptiveRouter.route()` is synchronous. Use `await router.complete(...)`
    to route and call the model.

**Graph problems** (interrupts, resume, loops)
:   See the limitations list in [Graphs](../guides/graphs.md#known-limitations).

## CLI

**`duxx-ai tools list` shows only eight tools**
:   The CLI does not load domain tool modules; see
    [Command-line interface](../guides/cli.md#duxx-ai-tools-list-d-domain).

**`duxx-ai --version` prints 0.1.0**
:   Fixed in 0.31.0; before that the version was hard-coded in the CLI.
    Upgrade, or use `duxx-ai info`, which shows the installed version.

**Garbled characters or `UnicodeEncodeError` in a Windows console**
:   Set `PYTHONIOENCODING=utf-8` (PowerShell: `$env:PYTHONIOENCODING = "utf-8"`).

## Still stuck?

Search or open an issue at
[github.com/bankyresearch/duxx-ai/issues](https://github.com/bankyresearch/duxx-ai/issues)
with your Duxx AI version (`duxx-ai info`), Python version, the full
traceback and a minimal script. Remove API keys and tokens before posting.
