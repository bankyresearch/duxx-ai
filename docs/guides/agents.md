# Agents

An `Agent` sends a conversation to a model, runs the tools the model asks
for, and repeats until the model gives a final answer. This guide covers how
to configure agents, run and stream them, control tool approvals, and use the
higher-level patterns, middleware and output parsers built on top.

If you have not built an agent yet, start with the
[Quickstart](../getting-started/quickstart.md).

## Create an agent

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.llm import LLMConfig

agent = Agent(
    config=AgentConfig(
        name="analyst",
        system_prompt="You are a careful data analyst.",
        llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.2),
        max_iterations=8,
    ),
    tools=[...],                 # list of Tool objects, optional
)
```

`Agent(...)` arguments:

| Argument | Type | Default | Purpose |
|---|---|---|---|
| `config` | `AgentConfig \| None` | `AgentConfig()` | Everything below. |
| `tools` | `list[Tool] \| None` | `None` | Tools the model may call. See [Tools](tools.md). |
| `guardrails` | `GuardrailChain \| None` | `None` | Input and output checks. See [Governance](governance.md). |
| `tracer` | `Tracer \| None` | new `Tracer()` | Span collection. See [Tracing](tracing.md). |
| `approval_callback` | `async (tool_name, args) -> bool` | `None` | Approves tools marked `requires_approval`. |

Creating an agent does not contact the model, so it never fails for a missing
API key; the first `run()` does.

### `AgentConfig` fields

| Field | Default | Purpose |
|---|---|---|
| `name` | `"agent"` | Used in span names and message metadata. |
| `description` | `""` | Free text. |
| `system_prompt` | `"You are a helpful AI assistant."` | Sent with every model call. |
| `llm` | `LLMConfig()` (OpenAI `gpt-4o`) | Model settings. See [LLM providers](../concepts/llm-providers.md). |
| `fallback_llm` | `None` | One extra attempt on this model if the primary keeps failing. |
| `retry` | `RetryConfig(max_retries=3, backoff_factor=1.0)` | Retries on timeout, rate-limit and 5xx errors. |
| `max_iterations` | `10` | Maximum model calls per `run()`. |
| `max_conversation_messages` | `100` | History size before compression (see below). |
| `tags` | `{}` | Free-form labels. |
| `tools` | `[]` | Not read by `Agent`; pass `Tool` objects with `tools=`. The [CLI](cli.md) uses a top-level `tools` list instead. |
| `max_tokens_per_turn` | `4096` | Not read by `Agent`; set `LLMConfig.max_tokens` instead. |

## Run an agent

`run()` is a coroutine and returns the final text:

```python
import asyncio

answer = asyncio.run(agent.run("Summarise last quarter's sales."))
```

Inside async code, `await agent.run(...)`.

- History is kept on `agent.conversation`. A second `run()` continues the same
  conversation. Call `agent.reset()` to start fresh (it also clears
  `agent.state`).
- `agent.state` holds `iteration`, `total_tokens`, `total_cost` (a rough
  estimate, see [LLM providers](../concepts/llm-providers.md#cost-tracking)),
  `status` (`idle`, `running`, `error`) and `last_error`.
- If the model never stops calling tools, `run()` returns
  `"Agent reached maximum iterations without a final response."`.
- If guardrails block the input or output, `run()` returns a string starting
  with `Blocked by guardrail:` or `Response blocked by guardrail:` instead of
  raising.
- `run()` also accepts `context: dict | None`. It is accepted for
  compatibility with patterns and crews but is not added to the prompt; put
  context in the input text or system prompt.

### History compression

When the conversation exceeds `max_conversation_messages`, the agent keeps
the most recent half and replaces the rest with one system message holding
the first 100 characters of up to ten older messages. This is truncation, not
an LLM summary.

## Stream tokens

```python
async for token in agent.stream("Write a haiku about rivers."):
    print(token, end="", flush=True)
```

!!! warning "Streaming limits"
    `stream()` makes a single model call. It does not run tools, apply
    guardrails, trace, or append the reply to `agent.conversation` (the user
    message is appended). Use `run()` when you need tools.

## Approve sensitive tools

Tools created with `requires_approval=True` (for example `bash_exec` and
`write_file`) call your `approval_callback` first:

```python
async def approve(tool_name: str, args: dict) -> bool:
    print(f"Agent wants to run {tool_name} with {args}")
    return tool_name != "bash_exec"


agent = Agent(config=config, tools=tools, approval_callback=approve)
```

If the callback returns `False`, the model receives the error
`Tool '<name>' execution was denied by approval callback`.

!!! danger "No callback means auto-approve"
    When `approval_callback` is not set, tools that require approval run
    anyway and only a warning is logged. Always set a callback in production.
    See [Security](../operations/security.md).

## Run many inputs

```python
answers = await agent.batch(["question 1", "question 2", "question 3"], max_concurrency=5)
```

`batch()` creates a fresh `Agent` from `agent.config` for each input, so the
inputs do not share history. Because the new agents are built from the
config, a provider you assigned directly to `agent.provider` is not reused;
register custom providers in `PROVIDERS` instead (see
[Write your own provider](../concepts/llm-providers.md#write-your-own-provider)).

## Sub-agents and plan-and-execute

```python
summary = await agent.spawn_subagent(
    task="List three risks in this contract: ...",
    system_prompt="You are a contract lawyer.",   # default: parent's prompt
    tools=None,                                   # default: parent's tools
    isolated=True,                                # fresh conversation
)

result = await agent.plan_and_execute("Prepare a launch checklist for a mobile app", max_subtasks=5)
print(result["plan"], result["final_answer"])
```

- `spawn_subagent()` builds a child `Agent` with the parent's model, retry,
  guardrails, tracer and approval callback, runs one task, and adds the
  child's token and cost totals to the parent. `context` is only injected
  (as system messages) when `isolated=False`.
- `plan_and_execute()` asks the model for a numbered list of subtasks, runs
  each in an isolated sub-agent, then asks the model to synthesise a final
  answer. It returns `{"objective", "plan", "results", "final_answer"}`.

## Messages and conversations

`duxx_ai.core.message` defines the data the agent loop works with:

| Class | Key fields |
|---|---|
| `Role` | `SYSTEM`, `USER`, `ASSISTANT`, `TOOL`, `ORCHESTRATOR` (string enum) |
| `Message` | `role`, `content`, `tool_calls`, `tool_results`, `metadata`, `timestamp`, `agent_id` |
| `ToolCall` | `id`, `name`, `arguments` |
| `ToolResult` | `tool_call_id`, `name`, `result`, `error`, `duration_ms` |
| `Conversation` | `messages`, `add()`, `get_history(last_n=None)`, `last_message`, `to_dicts(provider="openai")` |

`Conversation.to_dicts()` produces the OpenAI or Anthropic message format,
including tool calls and tool results.

```python
from duxx_ai import Message, Role

agent.conversation.add(Message(role=Role.SYSTEM, content="The user is on the Pro plan."))
for m in agent.conversation.get_history(last_n=4):
    print(m.role.value, m.content[:60])
```

## Pre- and post-model hooks

`Agent.add_pre_hook()` and `Agent.add_post_hook()` exist, but on this branch
the agent loop never calls the registered hooks, and the hook lists are
shared by every `Agent` instance (they are class attributes). Do not rely on
them. To transform requests or responses, wrap the provider instead:

```python
from duxx_ai.core.llm import LLMProvider


class RedactingProvider(LLMProvider):
    def __init__(self, inner):
        super().__init__(inner.config)
        self.inner = inner

    async def complete(self, conversation, tools=None, system_prompt=None):
        response = await self.inner.complete(conversation, tools, system_prompt)
        response.content = response.content.replace("SECRET", "[redacted]")
        return response

    async def stream(self, conversation, tools=None, system_prompt=None):
        async for token in self.inner.stream(conversation, tools, system_prompt):
            yield token


agent.provider = RedactingProvider(agent.provider)
```

## Middleware

`duxx_ai.core.middleware` provides middleware objects with `before_call()`
and `after_call()` methods. They are standalone helpers: the `Agent` does not
run them automatically. Call them around your own model calls or inside a
custom provider.

| Class | Constructor | What it does |
|---|---|---|
| `PromptCacheMiddleware` | `ttl_seconds=300, max_entries=1000` | Caches responses keyed on the last 5 messages and system prompt; `stats` property. |
| `ContentModerationMiddleware` | `block_pii=True, block_profanity=False, block_injection=True, custom_blocked_patterns=None, action="block"` | Regex checks for SSN / card / email patterns, a small profanity list, common injection phrases and your patterns. `action` is `"block"`, `"redact"` or `"warn"`. |
| `LoggingMiddleware` | `log_prompts=True, log_responses=False, logger_name="duxx_ai.llm"` | Logs each call and its duration. |
| `RateLimitMiddleware` | `max_calls_per_minute=60` | Sleeps when the per-minute limit is reached. |
| `MiddlewareChain` | `middlewares=None` | Runs `before_call` in order (stops at the first block) and `after_call` in reverse. |

```python
from duxx_ai import Message, Role
from duxx_ai.core.message import Conversation
from duxx_ai.core.middleware import ContentModerationMiddleware, LoggingMiddleware, MiddlewareChain

chain = MiddlewareChain([ContentModerationMiddleware(block_pii=True), LoggingMiddleware()])

conv = Conversation()
conv.add(Message(role=Role.USER, content="my ssn is 123-45-6789"))
meta = await chain.before_call(conv, "system prompt")
print(meta.get("_blocked"), meta.get("_block_reason"))   # True Content moderation: pii
print(await chain.after_call("contact me at a@b.com", {}))  # [Response blocked by content moderation]
```

For checks that the agent enforces itself, use guardrails; see
[Governance](governance.md).

## Parse structured output

`duxx_ai.core.parsers` turns model text into Python data. Every parser has
`parse(text)` and `get_format_instructions()` (text you can append to a
prompt). Parsers raise `ParseError` on failure.

| Parser | Returns | Notes |
|---|---|---|
| `JSONOutputParser()` | `dict` | Accepts raw JSON, fenced code blocks, or the first `{...}` in the text. |
| `PydanticOutputParser(Model)` | `Model` instance | JSON parsing plus Pydantic validation. |
| `MarkdownOutputParser(sections=None)` | `dict[str, str]` | Splits on `#`, `##` and `###` headings; `sections` filters by heading name. |
| `RegexOutputParser(pattern)` | `dict[str, str]` | Named groups of the first match. |
| `ListOutputParser()` | `list[str]` | Numbered or bulleted lines. |
| `XMLOutputParser(tags=None)` | `dict` | Contents of the given tags. |
| `YAMLOutputParser()` | `dict` | Simple line-based `key: value` parser (flat data only; not PyYAML). |
| `CSVOutputParser()` | `list[dict[str, str]]` | First row is the header. |
| `EnumOutputParser(choices)` | `str` | Returns the matching choice (case-insensitive). |
| `RetryParser(parser, max_retries=2)` | as wrapped | Does not retry by itself: records each failure in `last_errors` and re-raises, and adds the last error to `get_format_instructions()` so your next prompt can ask for a fix. |

```python
from pydantic import BaseModel
from duxx_ai.core.parsers import ListOutputParser, PydanticOutputParser


class Sentiment(BaseModel):
    label: str
    score: float


PydanticOutputParser(Sentiment).parse('{"label": "pos", "score": 0.9}')  # Sentiment(label='pos', score=0.9)
ListOutputParser().parse("1. apples\n2. pears\n- plums")                # ['apples', 'pears', 'plums']
```

To make the model produce the format and retry on errors in one call, use
`with_structured_output_async()` from `duxx_ai.core.llm`
(see [LLM providers](../concepts/llm-providers.md#caching-rate-limiting-and-structured-output)).

## Agent patterns

`duxx_ai.core.patterns` contains multi-call strategies that wrap one or more
`Agent` objects. They all work by calling `agent.run()` with prompts that
ask for a specific format, so their quality depends on the model following
that format. None of them has tests in the repository.

| Class | Construct | Run | What it does |
|---|---|---|---|
| `ReActAgent` | `ReActAgent(agent, max_iterations=10, reflection_threshold=3, verify_answer=True)` | `await react.run(query)` returns `ReActTrace` | Thought / action / observation loop with a reflection prompt when stuck and an optional verification pass. Temporarily replaces the agent's system prompt and resets its history. |
| `AgentHandoff` | `AgentHandoff().register(name, agent, description)` | `handoff.as_tools()` | Turns registered agents into `transfer_to_<name>` tools for a triage agent; records `history`. |
| `SelfImprovingAgent` | `SelfImprovingAgent(agent, self_judge=True, skill_threshold=0.8, skill_persistence_path=None, max_experience_buffer=100)` | `await sia.run(query)`, `sia.reward(...)`, `sia.stats` | Self-scores answers and saves high-scoring ones as reusable "skills" (optionally to a JSON file). Not the same as the DuxxDB-backed [self-improving loop](self-improving.md). |
| `TeachableAgent` | `TeachableAgent(agent, memory_path=None, auto_learn=True)` | `await ta.run(message)`, `teach()`, `correct()`, `forget()`, `knowledge` | Extracts facts and preferences from conversations and injects them into later prompts. |
| `EvaluatorOptimizer` | `EvaluatorOptimizer(generator, evaluator=None, threshold=0.8, max_iterations=3)` | `await eo.run(task)` returns `OptimizationResult` | Generate, score, revise until the score reaches the threshold. |
| `OrchestratorWorker` | `OrchestratorWorker(orchestrator).add_worker(name, agent, description)` | `await ow.run(task)` returns `str` | The orchestrator splits the task into JSON subtasks, workers run them in priority order, the orchestrator synthesises. If the plan is not valid JSON, the whole task goes to the first worker. |
| `ParallelGuardrails` | `ParallelGuardrails().add(name, fn, mode)` | `await pg.check_input(text)` | Runs check functions `fn(text) -> (passed, message)` in `BLOCKING`, `NON_BLOCKING` or `PASSIVE` mode. |
| `AgenticRAG` | `AgenticRAG(agent, retriever=None, max_hops=2, top_k=5)` | `await rag.query(q)` returns `RAGResult` | Query rewriting and multi-hop retrieval over a retriever you supply. See [RAG](rag.md). |

Example: a triage agent that hands off to specialists.

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.patterns import AgentHandoff

refunds = Agent(AgentConfig(name="refunds", system_prompt="You process refund requests."))
billing = Agent(AgentConfig(name="billing", system_prompt="You answer billing questions."))

handoff = AgentHandoff()
handoff.register("refunds", refunds, "Handles refund requests")
handoff.register("billing", billing, "Handles invoices and payment methods")

triage = Agent(AgentConfig(name="triage", system_prompt="Route the user to the right team."),
               tools=handoff.as_tools())
reply = await triage.run("I want a refund for order 9910")
print([h.target_agent for h in handoff.history])
```

For goal-driven agents that plan and reflect on their own, see
[Autonomous and deep agents](autonomous-agents.md).

## See also

- [Tools](tools.md) and [MCP tools](mcp.md)
- [Graphs](graphs.md) and [Crews](crews.md) for multi-agent workflows
- [Memory tiers](memory.md)
- See the API reference: [Core](../reference/core.md)
