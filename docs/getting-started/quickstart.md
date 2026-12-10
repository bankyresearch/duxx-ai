# Quickstart

In this quickstart you build an agent with one tool, run it, and save what
happened to memory. You can run it two ways:

- **With a real model**, using an API key you supply.
- **Offline**, with a small scripted model, so you can see every moving part
  without a key or network access.

Install first (see [Installation](installation.md)):

```bash
pip install duxx-ai
```

## 1. Define a tool

A tool is a Python function the model can ask to call. The `@tool()`
decorator turns a typed function into a `Tool`:

```python
from duxx_ai import tool


@tool(name="get_order_status", description="Look up the shipping status of an order by its ID.")
def get_order_status(order_id: str) -> str:
    fake_db = {"A100": "shipped", "A200": "processing"}
    return fake_db.get(order_id, "unknown order")
```

!!! warning "Use the parentheses"
    Write `@tool()` or `@tool(name=...)`, never a bare `@tool`. Without the
    parentheses the decorator returns a plain function, not a `Tool`.

Type hints become the JSON schema the model sees (`str` becomes `"string"`,
`int` becomes `"integer"`, and so on). Parameters without defaults are
required. More in [Tools](../guides/tools.md).

## 2. Create an agent and run it

=== "With a real model"

    Set your key (placeholder shown) and run:

    ```bash
    export OPENAI_API_KEY="sk-..."   # Windows PowerShell: $env:OPENAI_API_KEY = "sk-..."
    ```

    ```python
    import asyncio

    from duxx_ai import Agent, AgentConfig, tool
    from duxx_ai.core.llm import LLMConfig


    @tool(name="get_order_status", description="Look up the shipping status of an order by its ID.")
    def get_order_status(order_id: str) -> str:
        fake_db = {"A100": "shipped", "A200": "processing"}
        return fake_db.get(order_id, "unknown order")


    async def main() -> None:
        agent = Agent(
            config=AgentConfig(
                name="support",
                system_prompt="You are a concise support assistant.",
                llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
            ),
            tools=[get_order_status],
        )
        print(await agent.run("Where is my order A100?"))
        print("tokens used:", agent.state.total_tokens)


    asyncio.run(main())
    ```

    Any provider from [LLM providers](../concepts/llm-providers.md) works;
    change `provider` and `model` and set that provider's key.

=== "Offline (no key)"

    This version replaces the model with a scripted provider: on the first
    call it asks for the tool, and once it sees the tool result it answers.
    Everything else (tool schema, tool execution, the agent loop,
    conversation history) is the real code path.

    ```python
    import asyncio

    from duxx_ai import Agent, AgentConfig, tool
    from duxx_ai.core.llm import LLMConfig, LLMProvider, LLMResponse
    from duxx_ai.core.message import Role, ToolCall


    @tool(name="get_order_status", description="Look up the shipping status of an order by its ID.")
    def get_order_status(order_id: str) -> str:
        fake_db = {"A100": "shipped", "A200": "processing"}
        return fake_db.get(order_id, "unknown order")


    class ScriptedProvider(LLMProvider):
        """Offline stand-in for a real model: asks for a tool once, then answers."""

        async def complete(self, conversation, tools=None, system_prompt=None):
            last = conversation.messages[-1]
            if last.role == Role.TOOL:
                status = last.tool_results[0].result
                return LLMResponse(content=f"Order A100 is {status}.", model="scripted")
            return LLMResponse(
                tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "A100"})],
                model="scripted",
            )

        async def stream(self, conversation, tools=None, system_prompt=None):
            yield "streaming is not scripted"


    async def main() -> None:
        config = AgentConfig(
            name="support",
            system_prompt="You are a concise support assistant.",
            llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        )
        agent = Agent(config=config, tools=[get_order_status])
        agent.provider = ScriptedProvider(config.llm)  # swap in the offline model

        reply = await agent.run("Where is my order A100?")
        print("reply:", reply)
        print("iterations:", agent.state.iteration)


    asyncio.run(main())
    ```

    Output:

    ```text
    reply: Order A100 is shipped.
    iterations: 2
    ```

What happened during `agent.run()`:

```mermaid
sequenceDiagram
    participant U as You
    participant A as Agent
    participant M as Model
    participant T as get_order_status
    U->>A: run("Where is my order A100?")
    A->>M: conversation + tool schemas
    M-->>A: tool call get_order_status(order_id="A100")
    A->>T: execute
    T-->>A: "shipped"
    A->>M: conversation + tool result
    M-->>A: "Order A100 is shipped."
    A-->>U: final text
```

The agent loops until the model replies without tool calls, or until
`AgentConfig.max_iterations` (default 10) is reached. `run()` returns a
string.

## 3. Remember what happened

Agents do not store memory automatically. Use `MemoryManager` to save and
recall facts yourself:

```python
from duxx_ai import MemoryManager

memory = MemoryManager(agent_id="support")
memory.remember("Customer asked about order A100; it has shipped.", memory_type="episodic")

for entry in memory.recall("order A100", k=3):
    print("memory:", entry.memory_type, "|", entry.content)
```

Output:

```text
memory: episodic | Customer asked about order A100; it has shipped.
```

Without a backend this uses in-process keyword scoring. To get vector recall
and persistence, plug in DuxxDB: see [Memory tiers](../guides/memory.md) and
[Using DuxxDB](../guides/duxxdb.md).

## 4. See what the agent did

Every agent has a `Tracer`. Pass one with an exporter to see spans for each
run, model call and tool call:

```python
from duxx_ai import Agent, Tracer
from duxx_ai.observability.tracer import ConsoleExporter

agent = Agent(config=config, tools=[get_order_status], tracer=Tracer(exporters=[ConsoleExporter()]))
```

More in [Tracing and observability](../guides/tracing.md).

## Where to go next

- [Agents](../guides/agents.md): configuration, streaming, approvals, patterns.
- [Graphs](../guides/graphs.md) and [Crews](../guides/crews.md): multi-step and multi-agent workflows.
- [Tools](../guides/tools.md): the built-in tool library.
- [Governance](../guides/governance.md): guardrails, RBAC and audit logs.
