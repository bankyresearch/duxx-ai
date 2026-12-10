# Core

`duxx_ai.core` holds the building blocks every other module uses: the
`Agent` and its configuration, the `Tool` abstraction and `@tool`
decorator, conversation messages, LLM provider configuration, and the
higher-level agent patterns (ReAct, handoffs, orchestrator-worker and
so on).

!!! success "Stable"
    `Agent`, `AgentConfig`, `Tool`, `tool`, `Message` and `Role` are
    marked **Stable** in the [module status table](../concepts/module-status.md).
    The other modules on this page (autonomous and deep agents,
    patterns, middleware, parsers) live in the same package but are not
    covered by that label. Treat them as Beta: they work, but their API
    may change before 1.0.

Guides: [Agents](../guides/agents.md),
[Autonomous and deep agents](../guides/autonomous-agents.md),
[Tools](../guides/tools.md), [LLM providers](../concepts/llm-providers.md).

::: duxx_ai.core.agent
    options:
      show_root_full_path: true

::: duxx_ai.core.tool
    options:
      show_root_full_path: true

::: duxx_ai.core.message
    options:
      show_root_full_path: true

::: duxx_ai.core.llm
    options:
      show_root_full_path: true

::: duxx_ai.core.autonomous
    options:
      show_root_full_path: true

::: duxx_ai.core.deep_agent
    options:
      show_root_full_path: true

!!! note "Two classes named SelfImprovingAgent"
    `duxx_ai.core.patterns.SelfImprovingAgent` (below) is an in-process
    pattern that keeps a skill library built from rewarded interactions.
    It is unrelated to
    [`duxx_ai.self_improving.SelfImprovingAgent`](self-improving.md), the
    DuxxDB-backed closed loop described in the
    [Self-improving loop guide](../guides/self-improving.md).

::: duxx_ai.core.patterns
    options:
      show_root_full_path: true

::: duxx_ai.core.middleware
    options:
      show_root_full_path: true

::: duxx_ai.core.parsers
    options:
      show_root_full_path: true
