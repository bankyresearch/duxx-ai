# Orchestration

`duxx_ai.orchestration` contains the graph engines and multi-agent
crews: `Graph` (DAG with conditional edges and reducers), the typed
`FlowGraph` in `state_graph` (streaming and checkpointing), `Crew`
(sequential, parallel and hierarchical runners), state channels, and
optional graph analytics.

!!! warning "Beta"
    `orchestration.graph` and `orchestration.crew` are **Beta**. The
    analytics module needs the optional `networkx` package, which is not
    part of any `duxx-ai` extra.

Guides: [Graphs](../guides/graphs.md), [Crews](../guides/crews.md).

::: duxx_ai.orchestration.graph
    options:
      show_root_full_path: true

::: duxx_ai.orchestration.state_graph
    options:
      show_root_full_path: true

::: duxx_ai.orchestration.crew
    options:
      show_root_full_path: true

::: duxx_ai.orchestration.channels
    options:
      show_root_full_path: true

::: duxx_ai.orchestration.analytics
    options:
      show_root_full_path: true
