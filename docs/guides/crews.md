# Crews

A `Crew` runs a list of tasks with a team of role-based agents. Use it when
your workflow is "this person does this, then that person does that" and you
do not need the explicit branching of a [graph](graphs.md). This page also
covers `WorkflowAnalyzer` for analysing workflow structure.

!!! warning "Beta"
    `orchestration.crew` is Beta: it works and has tests, but the API may
    change before 1.0.

## The pieces

| Class | Import | Purpose |
|---|---|---|
| `CrewAgent` | `from duxx_ai import CrewAgent` | A role: `name`, `role`, `goal`, `backstory`. Bind a real `Agent` with `bind_agent()`. |
| `Task` | `from duxx_ai.orchestration.crew import Task` | `id`, `description`, `expected_output`, `assigned_to` (a `CrewAgent` name), `dependencies` (task ids). |
| `Crew` | `from duxx_ai import Crew` | Holds agents and tasks and runs them with a strategy. |
| `CrewResult` | returned by `run()` | `tasks` (with `result` and `status`), `final_output`. |

`CrewAgent` also has `tools`, `llm_config`, `max_iterations` and
`allow_delegation` fields. The crew does not read them: tools and model come
from the `Agent` you bind.

## Build and run a crew

```python
import asyncio
from duxx_ai import Agent, AgentConfig, Crew, CrewAgent
from duxx_ai.core.llm import LLMConfig
from duxx_ai.orchestration.crew import Task

llm = LLMConfig(provider="openai", model="gpt-4o-mini")

researcher = CrewAgent(name="researcher", role="Market researcher", goal="Find accurate facts")
researcher.bind_agent(Agent(AgentConfig(name="researcher", llm=llm)))

writer = CrewAgent(name="writer", role="Technical writer", goal="Write clearly for executives")
writer.bind_agent(Agent(AgentConfig(name="writer", llm=llm)))

crew = Crew(
    name="report-team",
    agents=[researcher, writer],
    tasks=[
        Task(id="research", description="Collect three facts about solar power",
             assigned_to="researcher"),
        Task(id="draft", description="Write a paragraph from the facts",
             assigned_to="writer", dependencies=["research"]),
    ],
    strategy="sequential",
)

result = asyncio.run(crew.run({"audience": "executives"}))
print(result.final_output)
for t in result.tasks:
    print(t.id, t.status)
```

`run()` takes an optional **dict** of shared input. Passing a plain string
raises `ValueError`.

For each task the crew builds this prompt and calls the bound agent's
`run()`:

```text
You are <role>. <backstory>

Your goal: <goal>

Task: <description>

Expected output: <expected_output>          (if set)

Context from previous tasks: <task.context> (if any)
```

`task.context` contains the shared input dict plus the results of completed
tasks, keyed by task id.

## Strategies

| `strategy` | Order | `final_output` |
|---|---|---|
| `"sequential"` (default) | Tasks in list order. Results of listed `dependencies` are copied into the task's context. | Result of the last task in the list. |
| `"parallel"` | Tasks are grouped into dependency levels; each level runs concurrently with `asyncio.gather`. | Result of the last task in the list. |
| `"hierarchical"` | Tasks run in list order, then the **first** agent in `agents` acts as manager and reviews all results. | The manager's consolidated answer. |

Any other value raises `ValueError`.

!!! note "Dependencies in sequential mode"
    Sequential mode does not reorder tasks. List tasks in dependency order;
    a dependency that has not run yet is simply skipped.

## Try a crew without a model

If a `CrewAgent` has no bound agent, its tasks return a placeholder string
instead of calling a model. That makes it easy to test task wiring. This
script was run for these docs:

```python
import asyncio
from duxx_ai import Crew, CrewAgent
from duxx_ai.orchestration.crew import Task

researcher = CrewAgent(name="researcher", role="Market researcher", goal="Find facts")
writer = CrewAgent(name="writer", role="Technical writer", goal="Write clearly")

crew = Crew(
    agents=[researcher, writer],
    tasks=[
        Task(id="research", description="Collect three facts about solar power", assigned_to="researcher"),
        Task(id="draft", description="Write a paragraph from the facts", assigned_to="writer",
             dependencies=["research"]),
    ],
)
result = asyncio.run(crew.run({"audience": "executives"}))
print(result.final_output)
print(sorted(result.tasks[1].context))
```

```text
[Technical writer] Completed: Write a paragraph from the facts
['audience', 'research']
```

A task assigned to an unknown agent name returns
`Error: Agent '<name>' not found in crew` as its result rather than raising.

## Crews compared with other options

| Need | Use |
|---|---|
| Fixed task list, role prompts | `Crew` |
| Branches, loops, human approval, typed state | [Graphs](graphs.md) |
| One agent delegating to specialists at run time | `AgentHandoff` or `OrchestratorWorker` ([Agents](agents.md#agent-patterns)) |
| Model plans its own steps | `AutonomousAgent` ([Autonomous agents](autonomous-agents.md)) |

## Analyse a workflow

`duxx_ai.orchestration.analytics.WorkflowAnalyzer` computes structural
metrics for a workflow: critical path, bottlenecks, parallel groups, single
points of failure, and exports to Mermaid, DOT, JSON and other formats.

It uses [NetworkX](https://networkx.org/) when installed
(`pip install networkx`). Without it, a basic fallback still returns the
critical path, depth and Mermaid output, but centrality, bottleneck and
community metrics stay empty.

```python
from duxx_ai.orchestration.analytics import WorkflowAnalyzer

analyzer = WorkflowAnalyzer(
    nodes=["research", "draft", "review", "publish"],
    edges=[("research", "draft"), ("draft", "review"), ("review", "publish")],
)
report = analyzer.full_report()
print(report.critical_path)   # ['research', 'draft', 'review', 'publish']
print(analyzer.to_mermaid())
```

```text
graph LR
    research --> draft
    draft --> review
    review --> publish
```

Build an analyzer from existing workflows with
`WorkflowAnalyzer.from_graph(graph)` (a `Graph`) or
`WorkflowAnalyzer.from_flow_graph(compiled)` (a compiled `FlowGraph`).
`report.summary()` returns a readable text report and `report.to_dict()` a
dict. Many more graph-theory methods (`shortest_path`, `find_cycles`,
`to_dot`, `to_json`, ...) are available; most need NetworkX. The module has
no tests in the repository.

## See also

- [Graphs](graphs.md)
- [Agents](agents.md)
- See the API reference: [Orchestration](../reference/orchestration.md)
