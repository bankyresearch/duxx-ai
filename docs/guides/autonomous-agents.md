# Autonomous and deep agents

A plain [`Agent`](agents.md) answers one message at a time. This page covers
two goal-driven variants:

- **`AutonomousAgent`** (`duxx_ai.core.autonomous`): give it a goal, and it
  plans steps, runs them, scores its own work and adapts, within a budget.
- **`DeepAgent`** (`duxx_ai.core.deep_agent`): wraps an existing agent with a
  file workspace and a planning tool for long tasks.

The same module also has `A2AProtocol` for agent-to-agent messaging.

!!! warning "Not rated"
    These modules are not in the README status table and have no tests in the
    repository. Treat them as Beta at best. The examples below were run
    offline with a scripted model.

## AutonomousAgent

### How it works

```mermaid
flowchart LR
    G[Goal] --> P[Plan: model returns a JSON list of steps]
    P --> E[Execute next ready step]
    E --> R[Reflect: reviewer model scores 0-1]
    R --> A{Adapt}
    A -- should_retry --> E
    A -- should_replan --> P2[Add 1-3 new steps]
    P2 --> E
    A -- continue --> B{Budget left and steps pending?}
    B -- yes --> E
    B -- no --> S[Synthesise final answer]
    S --> F[Final review; refine once if below quality_threshold]
```

Two internal agents do the work: an executor (`<name>-exec`, with your tools
and system prompt, up to 15 tool iterations per step) and a reviewer
(`<name>-reflect`, no tools). Steps run one at a time; a step starts only
when the steps it depends on are complete.

### Create and run

```python
import asyncio
from duxx_ai import AutonomousAgent, ReasoningStrategy

agent = AutonomousAgent(
    name="analyst",
    system_prompt="You are a senior research analyst.",
    tools=[...],                         # optional Tool objects
    llm_provider="openai",
    llm_model="gpt-4o",
    reflection_model="gpt-4o-mini",      # cheaper model for reviews
    strategy=ReasoningStrategy.PLAN_AND_SOLVE,
)

trace = asyncio.run(agent.achieve(
    "Compare three open-source vector databases for a small team",
    max_steps=15,
    max_cost=0.50,
    max_time=300,
    quality_threshold=0.8,
))
print(trace.status.value)
print(trace.final_answer)
```

Constructor arguments:

| Argument | Default | Notes |
|---|---|---|
| `name` | `"autonomous"` | Prefix for the internal agents. |
| `system_prompt` | `"You are a highly capable autonomous AI agent."` | Executor prompt. |
| `tools` | `None` | Executor tools. Add later with `add_tool()` / `add_tools()`. |
| `llm_provider`, `llm_model` | `"openai"`, `"gpt-4o"` | Used to build `LLMConfig(provider, model)`. The API key comes from the provider's environment variable; there is no `api_key` argument. |
| `strategy` | `ReasoningStrategy.REACT` | One of `REACT`, `CHAIN_OF_THOUGHT`, `TREE_OF_THOUGHT`, `REFLEXION`, `PLAN_AND_SOLVE`. Only the strategy name is written into the planning prompt; the execution loop is the same for all strategies. |
| `reflection_model` | `None` (same as `llm_model`) | Model for the reviewer, same provider. |
| `on_step_complete` | `None` | Plain (non-async) callback receiving each `PlanStep`. |
| `on_reflection` | `None` | Plain callback receiving each `Reflection`. |

`achieve()` arguments: `goal`, `max_steps=30`, `max_cost=5.0` (USD),
`max_time=600.0` (seconds), `quality_threshold=0.7`. It also accepts
`stream=False`, which is ignored; use `achieve_stream()` instead.

### Read the result

`achieve()` returns an `ExecutionTrace`:

| Field | Meaning |
|---|---|
| `status` | `GoalStatus`: `ACHIEVED`, `FAILED`, `BUDGET_EXCEEDED` (also `ACTIVE`, `PAUSED`, `TIMEOUT` exist). |
| `final_answer` | The synthesised (and possibly refined) answer, or `"Error: ..."` if something raised. |
| `plan` | List of `PlanStep` (`id`, `description`, `status`, `result`, `quality_score`, `attempts`, `error`, ...). |
| `reflections` | One `Reflection` per step plus a final one. |
| `belief` | Known facts, unknowns and a confidence score updated as steps finish. |
| `budget` | `ExecutionBudget` with `steps_used`, `tokens_used`, `cost_used`. |
| `to_dict()` | JSON-friendly summary. |

`achieve()` does not raise on model errors: any exception sets
`status=FAILED` and puts the message in `final_answer`. Check `status`.

Budget notes: `steps_used` counts planning and replanning calls as well as
executed steps. `cost_used` relies on the agent's cost estimate, which is
`0.0` for most model names (see
[LLM providers](../concepts/llm-providers.md#cost-tracking)), so `max_cost`
only takes effect for the few priced models. Use `max_steps` and `max_time`
as your real limits.

### Retries and replanning

After each step the reviewer returns JSON with `quality_score`,
`should_retry` and `should_replan`. A step is retried at most three times in
total (`PlanStep.max_attempts`). On `should_replan`, the remaining pending
steps are marked `REPLANNED` and the executor proposes one to three new
steps. If a step fails for good, steps that depend on it never run and the
agent moves on to synthesis.

### Stream events

```python
async for event in agent.achieve_stream("Explain tides", max_steps=10):
    print(event["type"])      # step_complete, reflection, ..., complete
```

Events are dicts with `type` set to `step_complete` (with `step`),
`reflection` (with `quality` and `assessment`) or `complete` (with `trace`).
`achieve_stream()` temporarily replaces your callbacks while it runs.

### Checkpoints and resume

A checkpoint is saved after every step:

```python
print(agent.checkpoints)                     # ['cp_<goal_id>_2', 'cp_<goal_id>_3', ...]
trace = await agent.resume(agent.checkpoints[-1])
```

Checkpoints are in-memory copies on the `AutonomousAgent` instance. They do
not survive a process restart, and `resume()` does not run the final review
step.

### Run it offline

The agent builds its internal agents from `llm_provider`, so to test without
a key, register a scripted provider under a new name. This script was run for
these docs:

```python
import asyncio, json
from duxx_ai import AutonomousAgent
from duxx_ai.core.llm import PROVIDERS, LLMProvider, LLMResponse


class ScriptedPlanner(LLMProvider):
    """Offline stand-in that answers each AutonomousAgent prompt type."""

    async def complete(self, conversation, tools=None, system_prompt=None):
        prompt = conversation.messages[-1].content
        if "Return a JSON array of steps" in prompt:
            text = json.dumps([
                {"description": "List three facts about tides", "tools": [], "depends_on": []},
                {"description": "Write a two-sentence summary", "tools": [], "depends_on": ["step_0"]},
            ])
        elif prompt.startswith("Evaluate"):
            text = json.dumps({"quality_score": 0.9, "assessment": "Good", "issues": [], "suggestions": []})
        elif prompt.startswith("Synthesize"):
            text = "Tides are caused mainly by the Moon's gravity."
        else:
            text = "Step done."
        return LLMResponse(content=text, model="scripted")

    async def stream(self, conversation, tools=None, system_prompt=None):
        yield ""


PROVIDERS["scripted"] = ScriptedPlanner


async def main():
    agent = AutonomousAgent(name="researcher", llm_provider="scripted", llm_model="none",
                            on_step_complete=lambda s: print("done:", s.id, s.description))
    trace = await agent.achieve("Explain tides", max_steps=10, quality_threshold=0.7)
    print(trace.status.value, "|", trace.final_answer)


asyncio.run(main())
```

```text
done: step_0 List three facts about tides
done: step_1 Write a two-sentence summary
achieved | Tides are caused mainly by the Moon's gravity.
```

Plan step ids are `step_0`, `step_1`, ...; use them in `depends_on`.

## DeepAgent

`DeepAgent` adds two toolsets to an agent you already have and rewrites its
system prompt to encourage planning and writing intermediate results to files.

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.deep_agent import DeepAgent

base = Agent(AgentConfig(name="deep-researcher", system_prompt="You research topics in depth."))
deep = DeepAgent(base, workspace="research_project", enable_planning=True, enable_vfs=True)

result = await deep.run("Research AI agent architectures and write a report")
print(deep.workspace.tree())
print(deep.plan.get_status())
```

Tools added to `base`:

| Tool | From | Purpose |
|---|---|---|
| `read_file`, `write_file`, `list_files`, `search_files` | `VirtualFileSystem` | Workspace files. |
| `plan_create`, `plan_update`, `plan_status`, `plan_next`, `plan_add_step` | `PlanningTool` | A numbered plan with step statuses. |

!!! warning "Name clashes and real files"
    - The workspace tools use the same names as the built-in `read_file`,
      `write_file` and `list_files` tools and replace them on the agent.
    - With the default `workspace="workspace"`, every file is also written
      under that directory on disk and reloaded next time. Paths are not
      sanitised, so a path such as `../x` escapes the workspace. Run deep
      agents in a disposable directory. See [Security](../operations/security.md).
    - `deep.run()` permanently replaces `base.config.system_prompt`.

You can also use the pieces directly:

```python
from duxx_ai.core.deep_agent import PlanningTool, VirtualFileSystem

vfs = VirtualFileSystem()                    # in memory only when persist_path is None
vfs.write("notes/q4.md", "# Q4\nRevenue grew 12 percent")
vfs.search("revenue")                        # [('notes/q4.md', 'Revenue grew 12 percent')]

plan = PlanningTool()
plan.create_plan("Ship v1", ["write code", "test", "release"])
plan.update_step(1, "completed", "done")
plan.get_next()                              # 'Next: Step 2 — test'
```

`VirtualFileSystem` methods: `write`, `read`, `exists`, `delete`,
`list_dir`, `search` (keyword), `tree`, `total_size`, `as_tools`.
`PlanningTool` methods: `create_plan`, `update_step`, `add_step`,
`get_status`, `get_next`, `as_tools`.

## A2AProtocol: agent-to-agent messaging

`A2AProtocol` is an in-process registry for sending messages between agents.
It is not a network protocol.

```python
from duxx_ai.core.deep_agent import A2AProtocol

protocol = A2AProtocol()
protocol.register("researcher", researcher_agent, capabilities=["research"])
protocol.register("writer", writer_agent, capabilities=["writing"])

reply = await protocol.send("researcher", "writer", "Please tighten this draft: ...")
protocol.discover(capability="research")      # [{'name': 'researcher', ...}]
await protocol.delegate("writer", "Find three sources on X", capability="research")
await protocol.broadcast("researcher", "New data is available")
print(len(protocol.message_log))
```

`delegate()` picks the first matching agent, not the best one.

The module also contains `GraphAnalytics`, a small topology helper; for graph
analysis prefer `WorkflowAnalyzer` (see [Crews](crews.md#analyse-a-workflow)).

## See also

- [Agents](agents.md) for the base agent, patterns and approvals
- [Graphs](graphs.md) when you want explicit control flow instead of model-driven planning
- See the API reference: [Core](../reference/core.md)
