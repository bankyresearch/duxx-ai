# Workflow importers

Importers turn workflows built in other tools into Duxx AI Python code. Two
are included:

- **`N8nImporter`** (`duxx_ai.importers.n8n`): converts an n8n workflow
  export (JSON) into a script that builds an `Agent` or a `Graph`.
- **`generate_code`** (`duxx_ai.importers.workflow_codegen`): converts a
  visual-builder canvas JSON (React Flow style nodes and edges) into a script.

Both generate **source code as a string**. They do not build or run
anything; you review the code, fill in the parts marked as placeholders, and
run it yourself.

!!! warning "Experimental"
    `importers` is Experimental. The generated code is a scaffold: most n8n
    nodes become placeholder functions, and the canvas code generator
    currently produces scripts that do not run without edits (details below).
    The README roadmap plans to move the n8n importer into a separate
    package.

## Convert an n8n workflow

Export the workflow from the n8n editor (Download / Export as JSON), then:

```python
from duxx_ai.importers import N8nImporter

result = N8nImporter.from_file("workflow.json")   # or from_json(text) / from_dict(data)

print(result.summary)
print(result.pattern)       # "single_agent" or "graph"
print(result.warnings)      # unmapped nodes, credentials to configure
open("workflow_agent.py", "w", encoding="utf-8").write(result.code)
```

!!! note
    Write the file with `encoding="utf-8"`: generated code contains non-ASCII
    characters, and the default encoding on Windows cannot write them.

`N8nConversionResult` fields: `workflow` (parsed `N8nWorkflow`), `pattern`,
`code`, `agent_names`, `tool_names`, `warnings`, `summary`. There is no
`build()` method; run the generated script instead.

### Which pattern is generated

- **`single_agent`**: three or fewer active nodes, at most one AI agent node,
  and no If/Switch/Filter nodes. The script creates one `Agent` with the
  agent node's system message, the model from the first chat-model node, and
  the mapped built-in tools.
- **`graph`**: anything else. The script builds a `Graph` with one async node
  function per n8n node and one plain edge per n8n connection.

### Example: a single-agent workflow

Input: a chat trigger, an AI Agent node with the system message
"You answer billing questions.", and a Calculator tool node.

```python
result = N8nImporter.from_dict(workflow)
print(result.summary)
```

```text
Workflow: Support Bot
Pattern: single_agent (single Agent + tools)
Nodes: 3 (1 agents, 1 tools)
Connections: 1
```

The generated script (abridged):

```python
config = AgentConfig(
    name="support_bot",
    system_prompt="""You answer billing questions.""",
    llm=LLMConfig(provider="openai", model="gpt-4o"),
    max_iterations=10,
)
tools = get_builtin_tools(["calculator"])
agent = Agent(config=config, tools=tools)
```

### Example: a graph workflow

Input: Webhook, If, Slack (with credentials), Postgres, and an unknown node
type. `result.warnings` contains:

```text
Node 'Odd Node' (type: n8n-nodes-base.somethingUnknown) has no direct Duxx AI mapping — using pass-through
Node 'Notify Slack' needs credentials (slackApi) — configure them manually (auto-resolution is a Duxx AI Enterprise feature)
```

The generated script runs offline, but every tool node is a placeholder:

```python
async def notify_slack(state: GraphState) -> GraphState:
    """Tool: Notify Slack (mapped to web_request)"""
    state.set("notify_slack_result", "executed")
    return state
```

Running it printed:

```text
Status: completed
Output: {'input': 'What information is in the knowledge base?', 'triggered': True, 'route': 'true_branch', 'notify_slack_result': 'executed', 'save_row_result': 'executed'}
```

Things to fix by hand in generated graphs:

- Replace placeholder node bodies with real logic or tool calls.
- If/Switch outputs become ordinary edges, so **both** branches run. Replace
  them with `add_conditional_edge` (see [Graphs](graphs.md)).
- The generated file contains a placeholder `OPENAI_API_KEY = "sk-your-openai-key"`
  line. Delete it and use the environment variable instead.
- Credentials are never imported. Configure each credentialed service yourself.

### Supported node types

```python
mapping = N8nImporter.list_supported_nodes()   # 118 n8n node types -> Duxx AI equivalent
```

Main groups: triggers (manual, webhook, schedule, chat, email, form, error),
LangChain agent and chain nodes, chat-model nodes (OpenAI, Anthropic, Ollama,
Gemini, Groq, Mistral, Azure, Hugging Face), AI tool nodes, vector stores
(all mapped to an in-memory store), embeddings, document loaders, text
splitters, memory nodes, output parsers, retrievers, logic (If, Switch,
Merge, Split in Batches, Filter), code and command nodes (mapped to
`python_exec` / `bash_exec`), data transforms, communication apps, databases,
cloud storage, CRM and developer apps (mostly mapped to `web_request`).

Model mapping is approximate: Gemini and Azure chat nodes map to the
`openai` provider, and Groq, Mistral and Hugging Face nodes map to `local`.
Check the provider and model in the generated `LLMConfig`.

Unknown node types become pass-through nodes and add a warning.

## Generate code from a canvas workflow

`generate_code(workflow)` takes a dict with `name`, `nodes` and `edges`.
Each node has an `id`, a `type` (`trigger`, `agent`, `subagent`,
`conditional`, `merge`, `human`, `output`, `tool`, `http`, `code`,
`database`, `email`, `rag`, `integration`) and `data` with a `label` and an
optional `config`. Edges have `source` and `target`.

```python
from duxx_ai.importers.workflow_codegen import generate_code

code = generate_code({
    "name": "demo",
    "nodes": [
        {"id": "a", "type": "trigger", "data": {"label": "Start"}},
        {"id": "b", "type": "agent", "data": {"label": "Helper", "config": {"model": "gpt-4o-mini"}}},
        {"id": "c", "type": "output", "data": {"label": "Out"}},
    ],
    "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
})
print(code)
```

!!! bug "Known issues in generated code"
    Tested on this branch, the generated single-agent script fails before
    reaching the model:

    - it calls `get_builtin_tools(...)` without importing it when the canvas
      has no tool nodes (`NameError`);
    - it passes `llm_config=LLMConfig(...)` to `Agent(...)`, which has no such
      argument (`TypeError`). Move the `LLMConfig` into
      `AgentConfig(llm=...)`.

    Treat the output as a draft.

## Command line

The [CLI](cli.md) has no import command; call the importers from Python.

## See also

- [Graphs](graphs.md)
- [Tools](tools.md) for the built-in tools the importer maps to
- See the API reference: [Importers](../reference/importers.md)
