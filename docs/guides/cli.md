# Command-line interface

Installing Duxx AI adds a `duxx-ai` command (defined in
`duxx_ai/cli/main.py`). Use it to create a starter config, run an agent from
a config file, browse templates and tools, and start fine-tuning jobs.

```text
Usage: duxx-ai [OPTIONS] COMMAND [ARGS]...

Options:
  --version  Show the version and exit.
  --help     Show this message and exit.

Commands:
  finetune   Fine-tuning commands.
  info       Show Duxx AI system information.
  init       Initialize a new Duxx AI project.
  run        Run an agent from a YAML/JSON config file.
  studio     Duxx AI Studio — available at duxxai.com
  templates  Manage enterprise agent templates.
  tools      Manage tools and tool domains.
```

Every command accepts `--help`.

`duxx-ai --version` prints the installed package version, for example
`duxx_ai, version 0.31.0`. (Releases before 0.31.0 printed a hard-coded
`0.1.0`; `duxx-ai info` shows the real version on any release.)

## `duxx-ai info`

Prints the package version, the Python version, and whether `torch`,
`transformers`, `fastapi` and `opentelemetry` are importable.

## `duxx-ai init`

Writes `duxx_ai.json` in the current directory (overwriting any existing
file):

```json
{
  "agent": {
    "name": "my-agent",
    "description": "A Duxx AI agent",
    "system_prompt": "You are a helpful AI assistant.",
    "llm": {"provider": "openai", "model": "gpt-4o", "temperature": 0.7}
  },
  "tools": ["python_exec", "read_file", "write_file", "calculator"],
  "guardrails": {"pii_filter": true, "prompt_injection": true, "token_budget": 100000}
}
```

The message it prints says `duxx_ai run duxx_ai.json`; the command is
actually `duxx-ai run duxx_ai.json`.

## `duxx-ai run CONFIG_PATH`

Runs one agent turn from a JSON or YAML (`.yaml` / `.yml`) config and prints
the answer.

```bash
export OPENAI_API_KEY="sk-..."          # placeholder
duxx-ai run duxx_ai.json -i "What is 17 * 23?"
```

| Option | Meaning |
|---|---|
| `-i`, `--input TEXT` | The user message. If omitted, you are prompted for it. |
| `-v`, `--verbose` | Accepted but currently has no effect. |

How the file is read:

- If it has an `agent` key, that object becomes `AgentConfig(**agent)`;
  otherwise the whole file is used as the `AgentConfig`. Field names are those
  of [`AgentConfig`](agents.md#agentconfig-fields), with the model under
  `llm`.
- The top-level `tools` list selects **built-in** tools by name
  (`python_exec`, `bash_exec`, `read_file`, `write_file`, `list_files`,
  `web_request`, `json_query`, `calculator`). Other names are silently
  ignored.
- The `guardrails` section is **not read**; the agent runs without
  guardrails.
- No approval callback is set, so tools marked `requires_approval` run after
  logging a warning.

!!! danger "Omitting `tools` enables every built-in tool"
    If the config has no `tools` key, the CLI loads all eight built-in tools,
    including `python_exec` and `bash_exec`, which run code on your machine.
    Always list the tools you want. See [Security](../operations/security.md).

## `duxx-ai templates`

| Command | Purpose |
|---|---|
| `templates list [-c CATEGORY]` | Table of the 14 templates with category, description and first tools. `-c` filters by category (case-insensitive), for example `-c finance`. |
| `templates info TEMPLATE_NAME` | Category, description and default tools of one template. |
| `templates run TEMPLATE_NAME [-i TEXT] [-m MODEL] [-p PROVIDER]` | Creates the template agent and runs one message. Defaults: `-m gpt-4o`, `-p openai`. |

```bash
duxx-ai templates list -c research
duxx-ai templates info deep_researcher
duxx-ai templates run deep_researcher -i "Summarise recent work on battery recycling"
```

!!! warning
    Because of a template bug, `--model` and `--provider` are currently
    ignored and every template uses `openai` / `gpt-4o`, so `OPENAI_API_KEY`
    must be set. See [Agent templates](templates.md#known-issue-llm_config-is-ignored).

## `duxx-ai tools list [-d DOMAIN]`

Lists tools with their description and whether they require approval.

On this branch the command lists only the eight **built-in** tools: the
domain tool modules (email, finance, devops, ...) register themselves only
when imported, and the CLI does not import them. `-d builtin` shows the same
list; other domains show nothing. To see domain tools, use Python:

```python
from duxx_ai.tools.registry import get_tools, list_domains

print(list_domains())                       # importing triggers registration
print([t.name for t in get_tools(domains=["financial"])])
```

## `duxx-ai finetune`

Requires the `finetune` extra (`pip install "duxx-ai[finetune]"`).

| Command | Options |
|---|---|
| `finetune prepare TRACES_PATH` | `-o, --output` (default `dataset.jsonl`), `--format` `chat` or `instruction` (default `chat`). Builds a training dataset from agent traces. |
| `finetune train` | `--dataset PATH` (required), `--model` (default `unsloth/Qwen2.5-7B`), `-o, --output` (default `./duxx_ai-finetuned`), `--epochs` (default 3), `--method` `lora`, `qlora` or `full` (default `lora`). |

See [Fine-tuning](fine-tuning.md) for what these do and the hardware they
need.

## `duxx-ai studio`

Prints a message that Duxx AI Studio is a hosted service and points to the
Python SDK. It does not start anything locally.

## Run without installing the script

```bash
python -m duxx_ai.cli.main --help
```

## See also

- [Installation](../getting-started/installation.md)
- [Agent templates](templates.md)
- [Tools](tools.md)
