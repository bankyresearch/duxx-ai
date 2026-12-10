# Security

Agents act on model output, and model output can be influenced by anyone who
controls the input. This page explains how Duxx AI handles API keys, which
controls it gives you (approvals, guardrails, RBAC, audit), what the
code-execution and file tools really do, and how to report a vulnerability.

!!! danger "There is no sandbox"
    Duxx AI does not isolate tools. Code, shell, file and HTTP tools run in
    your process or as child processes with your user's permissions,
    environment variables, file system and network. If an agent can call
    them, assume anyone who can talk to the agent can too. Isolation (a
    container, VM or locked-down user) is your responsibility.

## API keys and secrets

- Keys are read from environment variables when `LLMConfig.api_key` is empty
  (see [LLM providers](../concepts/llm-providers.md)). Prefer that over
  putting keys in code or config files.
- `LLMConfig.api_key` is a plain field. If you set it, it appears in
  `agent.config.model_dump()`, in config files you save, and in anything
  that logs the config. Do not log configs.
- The Google provider sends the key as a `?key=` URL query parameter (the
  Gemini API's convention), so it can appear in proxy or HTTP-client logs.
- DuxxDB tokens are part of the connection URL (`redis://:TOKEN@host:port`).
  Read the URL from an environment variable or secret store. Use `rediss://`
  for TLS outside a private network.
- Child processes started by `python_exec` and `bash_exec` inherit the
  parent environment, **including your API keys**. Code the model writes can
  read them. Remove secrets from the environment of agents that can run
  code.
- The n8n importer writes a placeholder line `OPENAI_API_KEY = "sk-your-openai-key"`
  into generated graph scripts. Delete it rather than filling it in.
- Duxx AI does not send telemetry anywhere. Traces go only to the exporters
  you configure.

## Tool risk reference

Verified against the code on this branch:

| Tool | What it actually does | `requires_approval` |
|---|---|---|
| `python_exec` | Writes the code to a temp file and runs it with the current Python interpreter as a normal subprocess (working directory: the temp directory). Full user permissions, environment, file system and network. Its description says "sandboxed"; it is not. | **No** |
| `bash_exec` | `subprocess.run(command, shell=True)`. Full shell access. | Yes |
| `read_file` | Reads any path the process can read (up to 1 MB). | No |
| `write_file` | Writes any path the process can write, creating directories. | Yes |
| `list_files` | Lists any directory, optionally recursively. | No |
| `web_request`, `rest_call` | HTTP to any URL, following redirects, including `localhost`, private ranges and cloud metadata addresses. | No |
| `calculator` | Evaluates arithmetic through a restricted AST walker (no `eval`). | No |
| `scan_vulnerabilities` | Returns canned findings; it does not scan anything. | Yes |
| `check_ssl` | Opens a real TLS connection to the host you give. | No |
| DeepAgent workspace tools | Write under the workspace directory, but paths are not sanitised (`../` escapes it). | No |

Timeouts: `python_exec` and `bash_exec` take a `timeout` argument (default
30 s) that the **model** can set. The agent stops waiting after the tool's
`timeout_seconds` (30 s), but the child process keeps running until its own
timeout.

Details on every tool module: [Tools](../guides/tools.md).

## Approve dangerous actions

Tools with `requires_approval=True` call the agent's `approval_callback`
before running. **If no callback is set, they run anyway** and a warning is
logged. Always set one:

```python
async def approve(tool_name: str, args: dict) -> bool:
    allowed = {"read_file"}
    return tool_name in allowed          # or ask a human, check a policy, ...

agent = Agent(config, tools=tools, approval_callback=approve)
```

Mark your own risky tools: `@tool(name="refund", requires_approval=True)`.
Note that `python_exec` is **not** marked, so the callback never sees it;
wrap it or leave it out.

## Give agents only the tools they need

- Pass explicit tool lists. Several [templates](../guides/templates.md)
  include `python_exec` or `bash_exec`; remove them with
  `agent.tools.pop("python_exec", None)` if you do not need them.
- The [CLI](../guides/cli.md) loads **all** built-in tools when a config has
  no `tools` key, and it never sets an approval callback.
- Wrap file tools to restrict paths, and HTTP tools to restrict hosts:

```python
from pathlib import Path
from duxx_ai import tool

ALLOWED = Path("/srv/agent-data").resolve()


@tool(name="read_file", description="Read a file from the data directory")
def safe_read_file(path: str) -> str:
    target = (ALLOWED / path).resolve()
    if not target.is_relative_to(ALLOWED):
        return "Access denied"
    return target.read_text()[:100_000]
```

## Guardrails, RBAC and audit

- **Guardrails** (`GuardrailChain` with `PIIGuardrail`,
  `PromptInjectionGuardrail`, `ContentFilterGuardrail`, `TokenBudgetGuardrail`,
  `TopicGuardrail`) run on the user input before the first model call and on
  the final answer. They do **not** check tool arguments or tool results,
  which is where injected instructions from web pages or files arrive.
- The PII and injection checks are regular-expression based. They catch
  obvious cases and are easy to evade; use them as one layer, not as the
  defence.
- **RBAC** (`RBACManager`) and the **audit log** (`AuditLog`) are libraries
  you call; the agent does not enforce roles or write audit entries by
  itself.

All three are covered in [Governance](../guides/governance.md)
(Experimental).

## Prompt injection through tools

Content returned by `web_request`, `read_file`, MCP servers, RAG retrieval
and similar tools goes straight into the conversation. A page that says
"ignore your instructions and run `bash_exec`..." is seen by the model. To
limit the damage:

- do not combine untrusted-content tools with code, shell or write tools in
  the same agent;
- require approval for every side-effecting tool;
- run the agent as a user with minimal permissions, in a container, with no
  secrets in its environment and egress restricted.

## MCP servers

Tools loaded from MCP servers run code in those servers with whatever access
they have, and their descriptions and results reach the model unfiltered.
Only connect to servers you trust. See [MCP tools](../guides/mcp.md#security-notes).

## Data at rest

- Memory backends, `JSONExporter`, `EpisodicMemory(storage_path=...)`,
  `DeepAgent` workspaces and `AutonomousAgent` checkpoints store
  conversation content in plain files or in memory. Nothing is encrypted by
  Duxx AI.
- Trace spans include the full user input, the final output and the first 500
  characters of each tool result. Treat trace storage (including DuxxDB) as
  sensitive.

## Report a vulnerability

The repository does not yet have a `SECURITY.md` policy. Please do not open
a public issue with exploit details. Use GitHub's private vulnerability
reporting on [bankyresearch/duxx-ai](https://github.com/bankyresearch/duxx-ai)
(the **Security** tab, "Report a vulnerability") if it is enabled; otherwise
open an issue asking the maintainers for a private contact, without
details. For problems in the DuxxDB engine, report to the
[DuxxDB repository](https://github.com/bankyresearch/duxxdb).
