# MCP tools

The [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) is an open protocol for
sharing tools, resources and prompts between AI applications. `duxx_ai.tools.mcp` lets an agent
use tools from an MCP server (`MCPClient`, `MCPToolkit`) and lets you expose Duxx AI tools to MCP
clients (`MCPServer`). This page explains what each class does, how to connect, and what has and
has not been verified.

!!! warning "Beta, with known issues"
    The MCP module is part of the **Beta** `tools` package. Some paths are verified to work, some
    are verified to be broken on this release, and the paths that need the official `mcp` SDK are
    untested. Read [What works today](#what-works-today) before you rely on it.

## Install

The module imports without extra packages. It tries the official MCP Python SDK first and falls
back to a minimal built-in JSON-RPC implementation when the SDK is missing:

```bash
pip install mcp        # optional: official MCP SDK (not a duxx-ai extra)
```

`mcp` is not included in any `duxx-ai` extra. When it is not installed you will see the log
warning `MCP SDK not installed. Using basic stdio fallback.` (client) or
`... Using basic JSON-RPC server.` (server).

## What works today

| Path | Without `mcp` SDK (fallback) | With `mcp` SDK |
|---|---|---|
| `MCPClient` over stdio: connect and discover tools | Works (verified), if the server advertises a non-empty `tools` capability | Untested; see [SDK path](#sdk-path-untested) |
| `MCPClient.call_tool()` over stdio | Works (verified) | Untested |
| `MCPClient` over `http`/`sse`: discover tools | Single JSON-RPC POST, untested | Untested |
| `MCPClient.call_tool()` over `http`/`sse` | Not supported: raises `Not connected to MCP server` | Untested |
| `read_resource()`, `get_prompt()` | Not supported: raise `RuntimeError` | Untested |
| Tools from `load_tools()` used by an `Agent` | **Broken** (verified); use the [adapter](#use-mcp-tools-in-an-agent) | **Broken** (same cause) |
| `MCPServer.run("stdio")` | `initialize` works; `tools/list` and `tools/call` **fail** (verified) | Untested |
| `MCPServer.run("sse" / "streamable_http")` | Raises `ImportError` | Untested |

The rest of this page shows how to use the parts that work and how to work around the rest.

## Connect to an MCP server with `MCPClient`

```python
MCPClient(
    transport="stdio",          # "stdio", "http", "sse" or "streamable_http"
    *,
    command="",                 # stdio: executable to start
    args=None,                  # stdio: list of arguments
    url="",                     # http/sse: server URL
    headers=None,               # http/sse: extra HTTP headers, e.g. auth
    server_name="",             # label; defaults to "mcp-<random>"
    timeout=30.0,               # seconds
)
```

`http`, `sse` and `streamable_http` all take the same code path: the SDK's SSE client, or a
plain HTTP POST in the fallback. There is no separate streamable-HTTP client implementation.

Use it as an async context manager (or call `connect()` and `disconnect()` yourself):

```python
import asyncio
import sys

from duxx_ai.tools.mcp import MCPClient


async def main():
    async with MCPClient("stdio", command=sys.executable, args=["my_server.py"],
                         server_name="mini") as client:
        print(client.info.status)             # "connected"
        print(client.info.capabilities)
        tools = await client.load_tools()     # list of duxx_ai Tool objects
        print([t.name for t in tools])
        print(await client.call_tool("add", {"a": 2, "b": 3}))


asyncio.run(main())
```

Running this against a minimal stdio server that offers an `add` tool printed `connected`,
`['add']` and `5`.

Client methods and properties:

| Member | What it does |
|---|---|
| `await connect()` | Starts the subprocess (stdio) or contacts the URL, sends `initialize`, discovers capabilities. Returns `MCPServerInfo`. |
| `await disconnect()` | Closes the session or terminates the subprocess. |
| `await load_tools()` | Converts discovered MCP tools to `Tool` objects (see below). |
| `await call_tool(name, arguments=None)` | Calls a tool and returns the joined text content. Raises `RuntimeError` on a JSON-RPC error. |
| `await read_resource(uri)`, `await get_prompt(name, arguments=None)` | SDK session only. |
| `await list_resources()`, `await list_prompts()` | Return what discovery found (SDK session only populates these). |
| `info` | `MCPServerInfo`: `name`, `version`, `protocol_version`, `capabilities`, `tools`, `resources`, `prompts`, `status`. |
| `is_connected` | `True` after a successful `connect()`. |

!!! note "Tool discovery needs a non-empty `tools` capability"
    The client only lists tools when the server's `initialize` response has a **truthy**
    `capabilities["tools"]`. Many servers send `"tools": {}`, which is an empty (falsy) dict; then
    `load_tools()` returns `[]` even though the server has tools (verified). `call_tool()` still
    works if you know the tool name. Servers that send `"tools": {"listChanged": false}` are
    discovered correctly.

### How MCP tools become Duxx AI tools

`load_tools()` turns each MCP tool definition into a `Tool`:

- `name` and `description` are copied (empty descriptions become `MCP tool from <server_name>`).
- Each property in the tool's `inputSchema` becomes a `ToolParameter` with its `type`,
  `description` and `default`; names listed in `required` are marked required. Nested schemas
  are flattened to the top-level `type` only.
- `tags` are `["mcp", <server_name>]`.

### Use MCP tools in an agent

!!! bug "Known issue: tools from `load_tools()` fail inside an agent"
    The function bound to each converted tool expects a single `call` argument, but
    `Tool.execute()` (which the agent uses) passes the tool arguments as keyword arguments. Every
    call through an agent currently returns an error like
    `TypeError: _mcp_to_duxx_tool.<locals>._execute() got an unexpected keyword argument 'a'`.
    Verified on this release.

Until this is fixed, rebuild the tools so they call `client.call_tool()` with keyword arguments.
This adapter was verified to return `5` for `add(a=2, b=3)`:

```python
from duxx_ai.core.tool import Tool


def mcp_agent_tools(client, tools):
    """Wrap tools from MCPClient.load_tools() so an Agent can execute them."""
    wrapped = []
    for t in tools:
        async def _run(_name=t.name, **kwargs):
            return await client.call_tool(_name, kwargs)

        wrapped.append(
            Tool(name=t.name, description=t.description,
                 parameters=t.parameters, tags=t.tags).bind(_run)
        )
    return wrapped
```

```python
from duxx_ai import Agent, AgentConfig

async with MCPClient("stdio", command="python", args=["my_server.py"]) as client:
    tools = mcp_agent_tools(client, await client.load_tools())
    agent = Agent(config=AgentConfig(name="mcp-user"), tools=tools)
    answer = await agent.run("What is 2 + 3?")   # needs an LLM API key
```

Keep the client connected for as long as the agent may call the tools; leaving the `async with`
block stops the server.

## Connect to several servers with `MCPToolkit`

`MCPToolkit` holds one `MCPClient` per entry and connects them concurrently. Each entry accepts the
keys `transport`, `command`, `args`, `url` and `headers`.

```python
from duxx_ai.tools.mcp import MCPToolkit

toolkit = MCPToolkit({
    "math": {"transport": "stdio", "command": "python", "args": ["math_server.py"]},
    "files": {"transport": "stdio", "command": "python", "args": ["files_server.py"]},
})

async with toolkit:
    print(toolkit.connected_servers)            # names that connected
    all_tools = await toolkit.get_tools()       # from every server
    math_tools = await toolkit.get_tools(server="math")
    result = await toolkit.call_tool("math", "add", {"a": 1, "b": 2})
    info = toolkit.get_server_info()            # {name: MCPServerInfo}
```

A server that fails to connect does not stop the others: it is logged and reported with
`status="error"` in `connect_all()`'s result. Tools from `get_tools()` have the same agent issue
as above; wrap them per server with `mcp_agent_tools(toolkit._clients[name], tools)` or call
`toolkit.call_tool()` from your own tool functions. Tool names from different servers are not
prefixed, so two servers with a tool of the same name will collide when you give both to one agent.

## Expose Duxx AI tools with `MCPServer`

```python
from duxx_ai.tools.builtin import get_builtin_tools
from duxx_ai.tools.mcp import MCPServer

server = MCPServer("duxx-agent", tools=get_builtin_tools(["calculator"]), version="0.4.0")
server.run(transport="stdio")    # "stdio", "sse" or "streamable_http"; host="127.0.0.1", port=8000
```

- With the `mcp` SDK installed, `run()` registers each tool with the SDK's `FastMCP` server and
  starts it with the requested transport. This path is **untested**: the registered handler takes
  `**kwargs` rather than typed parameters, and it passes a plain dict to `Tool.execute()`, which
  expects a `ToolCall`, so tool calls are expected to fail.
- Without the SDK, `stdio` uses a built-in JSON-RPC loop. Verified on this release: `initialize`
  succeeds, but `tools/list` returns a JSON-RPC error (`"'name'"`) and `tools/call` returns
  `Error: 'dict' object has no attribute 'id'`. HTTP transports raise
  `ImportError: MCP SDK required for HTTP transport: pip install mcp`.
- `to_config()` returns a client config that points at a module `duxx_ai.tools.mcp_server`,
  which does not exist in the package. Write your own launcher script instead.

!!! warning "Do not rely on `MCPServer` yet"
    Treat `MCPServer` as experimental until these issues are fixed. If you need to serve tools over
    MCP today, write the server with the official SDK directly and call your Python functions from
    it.

## SDK path (untested)

When the `mcp` package is installed, `MCPClient` uses `mcp.client.stdio.stdio_client` or
`mcp.client.sse.sse_client` and an `mcp.ClientSession`. Two things in the current code suggest this
path will not discover tools: the session is created without entering it as an async context
manager, and the server capabilities returned by `initialize()` are never stored, so the
capability checks that gate `list_tools()` see an empty dict. It has not been run in testing;
check it against your server before depending on it.

## Security notes

- A stdio server is a subprocess that runs with your user's permissions. Only start servers you
  trust.
- MCP tools are given to the LLM like any other tool. Mark dangerous ones by setting
  `requires_approval=True` on the wrapped `Tool` and give the agent an `approval_callback`
  (see [Tools](tools.md#require-human-approval)).
- Pass credentials for remote servers through `headers` from your own configuration, never through
  the prompt.

## See also

- [Tools](tools.md) for the `Tool` model and built-in tools.
- [Agents](agents.md) for the agent loop.
- [Security](../operations/security.md).
- See the API reference: [Tools](../reference/tools.md).
