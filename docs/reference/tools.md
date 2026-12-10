# Tools

`duxx_ai.tools` contains the tool registry, the MCP client, and the
built-in tool collections (email, calendar, database, HTTP API,
documents, finance, security, DevOps, analytics).

!!! warning "Beta"
    `tools` is **Beta**: the tools work but are lightly tested, and the
    API may change before 1.0. Several tool collections call third-party
    services and need their own credentials or optional packages (for
    example the `[tools]` extra installs `yfinance` and `pdfplumber`).

Guides: [Tools](../guides/tools.md), [MCP tools](../guides/mcp.md).

::: duxx_ai.tools.registry
    options:
      show_root_full_path: true

::: duxx_ai.tools.builtin
    options:
      show_root_full_path: true

::: duxx_ai.tools.mcp
    options:
      show_root_full_path: true

::: duxx_ai.tools.api
    options:
      show_root_full_path: true

::: duxx_ai.tools.database
    options:
      show_root_full_path: true

::: duxx_ai.tools.email
    options:
      show_root_full_path: true

::: duxx_ai.tools.calendar
    options:
      show_root_full_path: true

::: duxx_ai.tools.document
    options:
      show_root_full_path: true

::: duxx_ai.tools.financial
    options:
      show_root_full_path: true

::: duxx_ai.tools.finagent
    options:
      show_root_full_path: true

::: duxx_ai.tools.analytics
    options:
      show_root_full_path: true

::: duxx_ai.tools.devops
    options:
      show_root_full_path: true

::: duxx_ai.tools.security
    options:
      show_root_full_path: true
