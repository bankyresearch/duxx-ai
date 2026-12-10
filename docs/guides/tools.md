# Tools

Tools are the functions an agent can call. This page shows how to define your own tools, how the
agent runs them (timeouts, retries, approvals), and what each built-in tool module in
`duxx_ai.tools` actually does, including which ones are placeholders.

!!! warning "Beta"
    The `tools` package is **Beta**: it works, is lightly tested, and the API may change before 1.0.
    Many of the domain tools are placeholders that return sample data. Each section below says
    which ones do real work.

## Define a tool with the `@tool()` decorator

The fastest way to make a tool is to decorate a typed Python function. The decorator reads the
function signature and builds a [`Tool`](#the-tool-model) object.

```python
from duxx_ai.core.tool import tool


@tool()
def add(a: int, b: int = 2) -> int:
    """Add two integers."""
    return a + b


print(type(add).__name__)          # Tool
print(add.to_schema())
```

Output (the JSON schema sent to the LLM):

```json
{"type": "function", "function": {"name": "add", "description": "Add two integers.",
  "parameters": {"type": "object",
    "properties": {"a": {"type": "integer", "description": ""},
                   "b": {"type": "integer", "description": ""}},
    "required": ["a"]}}}
```

Decorator arguments (all optional):

| Argument | Default | Meaning |
|---|---|---|
| `name` | function name | Tool name the LLM sees. |
| `description` | function docstring, else `""` | Tool description the LLM sees. |
| `requires_approval` | `False` | Ask the agent's `approval_callback` before running. See [Require approval](#require-human-approval). |
| `tags` | `[]` | Free-form labels. Not used by the agent loop. |

!!! danger "Always call the decorator: `@tool()`, not `@tool`"
    `tool` is a decorator factory. Writing `@tool` without parentheses does **not** raise an
    error: it silently replaces your function with an inner decorator function, so you do not get
    a `Tool`. Always write `@tool()` or `@tool(name=..., description=...)`.

How the decorator maps your signature:

- Parameters without a default are marked `required`; parameters with a default are optional
  and the default is stored on the parameter.
- Only the plain types `str`, `int`, `float`, `bool`, `list`, `dict` and `None` map to JSON types
  (`string`, `integer`, `number`, `boolean`, `array`, `object`, `null`). Anything else, including
  `list[str]`, `Optional[int]` or a Pydantic model, is sent as `"string"`. Unannotated parameters
  are also `"string"`.
- Per-parameter descriptions are always empty (`""`). If the LLM needs to know what an argument
  means, say so in the tool description or [build the `Tool` by hand](#build-a-tool-by-hand).
- `"array"` parameters get no `items` schema.

Both sync and `async def` functions work. Sync functions run in a thread pool executor.

## Use tools with an agent

Pass tools to the `Agent` constructor, or add them later with `register_tool()`:

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.llm import LLMConfig

agent = Agent(
    config=AgentConfig(
        name="helper",
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),  # reads OPENAI_API_KEY
    ),
    tools=[add],
)
agent.register_tool(another_tool)
# answer = await agent.run("What is 40 + 2?")
```

When the LLM asks for one or more tools in a turn, the agent runs them concurrently
(`asyncio.gather`), appends the results to the conversation, and calls the LLM again. This repeats
up to `AgentConfig.max_iterations` (default 10). A call to a tool name the agent does not know
produces an `Unknown tool: <name>` error result instead of an exception. See [Agents](agents.md)
for the full loop.

## The `Tool` model

`Tool` (in `duxx_ai.core.tool`) is a Pydantic model:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | `str` | required | Name the LLM calls. |
| `description` | `str` | required | What the tool does. |
| `parameters` | `list[ToolParameter]` | `[]` | Arguments, used to build the JSON schema. |
| `requires_approval` | `bool` | `False` | Ask `approval_callback` before running. |
| `max_retries` | `int` | `0` | Total attempts, see below. |
| `timeout_seconds` | `float` | `30.0` | Per-attempt timeout. |
| `tags` | `list[str]` | `[]` | Free-form labels. |

`ToolParameter` fields: `name`, `type` (a JSON-schema type string), `description=""`,
`required=True`, `default=None`.

Methods:

- `bind(fn)` attaches the Python callable and returns the tool (so you can chain it).
- `await execute(call)` runs the bound function with `call.arguments` as keyword arguments
  (`fn(**call.arguments)`) and returns a `ToolResult` (`tool_call_id`, `name`, `result`,
  `error`, `duration_ms`). It never raises for tool errors: exceptions and timeouts are captured
  in `ToolResult.error` as `"<ExceptionType>: <message>"` or `"Tool timed out after <n>s"`.
- `to_schema()` returns the OpenAI-style function schema shown above. The Anthropic provider
  converts it to Anthropic's `input_schema` format.

### Retries and timeouts

- **`max_retries` is the total number of attempts, with a minimum of one.** `max_retries=0` and
  `max_retries=1` both run the function once; `max_retries=3` runs it up to three times, sleeping
  0.5 s, then 1.0 s between attempts. (Verified by running a function that always raises.)
- `timeout_seconds` applies to each attempt via `asyncio.wait_for`. For a **sync** function the
  agent stops waiting, but the worker thread keeps running to completion in the background:
  Python cannot kill a thread. Make long-running sync tools respect their own timeouts.

### Build a tool by hand

Build a `Tool` directly when you want parameter descriptions, a different schema, or a non-default
timeout or retry count. The bound function must accept the parameters as **keyword arguments**.

```python
from duxx_ai.core.tool import Tool, ToolParameter


def lookup_order(order_id: str, include_items: bool = False) -> dict:
    return {"order_id": order_id, "status": "shipped"}


lookup = Tool(
    name="lookup_order",
    description="Look up an order by its ID.",
    parameters=[
        ToolParameter(name="order_id", type="string", description="Order ID, e.g. A-1042"),
        ToolParameter(name="include_items", type="boolean",
                      description="Also return line items", required=False, default=False),
    ],
    timeout_seconds=10,
    max_retries=2,
).bind(lookup_order)
```

You can call any tool directly, which is handy in tests:

```python
import asyncio
from duxx_ai.core.message import ToolCall

result = asyncio.run(lookup.execute(ToolCall(name="lookup_order", arguments={"order_id": "A-1042"})))
print(result.result, result.error, round(result.duration_ms, 1))
```

## Require human approval

Set `requires_approval=True` on a tool and pass an `approval_callback` to the `Agent`. The callback
is an `async` function `(tool_name: str, arguments: dict) -> bool`. If it returns `False`, the tool
does not run and the LLM receives the error
`Tool '<name>' execution was denied by approval callback`.

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.tool import tool


@tool(name="delete_report", description="Delete a report file", requires_approval=True)
def delete_report(path: str) -> str:
    ...


async def approve(tool_name: str, arguments: dict) -> bool:
    answer = input(f"Allow {tool_name}({arguments})? [y/N] ")
    return answer.strip().lower() == "y"


agent = Agent(config=AgentConfig(name="ops"), tools=[delete_report], approval_callback=approve)
```

!!! warning "No callback means auto-approve"
    If a tool has `requires_approval=True` but the agent has **no** `approval_callback`, the agent
    logs a warning (`... requires approval but no approval_callback is set. Auto-approving.`) and
    **runs the tool anyway**. Always set `approval_callback` when you use tools that send email,
    run shell commands, write files, or deploy.

Both paths were verified with an offline scripted LLM provider: a callback returning `False`
blocked the call; with no callback the tool ran and the warning was logged.

## Find tools with the registry

`duxx_ai.tools.registry` groups the built-in tools by domain.

| Function | What it does |
|---|---|
| `get_tools(names=None, domains=None)` | Return tools from the built-ins plus every **already imported** domain. Filter by tool `names` and/or `domains` (use `"builtin"` for the built-ins). |
| `list_domains()` | Import all nine domain modules, then return their names. |
| `register_domain(domain, tools)` | Register your own `{name: Tool}` dict under a domain name. |
| `DOMAIN_TOOLS` | The underlying `{domain: {name: Tool}}` dict. |

!!! note "Call `list_domains()` before `get_tools()`"
    Domain modules register themselves when they are imported. In a fresh interpreter
    `get_tools()` returns only the 8 built-ins. Calling `list_domains()` first (or importing the
    modules you need) loads all nine domains, after which `get_tools()` returns 41 tools.

```python
from duxx_ai.tools.registry import get_tools, list_domains

print(list_domains())
# ['email', 'calendar', 'database', 'api', 'document', 'financial', 'security', 'devops', 'analytics']
print(len(get_tools()))   # 41
safe = get_tools(names=["calculator", "json_query", "financial_ratios"])
```

Each module also has its own getter, for example `get_email_tools(names=None)`, which returns all
tools in that module or only the named ones, plus a `MODULE_TOOLS` dict.

## Built-in tool modules

Summary of what each module needs. "Placeholder" means the tool validates its input and returns
**fabricated sample output** marked `[PLACEHOLDER]`; it does not contact any real system. None of
the tool modules read environment variables except `finagent` (listed below); the SMTP, IMAP and
analytics variables mentioned in some module docstrings are not read by the code.

| Module | Getter | Tools | Real or placeholder | Needs |
|---|---|---|---|---|
| `builtin` | `get_builtin_tools()` | 8 | Real | Nothing extra; network for `web_request` |
| `api` | `get_api_tools()` | 2 | Real (HTTP via `httpx`) | Network |
| `document` | `get_document_tools()` | 3 | Real | `pdfplumber` for PDFs (`tools` extra) |
| `financial` | `get_financial_tools()` | 5 | Real (4 use `yfinance`) | `yfinance` (`tools` extra), network |
| `security` | `get_security_tools()` | 4 | Mixed | Network for `check_ssl` |
| `email` | `get_email_tools()` | 4 | Placeholder | - |
| `calendar` | `get_calendar_tools()` | 4 | Placeholder | - |
| `database` | `get_database_tools()` | 3 | Placeholder | - |
| `devops` | `get_devops_tools()` | 5 | Placeholder | - |
| `analytics` | `get_analytics_tools()` | 3 | Placeholder | - |
| `finagent` | `get_financial_tools()` (different function, same name) | 43 | Real data sources, but see the known issue | `yfinance`, network, optional API keys |
| `mcp` | - | - | See [MCP tools](mcp.md) | - |

Install the optional packages with:

```bash
pip install "duxx-ai[tools]"     # yfinance and pdfplumber
```

Tools that need a missing package do not raise; they return an error string such as
`Error: yfinance is not installed. Install it with: pip install yfinance`.

### `builtin`: code, files, HTTP, math

`from duxx_ai.tools.builtin import get_builtin_tools, BUILTIN_TOOLS`

| Tool | Parameters | Approval | What it does |
|---|---|---|---|
| `python_exec` | `code`, `timeout=30` | No | Writes `code` to a temp file and runs it with the current Python interpreter in a subprocess (working directory: the system temp dir). Returns stdout plus stderr. |
| `bash_exec` | `command`, `timeout=30` | **Yes** | Runs `command` with `subprocess.run(..., shell=True)`. Returns stdout plus stderr. |
| `read_file` | `path`, `max_lines=500` | No | Reads a text file (refuses files over 1,000,000 bytes). |
| `write_file` | `path`, `content` | **Yes** | Writes a file, creating parent directories. |
| `list_files` | `path=".", pattern="*", recursive=False` | No | Glob listing, first 200 matches. |
| `web_request` | `url`, `method="GET"`, `headers="{}"` (JSON string), `body=""` | No | HTTP GET/POST/PUT/DELETE with `httpx`, follows redirects, 30 s timeout. Returns status plus JSON or the first 5,000 characters of text. |
| `json_query` | `data` (JSON string), `query` | No | Dot-path lookup such as `a.b.1`. Despite the description, it is **not** JMESPath: only dict keys and list indexes. |
| `calculator` | `expression` | No | Evaluates arithmetic with an AST whitelist (operators, comparisons, `sqrt`, `log`, `sin`, `factorial`, constants `pi`, `e`, `tau`, ...). No `eval`, no attribute access. |

!!! danger "`python_exec` and `bash_exec` are not sandboxed"
    `python_exec` describes itself to the LLM as running "in a sandboxed environment". It is not:
    the code runs as a normal child process with **your user's permissions, your environment
    variables, full file-system and network access**. The only limits are the timeout and the
    working directory. It also has `requires_approval=False`. `bash_exec` runs arbitrary shell
    commands and only relies on the approval flag (which auto-approves without a callback).
    `read_file`, `write_file` and `list_files` accept any path, and `web_request` accepts any URL,
    including internal addresses. Only give these tools to agents whose input you trust, run them
    inside a container or VM you are willing to lose, and set an `approval_callback`.
    See [Security](../operations/security.md).

!!! bug "`python_exec` fails on Windows"
    On Windows the tool currently returns
    `PermissionError: [WinError 32] The process cannot access the file because it is being used by another process`,
    because the temp file is still open when it is deleted. It was verified to fail on Windows
    with Python 3.12; it is intended for Linux and macOS.

Verified offline: `calculator("sqrt(16) + 2**3")` returns `12.0`; `calculator("__import__('os')")`
returns `Error: Function not allowed: __import__`; `json_query('{"a":{"b":[10,20]}}', "a.b.1")`
returns `20`.

### `api`: REST and GraphQL

`from duxx_ai.tools.api import get_api_tools`

| Tool | Parameters | What it does |
|---|---|---|
| `rest_call` | `url`, `method="GET"`, `headers="{}"`, `body=""`, `auth_token=""` | Any of GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS via `httpx` (30 s timeout, follows redirects). `auth_token` is sent as `Authorization: Bearer <token>`. |
| `graphql_query` | `endpoint`, `query`, `variables="{}"`, `auth_token=""` | POSTs a GraphQL query. |

These make real network calls to any URL the LLM chooses. If the token must stay secret, do not let
the LLM supply it; wrap the tool in your own function that injects the token.

### `document`: PDFs and text files

`from duxx_ai.tools.document import get_document_tools`

| Tool | Parameters | What it does |
|---|---|---|
| `parse_pdf` | `file_path`, `pages="all"` (or `"1-5,8"`) | Extracts text from PDF pages with `pdfplumber`. |
| `extract_tables` | `file_path`, `format="csv"` (`csv`, `json`, `markdown`) | Extracts tables from a PDF with `pdfplumber`. |
| `summarize_document` | `file_path`, `max_length=500` | Despite the name, it does **not** summarise: it returns the first `max_length` characters of the text (PDF via `pdfplumber`, other files read as UTF-8) so the LLM can summarise it. |

### `financial`: market data and ratios

`from duxx_ai.tools.financial import get_financial_tools`

| Tool | Parameters | Needs |
|---|---|---|
| `stock_price` | `symbol`, `period="1d"` | `yfinance`, network |
| `market_analysis` | `symbols` (comma-separated), `metrics="price,volume"` | `yfinance`, network |
| `portfolio_metrics` | `holdings` (JSON list of `{symbol, shares, cost_basis}`), `benchmark="SPY"` | `yfinance`, network |
| `currency_convert` | `amount`, `from_currency`, `to_currency` | `yfinance` forex pairs, network |
| `financial_ratios` | `revenue`, `net_income`, `total_assets`, `total_equity`, `total_debt` | Nothing; pure arithmetic |

`financial_ratios` returns net profit margin, ROA, ROE, debt-to-equity, debt-to-assets, asset
turnover and equity multiplier as JSON (verified offline). Yahoo Finance data is unofficial and may
be delayed or rate-limited.

### `security`: logs, compliance, TLS

`from duxx_ai.tools.security import get_security_tools`

| Tool | Parameters | Real or placeholder |
|---|---|---|
| `scan_vulnerabilities` | `target`, `scan_type="basic"` (`basic`, `standard`, `deep`) | **Placeholder.** Requires approval. Scans nothing; returns 1 to 3 canned findings depending on `scan_type`. |
| `check_compliance` | `config` (JSON string), `framework="SOC2"` (`SOC2`, `HIPAA`, `PCI_DSS`, `ISO27001`, `GDPR`) | **Simplified.** Checks four fixed keys in your JSON: `encryption_at_rest`, `access_logging`, `mfa_enabled`, `password_min_length >= 12`. The same four checks are used for every framework; this is not a compliance assessment. |
| `analyze_log` | `log_content`, `pattern="anomaly"` | **Real** regex scan. Built-in modes `anomaly`, `auth_failure`, `injection`, `brute_force`, or pass your own regex. Returns up to 100 findings with line numbers. |
| `check_ssl` | `domain` | **Real.** Opens a TLS connection to `domain:443` and returns certificate details. |

### `email`, `calendar`, `database`, `devops`, `analytics`: placeholders

These tools let you prototype agent flows, but every one of them returns sample data marked
`[PLACEHOLDER]` and performs no real action. To use them for real, write your own tools with the
same names and parameters that call your systems.

| Module | Tools (approval required in **bold**) |
|---|---|
| `email` | **`send_email`**(`to`, `subject`, `body`, `cc=""`), `read_inbox`(`folder="inbox"`, `limit=10`), `search_email`(`query`, `folder="all"`, `limit=10`), **`reply_email`**(`message_id`, `body`) |
| `calendar` | **`schedule_meeting`**(`title`, `start`, `end`, `attendees`, `description=""`), `check_availability`(`date`, `attendees`), `list_events`(`start_date`, `end_date`), **`cancel_event`**(`event_id`) |
| `database` | **`sql_query`**(`query`, `connection_string=""`, `params="{}"`), `nosql_query`(`collection`, `filter="{}"`, `limit=10`), `describe_table`(`table_name`, `connection_string=""`) |
| `devops` | **`deploy_service`**(`service_name`, `version`, `environment`), `check_status`(`service_name`, `environment="production"`), **`rollback`**(`service_name`, `to_version`), `get_logs`(`service_name`, `lines=100`, `level="all"`), **`scale_service`**(`service_name`, `replicas`) |
| `analytics` | `track_metrics`(`metric_name`, `value`, `tags="{}"`), `generate_report`(`data_source`, `report_type="summary"`, `format="markdown"`), `query_metrics`(`metric_name`, `start_time`, `end_time`, `aggregation="avg"`) |

`sql_query` ignores `connection_string` and never connects to a database.

### `finagent`: financial data agent toolkit

`duxx_ai.tools.finagent` is a separate, larger set of 43 financial data tools plus a
`FinancialAgent.create(llm_provider="openai", llm_model="gpt-4o", tools=None)` helper that returns
a configured `Agent`. Note that its `get_financial_tools()` is a **different function** from
`duxx_ai.tools.financial.get_financial_tools()`, and `finagent` is not part of the registry.

```python
from duxx_ai.tools.finagent import get_financial_tools, list_financial_tools

for info in list_financial_tools():
    print(info["name"], "-", info["description"])
```

Tools: `stock_price`, `company_profile`, `income_statement`, `balance_sheet`, `cash_flow`,
`market_news`, `crypto_price`, `forex_rates`, `economic_indicator`, `sec_filings`,
`options_chain`, `dividends`, `insider_trading`, `analyst_recommendations`, `market_index`,
`commodity_price`, `compare_stocks`, `earnings_calendar`, `institutional_holders`, `etf_info`,
`etf_holdings`, `treasury_rates`, `yield_curve`, `credit_spreads`, `technical_indicator`,
`quantitative_analysis`, `correlation_matrix`, `regression_analysis`, `stock_discovery`,
`short_interest`, `pmi`, `consumer_sentiment`, `housing_starts`, `retail_sales`,
`money_supply`, `trade_balance`, `industrial_production`, `alpha_vantage`, `fmp_data`,
`polygon_data`, `tiingo_data`, `finnhub_data`, `intrinio_data`.

Data sources: Yahoo Finance (`yfinance`, with a raw HTTP fallback for prices), CoinGecko,
open.er-api.com, SEC EDGAR full-text search, and FRED. Environment variables read by this module:

| Variable | Used by |
|---|---|
| `FRED_API_KEY` | `economic_indicator`, `treasury_rates`, `yield_curve`, `credit_spreads`, `pmi`, `consumer_sentiment`, `housing_starts`, `retail_sales`, `money_supply`, `trade_balance`, `industrial_production` |
| `ALPHA_VANTAGE_KEY` | `alpha_vantage` |
| `FMP_API_KEY` | `fmp_data` |
| `POLYGON_API_KEY` | `polygon_data` |
| `TIINGO_API_KEY` | `tiingo_data` |
| `FINNHUB_API_KEY` | `finnhub_data` |
| `INTRINIO_API_KEY` | `intrinio_data` |

If a key is missing the tool returns a message such as `[Set FRED_API_KEY. ...]` instead of
failing.

!!! bug "Known issue: `finagent` tools fail when an agent calls them"
    The `finagent` tool functions take a single positional `call` argument, but
    `Tool.execute()` calls bound functions with keyword arguments. Through an `Agent` (or
    `FinancialAgent.create()`), every `finagent` tool currently returns an error such as
    `TypeError: ..._f1() got an unexpected keyword argument 'symbol'`. Verified on this release.
    Until it is fixed, wrap the tools with an adapter:

    ```python
    from duxx_ai.core.tool import Tool
    from duxx_ai.tools.finagent import get_financial_tools


    def call_style_adapter(t: Tool) -> Tool:
        original = object.__getattribute__(t, "_fn")   # the bound function

        async def _run(**kwargs):
            return await original({"arguments": kwargs})

        return Tool(name=t.name, description=t.description,
                    parameters=t.parameters, tags=t.tags).bind(_run)


    fin_tools = [call_style_adapter(t) for t in get_financial_tools(["stock_price", "company_profile"])]
    ```

    With the adapter, `industrial_production` (no `FRED_API_KEY` set) correctly returned the
    `[Set FRED_API_KEY ...]` message in testing.

## Write good tools

- Give each tool one clear job and a description that says when to use it.
- Return strings or small JSON-serialisable values; the agent converts the result with `str()`
  before sending it to the LLM.
- Return error messages instead of raising when the LLM can recover (for example "file not
  found"). Unexpected exceptions are still captured into `ToolResult.error`.
- Mark anything with side effects `requires_approval=True` and give the agent an
  `approval_callback`.
- Keep secrets out of tool parameters; read them inside the function from your own config.

## See also

- [Agents](agents.md) for the agent loop that calls tools.
- [MCP tools](mcp.md) to load tools from, or expose tools to, Model Context Protocol servers.
- [Governance](governance.md) for guardrails around agent input and output.
- [Security](../operations/security.md) for running tools safely in production.
- See the API reference: [Tools](../reference/tools.md) and [Core](../reference/core.md).
