# Installation

This page shows how to install Duxx AI, which optional extras exist, and how
to give it the API keys your model provider needs.

## Requirements

- Python 3.10, 3.11 or 3.12 (`requires-python = ">=3.10"`).
- Core dependencies are installed automatically: `pydantic>=2`, `httpx`,
  `tiktoken`, `opentelemetry-api`, `opentelemetry-sdk`, `rich`, `click`,
  `jinja2`, `pyyaml`.

## Which version you get

| Source | Version | Notes |
|---|---|---|
| PyPI (`pip install duxx-ai`) | 0.30.0 | Latest published release. |
| GitHub `main` | 0.31.0 | What this documentation describes. |

Version 0.31.0 added the pluggable memory backends
(`InProcessBackend`, `DuxxBackend`, `DuxxServerBackend`) and the
`DuxxExporter` trace exporter. Until 0.31.0 is published, install from
GitHub if you need them (see [Install from source](#install-from-source)).

## Install from PyPI

```bash
pip install duxx-ai
```

Check it worked:

```bash
duxx-ai info
python -c "import duxx_ai; print(duxx_ai.__version__)"
```

## Optional extras

Extras add dependencies for optional features. Quote the argument so your
shell does not expand the brackets.

| Extra | Installs | Use it for |
|---|---|---|
| `duxxdb` | `duxxdb>=0.1.1,<0.2.0` | Embedded DuxxDB memory backend (`DuxxBackend`). See [Using DuxxDB](../guides/duxxdb.md). |
| `duxxdb-server` | `redis>=5.0` | Remote `duxx-server` memory backend (`DuxxServerBackend`), `DuxxExporter`, and the self-improving and replay modules that talk RESP. |
| `tools` | `yfinance>=0.2`, `pdfplumber>=0.10` | Live market data and PDF reading in the built-in tools. See [Tools](../guides/tools.md). |
| `finetune` | `torch`, `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `accelerate` | Fine-tuning pipelines. Large download; GPU recommended. See [Fine-tuning](../guides/fine-tuning.md). |
| `all` | `finetune`, `tools`, `duxxdb`, `duxxdb-server` | Everything except `dev`. |
| `dev` | `pytest`, `pytest-asyncio`, `ruff`, `mypy` | Running the test suite and linters. |

```bash
pip install "duxx-ai[duxxdb]"
pip install "duxx-ai[duxxdb-server]"
pip install "duxx-ai[duxxdb,duxxdb-server,tools]"
pip install "duxx-ai[all]"
```

!!! warning "The `duxxdb` extra pins an old DuxxDB wheel"
    `duxx-ai[duxxdb]` requires `duxxdb>=0.1.1,<0.2.0`, so pip installs
    duxxdb 0.1.2 even though DuxxDB itself is at 0.4.3. The embedded backend
    works with 0.1.2 (vector + keyword recall, persistence, row caps). Newer
    DuxxDB features are reached through a `duxx-server` daemon instead. Details
    in [Using DuxxDB](../guides/duxxdb.md#version-compatibility).

Some features need packages that no extra installs:

| Feature | Install yourself |
|---|---|
| AWS Bedrock provider | `boto3` |
| OTLP export from `OTelExporter` | `opentelemetry-exporter-otlp` |
| Graph metrics with NetworkX | `networkx` (optional; a basic fallback runs without it) |
| MCP SDK transport | `mcp` (see [MCP tools](../guides/mcp.md)) |

## Install from source

Install the current `main` branch directly from GitHub:

```bash
pip install "duxx-ai @ git+https://github.com/bankyresearch/duxx-ai.git"
pip install "duxx-ai[duxxdb,duxxdb-server] @ git+https://github.com/bankyresearch/duxx-ai.git"
```

For development, clone and install in editable mode:

```bash
git clone https://github.com/bankyresearch/duxx-ai.git
cd duxx-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest tests -q
```

On a clean checkout the suite reports 130 passed and 4 skipped. The skipped
tests need a running `duxx-server` (set `DUXX_SERVER_URL` and install the
`duxxdb-server` extra to run them).

## Set provider API keys

Duxx AI reads model keys from environment variables when `LLMConfig.api_key`
is empty. The most common ones:

| Provider key | Environment variable |
|---|---|
| `openai` | `OPENAI_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `google`, `gemini` | `GOOGLE_API_KEY` |
| `groq` | `GROQ_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `together` | `TOGETHER_API_KEY` |
| `bedrock` | none: standard AWS credentials used by `boto3` |
| `ollama`, `lmstudio`, `vllm`, `local` | none |

The full list of more than 70 provider keys and their variables is on
[LLM providers](../concepts/llm-providers.md).

=== "macOS / Linux"

    ```bash
    export OPENAI_API_KEY="sk-..."      # placeholder: use your own key
    ```

=== "Windows (PowerShell)"

    ```powershell
    $env:OPENAI_API_KEY = "sk-..."      # placeholder: use your own key
    ```

Duxx AI does not load `.env` files. Use your shell, your process manager or a
package such as `python-dotenv` if you keep keys in a file.

Some built-in finance tools read their own keys (for example `FRED_API_KEY`,
`POLYGON_API_KEY`); see [Tools](../guides/tools.md).

## Next steps

- [Quickstart](quickstart.md): build and run your first agent.
- [The Duxx Stack](duxx-stack.md): how Duxx AI and DuxxDB fit together.
