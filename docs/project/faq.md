# FAQ

## General

### What is Duxx AI?

A Python framework for building LLM agents: single agents with tools,
graph workflows, multi-agent crews, memory, routing, tracing, evaluation
and guardrails. It can use [DuxxDB](../guides/duxxdb.md) as a shared
store for memory, traces, prompts, evaluation scores and replay
captures. Install it with `pip install duxx-ai` and import it as
`duxx_ai`. Start with the [Quickstart](../getting-started/quickstart.md).

### Is it ready for production?

Duxx AI is alpha software (`0.x`). Modules are marked Stable, Beta or
Experimental; see [Module status](../concepts/module-status.md). `core`
and, with DuxxDB, `memory` and tracing are the most mature. Pin an exact
version and read the [Changelog](changelog.md) before upgrading.

### Which Python versions are supported?

Python 3.10 and later.

### Is it free?

Yes. All the code is Apache 2.0. Some hosted capabilities (managed
fine-tuning, a hosted Studio, a credentials manager) are only offered as
a commercial service and are not in the package; see
[Licensing](licensing.md).

## Models and keys

### Which LLM providers can I use?

Many hosted providers and any OpenAI-compatible endpoint, including
local servers such as Ollama, LM Studio and vLLM. See
[LLM providers](../concepts/llm-providers.md).

### Can I run without an internet connection?

Yes, if you point the agent at a local model server and use local tools.
For RAG, use a local embedder such as `HuggingFaceEmbedder` and a local
vector store.

### Where do I put API keys?

Pass them as arguments or set the provider's environment variable (for
example `OPENAI_API_KEY`). Do not commit keys to source control; see
[Security](../operations/security.md).

## DuxxDB

### Do I need DuxxDB?

No, for most features. Agents, graphs, crews, tools, routing, in-process
memory, guardrails, evaluation and tracing to JSON work without it.
You need it for:

* persistent memory through `DuxxBackend` (the `duxxdb` extra, embedded,
  no server), and
* the [self-improving loop](../guides/self-improving.md) and the
  [replay debugger](../guides/debug-replay.md), which need a running
  DuxxDB server and the `duxxdb-server` extra.

See [The Duxx Stack](../getting-started/duxx-stack.md).

### Why can't the self-improving loop use the embedded `duxxdb` wheel?

The loop and the debugger send `PROMPT.*`, `EVAL.*` and `REPLAY.*`
commands over the Redis protocol. The embedded wheel installed by the
`duxxdb` extra (pinned below 0.2.0) does not expose them. Run a DuxxDB
server and connect with `pip install "duxx-ai[duxxdb-server]"`.

## Using the API

### An import from an older example fails. Why?

Some older snippets (including README examples from before they were
corrected) import names from a package that does not re-export them, for
example `from duxx_ai.governance import GuardrailChain`.
Import from the submodule instead
(`from duxx_ai.governance.guardrails import GuardrailChain`). The
[API reference overview](../reference/index.md) lists the imports that
work.

### Is the API synchronous or asynchronous?

Mostly asynchronous. `Agent.run(...)` is a coroutine; call it with
`await` or `asyncio.run(...)`. The RAG loaders, splitters and retrievers
are synchronous, except the contextual retrieval pipeline.

## Features

### Are all the listed integrations real?

No. In `duxx_ai.rag`, many embedder, vector store and retriever classes
are placeholders that fall back to in-memory behaviour or return
nothing. The [RAG guide](../guides/rag.md#what-is-real-and-what-is-a-placeholder)
lists them. Check an integration before you depend on it.

### Does the RL module train my model?

No. The trainers run episodes and compute statistics, but update no
weights. `RLAgent.self_improve()` rewrites the system prompt. See
[What the trainers do and do not do](../guides/reinforcement-learning.md#what-the-trainers-do-and-do-not-do).

### Can I fine-tune a hosted model such as GPT-4o?

Not with Duxx AI. `duxx_ai.finetune` trains open-weight models locally
with LoRA and needs a GPU. It can prepare datasets from your traces that
you then upload to a provider yourself. See
[Fine-tuning](../guides/fine-tuning.md).

### Is there a web UI?

No. `duxx-ai studio` prints a link to a waitlist for a hosted service.
Use the Python API and the [CLI](../guides/cli.md).

### Are there performance benchmarks?

Not for Duxx AI itself. See [Benchmarks](../benchmarks/index.md).

## Getting help

### Something does not work. Where do I look?

Check [Troubleshooting](../operations/troubleshooting.md), then search
or open an issue at
[github.com/bankyresearch/duxx-ai/issues](https://github.com/bankyresearch/duxx-ai/issues).
Include your Duxx AI version, Python version, a minimal example and the
full traceback, with keys removed.

### How do I contribute?

See [Contributing](contributing.md).
