# Changelog

## Versioning

Duxx AI is in **alpha** (`Development Status :: 3 - Alpha` on PyPI) and
uses `0.x` version numbers. Until 1.0:

* A minor version (`0.30` to `0.31`) can add, change or remove APIs.
  Breaking changes are possible in any minor release.
* Module maturity is tracked separately as Stable, Beta or Experimental;
  see [Module status](../concepts/module-status.md). Stable modules are
  the least likely to change.
* Pin an exact version (`duxx-ai==0.31.0`) in production and read this
  page before upgrading.

The GitHub releases at
[github.com/bankyresearch/duxx-ai/releases](https://github.com/bankyresearch/duxx-ai/releases)
are the source for the entries below.

## Unreleased

On `main`, not yet released:

* **The `duxxdb` extra now requires `duxxdb>=0.5.0,<0.6`** (was
  `>=0.1.1,<0.2.0`). DuxxDB 0.5 scopes recall to the agent key, so
  `DuxxBackend` no longer lets one `agent_id` recall another's memories.
  Upgrading pulls in duxxdb 0.5.x.
* `DuxxServerBackend` and `DuxxExporter` are tested with the default
  redis-py 8 client against the duxx-server 0.5.0 image in CI. Other
  commands need duxx-server 0.5.1 for a default redis-py 8 client (0.5.0
  hangs on nil replies); with older servers keep `?protocol=2`.
* **`duxx_ai.debug` works against a real duxx-server.** `CapturingChat`
  and `CapturingTool` sent the invocation kind as a plain string, which
  `REPLAY.CAPTURE` rejects, so nothing was captured (with
  `drop_on_capture_error=True` only a warning was logged).
  `TraceReplayer.diff()` read field names the server doesn't send, so its
  steps were always empty. Both now use DuxxDB's format;
  `CapturedInvocation.kind` still reports `"llm_call"` and
  `"tool_call:<name>"`.
* README examples fixed so each runs as written (none did: wrong imports,
  keyword arguments and undefined names). A new test runs every README
  Python block offline with a stubbed provider.

## 0.31.0 (2026-12-10)

Duxx Stack integration and documentation. It contains:

* **Causal trace replay debugger** (`duxx_ai.debug`): `CapturingChat`
  records LLM calls to DuxxDB `REPLAY.*` and `TraceReplayer`
  re-executes them with per-step overrides. See
  [Debug and replay](../guides/debug-replay.md).
* **Self-improving loop** (`duxx_ai.self_improving`) on DuxxDB's
  `PROMPT.*` and `EVAL.*` commands. See
  [Self-improving loop](../guides/self-improving.md).
* Pluggable `MemoryBackend` with `DuxxBackend` for DuxxDB, and
  `DuxxExporter`, which sends traces to a DuxxDB server. See
  [Memory](../guides/memory.md) and [Tracing](../guides/tracing.md).
* A CI workflow, `pyproject.toml` fixes and several bug fixes.
* Preparation for open-sourcing: enterprise material was split out of
  the repository, and the README now states that enterprise capabilities
  are delivered through dxVerb (see [Licensing](licensing.md)).
* A module status table in the README.

## Planned

From the README roadmap. Plans can change.

| Version | Plan |
|---|---|
| 0.32 | Native Python facade for the DuxxDB Phase 7 RESP commands. |
| 0.33 | Async `MemoryBackend` and `TracerExporter`. |
| 0.34 | Move `finetune`, `rl` and the n8n importer into separate packages. |
| 1.0 | Stable APIs. |

## Released versions

All releases below were published between 2026-03-22 and 2026-03-24.
The descriptions follow the GitHub release titles, shortened in a few
places. Integration counts in titles
(for example "145 Vector Stores") include placeholder classes; see
[RAG: what is real and what is a placeholder](../guides/rag.md#what-is-real-and-what-is-a-placeholder).

| Version | Release title |
|---|---|
| 0.30.0 | QA Agent Playground + RL & Autonomous Agent Docs |
| 0.29.0 | Reinforcement Learning Module |
| 0.28.0 | Complete Interrupt System |
| 0.27.0 | AutonomousAgent |
| 0.26.0 | 43 Financial Tools |
| 0.25.0 | Financial Agent (direct data, no extra dependencies) |
| 0.24.0 | Financial Agent (renamed) |
| 0.23.0 | Financial Agent (19 market data tools) |
| 0.22.0 | Independent Framework (no external references) |
| 0.21.0 | Graph Analytics Documentation |
| 0.20.0 | 35+ Graph Algorithms |
| 0.19.0 | Graph Analytics (NetworkX) |
| 0.18.0 | Comprehensive Documentation |
| 0.17.0 | Contextual Retrieval |
| 0.16.0 | Complete Documentation |
| 0.15.0 | 63 Document Loaders |
| 0.14.0 | Integration expansion across categories |
| 0.13.0 | 86 Embedding Providers |
| 0.12.0 | 145 Vector Stores |
| 0.11.0 | 72 Chat Model Providers |
| 0.10.0 | 49 Document Loaders |
| 0.9.0 | 32 Vector Stores |
| 0.8.0 | 45 Retrievers |
| 0.7.0 | 51 Embedding Providers |
| 0.6.0 | 106 Integrations |
| 0.5.0 | MCP Integration |
| 0.4.0 | Graph feature parity (state graphs, reducers, checkpoints) |
| 0.3.0 | 52 New Integrations |
| 0.2.0 | FlowGraph Engine |
| 0.1.0 | First release: Duxx AI v0.1.0 |

The release notes on GitHub describe each version in more detail.
