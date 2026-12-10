# API reference

These pages are generated from the docstrings and signatures in the
`duxx_ai` source code (version 0.31.0 on the `main` branch). They list
every public class, function and attribute; the [guides](../guides/agents.md)
explain how to use them.

## How the reference is organised

There is one page per package. Each page starts with a short
description and the package's status, followed by one section per
module, titled with the full module path (for example
`duxx_ai.core.agent`). Inside a module section, classes, functions and
attributes appear in source order. Names that start with an underscore
are hidden.

| Page | Modules | Status |
|---|---|---|
| [Core](core.md) | `duxx_ai.core.*` | Stable (agent, tool, message); the rest Beta |
| [Tools](tools.md) | `duxx_ai.tools.*` | Beta |
| [Orchestration](orchestration.md) | `duxx_ai.orchestration.*` | Beta |
| [Memory](memory.md) | `duxx_ai.memory.*` | Stable with `DuxxBackend`; experimental in-process |
| [Router](router.md) | `duxx_ai.router.adaptive` | Beta |
| [Observability](observability.md) | `duxx_ai.observability.*` | Tracer Stable with `DuxxExporter`; evaluator Experimental |
| [Governance](governance.md) | `duxx_ai.governance.*` | Experimental |
| [RAG](rag.md) | `duxx_ai.rag.*` | Experimental |
| [Self-improving](self-improving.md) | `duxx_ai.self_improving.*` | Beta |
| [Debug](debug.md) | `duxx_ai.debug.*` | Beta |
| [Fine-tuning](finetune.md) | `duxx_ai.finetune.*` | Experimental |
| [RL](rl.md) | `duxx_ai.rl.*` | Experimental |
| [Agents and templates](templates.md) | `duxx_ai.templates.*`, `duxx_ai.agents.qa_agent` | Experimental |
| [Importers](importers.md) | `duxx_ai.importers.*` | Experimental |

The statuses come from the [module status table](../concepts/module-status.md).
`duxx_ai.cli` (the `duxx-ai` command) is documented in the
[CLI guide](../guides/cli.md) rather than here.

### Docstring styles

Most modules use Google-style docstrings. `duxx_ai.self_improving` and
`duxx_ai.debug` use NumPy-style docstrings with reStructuredText
directives such as `.. code-block::`; the reference renders their
parameter sections, but code samples inside those docstrings appear as
plain indented text. The guides contain tested versions of those
examples.

## Top-level exports

`import duxx_ai` gives you these names directly (from
`duxx_ai/__init__.py`), so `from duxx_ai import Agent` works:

| Name | Defined in |
|---|---|
| `Agent`, `AgentConfig` | [`duxx_ai.core.agent`](core.md#duxx_ai.core.agent) |
| `AutonomousAgent`, `ExecutionTrace`, `ReasoningStrategy` | [`duxx_ai.core.autonomous`](core.md#duxx_ai.core.autonomous) |
| `Message`, `Role` | [`duxx_ai.core.message`](core.md#duxx_ai.core.message) |
| `Tool`, `tool` | [`duxx_ai.core.tool`](core.md#duxx_ai.core.tool) |
| `AuditLog` | [`duxx_ai.governance.audit`](governance.md#duxx_ai.governance.audit) |
| `Guardrail`, `GuardrailChain` | [`duxx_ai.governance.guardrails`](governance.md#duxx_ai.governance.guardrails) |
| `MemoryManager` | [`duxx_ai.memory.manager`](memory.md#duxx_ai.memory.manager) |
| `AgentEvaluator`, `EvalCase`, `EvalResult` | [`duxx_ai.observability.evaluator`](observability.md#duxx_ai.observability.evaluator) |
| `Tracer`, `OTelExporter` | [`duxx_ai.observability.tracer`](observability.md#duxx_ai.observability.tracer) |
| `Crew`, `CrewAgent` | [`duxx_ai.orchestration.crew`](orchestration.md#duxx_ai.orchestration.crew) |
| `Graph`, `Node`, `Edge`, `GraphInterrupt`, `append_reducer`, `sum_reducer`, `merge_dict_reducer` | [`duxx_ai.orchestration.graph`](orchestration.md#duxx_ai.orchestration.graph) |
| `AdaptiveRouter` | [`duxx_ai.router.adaptive`](router.md#duxx_ai.router.adaptive) |

`duxx_ai.__version__` is `"0.31.0"`.

## Sub-package exports

Some sub-packages re-export their main classes and some do not. When a
package has no exports, import from the module.

| Package | `from <package> import ...` works for |
|---|---|
| `duxx_ai.core` | `Agent`, `AgentConfig`, `AgentState`, `Tool`, `ToolParameter`, `tool`, `Message`, `Conversation`, the LLM classes (`LLMConfig`, `LLMResponse`, `LLMProvider`, `LLMCache`, `RateLimiter`, `CachedProvider`) and the patterns (`ReActAgent`, `AgentHandoff`, `OrchestratorWorker`, `ParallelGuardrails`, `AgenticRAG` and others). `Role` is not re-exported here; use `duxx_ai.Role` or `duxx_ai.core.message.Role`. |
| `duxx_ai.memory` | `MemoryManager`, the five tier classes, `MemoryEntry`, `MemoryBackend`, `InProcessBackend`; `DuxxBackend` and `DuxxServerBackend` load lazily. |
| `duxx_ai.memory.storage` | `MemoryBackend`, `InProcessBackend`; `DuxxBackend` and `DuxxServerBackend` load lazily. |
| `duxx_ai.observability` | Only `DuxxExporter` (lazily). Import `Tracer` and `AgentEvaluator` from `duxx_ai` or their modules. |
| `duxx_ai.rag` | `Document`, `DocumentLoader`, `TextLoader`, `CSVLoader`, `JSONLLoader`, `WebLoader`, `TextSplitter`, `CharacterSplitter`, `RecursiveSplitter`, `TokenSplitter`, `Embedder`, `OpenAIEmbedder`, `LocalEmbedder`, `VectorStore`, `InMemoryVectorStore`, `Retriever`, `VectorRetriever`, `KeywordRetriever`, `HybridRetriever`. Everything else is imported from its module. |
| `duxx_ai.self_improving` | `SelfImprovingAgent` and all its components. |
| `duxx_ai.debug` | `CapturingChat`, `CapturingTool`, `TraceReplayer`, the result types and the override helpers. |
| `duxx_ai.finetune` | Pipeline, dataset and registry classes and functions (not the connectors or converter). |
| `duxx_ai.templates` | Every template class, `AgentTemplate` and the `TEMPLATES` registry. |
| `duxx_ai.importers` | `N8nImporter`, `N8nWorkflow`, `N8nConversionResult`. |
| `duxx_ai.agents` | Nothing; use `duxx_ai.agents.qa_agent`. |
| `duxx_ai.governance` | Nothing; use the submodules. |
| `duxx_ai.orchestration` | Nothing; use the submodules or the top-level `duxx_ai` exports. |
| `duxx_ai.router` | Nothing; use `duxx_ai.router.adaptive` or `duxx_ai.AdaptiveRouter`. |
| `duxx_ai.rl` | Nothing; use the submodules. |
| `duxx_ai.tools` | Nothing; use the submodules. |

!!! note "Imports from older examples"
    Older examples (including the project README before it was corrected)
    import names from packages that do not export them, for example
    `from duxx_ai.governance import GuardrailChain, RBACManager`,
    `from duxx_ai.orchestration import Graph`,
    `from duxx_ai.router import AdaptiveRouter` and
    `from duxx_ai.observability import Tracer, AgentEvaluator`. These
    raise `ImportError` in 0.31.0. Use the imports shown on this page.
