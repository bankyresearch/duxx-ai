# Benchmarks

!!! info "No published Duxx AI benchmarks"
    The Duxx AI repository contains no benchmark suite and no benchmark
    results. This page explains what has been measured elsewhere, what
    the numbers in the README mean, and how to measure your own
    workload.

## What the README numbers are

The README quotes figures from the two examples in `examples/`:

| Example | What the number is |
|---|---|
| `self_improving_demo.py` | A pass-rate change (for example 63.3% to 100%) on a **synthetic** task with a scripted fake model and an in-memory fake DuxxDB client. The "improvement" is built into the fake model's behaviour. It shows the control flow of the loop, not the quality gain you will see on real traffic. |
| `trace_replay_demo.py` | Run time of a scripted replay with fake LLM calls. |
| "About 2 s" run times | Wall-clock time of these demos on a developer machine. They measure Python overhead with no network calls and say nothing about latency with a real model. |

Neither demo calls an LLM or a real DuxxDB server. See
[Self-improving loop](../guides/self-improving.md) and
[Debug and replay](../guides/debug-replay.md) for what they demonstrate.

## DuxxDB benchmarks

DuxxDB, the storage engine used by Duxx AI's memory backend, the
self-improving loop and the replay debugger, publishes its own
benchmarks at
[duxxdb.readthedocs.io/en/latest/benchmarks/](https://duxxdb.readthedocs.io/en/latest/benchmarks/).

Those numbers describe DuxxDB under the conditions stated on that page.
They do not include Duxx AI's Python code, network round trips from your
application, LLM calls, embedding calls or tool calls, which usually
dominate the latency of an agent step. Do not read them as end-to-end
agent latency.

## Where the time goes in an agent

For a typical agent step the costs are, roughly in order:

1. LLM calls (network and generation time, and token cost).
2. Embedding calls, if memory or RAG uses a hosted embedder.
3. Tool calls to external APIs.
4. Memory and retrieval queries (DuxxDB or a vector store).
5. Duxx AI's own Python overhead (prompt assembly, guardrails, tracing).

Measure before optimising; for most applications items 1 to 3 are far
larger than 4 and 5.

## Measuring your own workload

Duxx AI already records what you need:

* **Latency and token usage per step.** Attach a `Tracer`
  (see [Tracing](../guides/tracing.md)). Every LLM call, tool call and
  agent run becomes a span with start and end times; LLM spans carry
  the provider's token usage. Export with `JSONExporter` for offline analysis or
  `DuxxExporter` to query spans in DuxxDB.
* **Quality.** Use `AgentEvaluator` with a fixed set of `EvalCase`s
  (see [Evaluation](../guides/evaluation.md)). Results include per-case
  scores and latency percentiles, and `detect_regression()` or
  `compare_experiments()` shows the difference between two runs, for
  example two models or two prompts.
* **Model routing trade-offs.** The adaptive router estimates the cost of
  each routing decision (see [Routing](../guides/routing.md)).

A simple, reproducible setup:

1. Freeze a set of 50 to 200 representative inputs with expected
   outputs or scoring rules.
2. Pin the model names, temperatures and prompt versions.
3. Run the evaluation several times and report the median and spread,
   not a single run.
4. Record the environment: Duxx AI version, model and provider, region,
   hardware, and whether caches were warm.
5. Compare changes against the same frozen set.

If you publish results, include all of the above so others can
reproduce them.
