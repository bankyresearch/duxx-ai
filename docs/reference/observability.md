# Observability

`duxx_ai.observability` contains the span `Tracer` and its exporters
(console, JSON lines, OpenTelemetry, DuxxDB), plus the in-process
`AgentEvaluator`.

!!! success "Mixed status"
    `observability.tracer` is **Stable** with `DuxxExporter`.
    `observability.evaluator` is **Experimental**: it runs evaluations
    in memory only. For persistent evaluation runs use DuxxDB
    ([DuxxDB eval](https://duxxdb.readthedocs.io/en/latest/primitives/eval/)).

`duxx_ai.observability` itself only re-exports `DuxxExporter` (lazily,
so `redis` is imported only when you use it). Import `Tracer` from
`duxx_ai` or `duxx_ai.observability.tracer`, and `AgentEvaluator` from
`duxx_ai` or `duxx_ai.observability.evaluator`.

Guides: [Tracing and observability](../guides/tracing.md),
[Evaluation](../guides/evaluation.md).

::: duxx_ai.observability.tracer
    options:
      show_root_full_path: true

::: duxx_ai.observability.duxx_exporter
    options:
      show_root_full_path: true

::: duxx_ai.observability.evaluator
    options:
      show_root_full_path: true
