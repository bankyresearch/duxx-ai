# Tracing and observability

Duxx AI records what an agent does as **spans** grouped into **traces**, in
the style of OpenTelemetry. This guide shows how to read traces in process,
print them, write them to a file, send them to an OpenTelemetry backend, and
persist them in DuxxDB.

!!! info "Status"
    `observability.tracer` is **Stable** with `DuxxExporter`.

## What gets traced

Every `Agent` has a `Tracer` (a new one if you do not pass one). Each
`run()` produces one trace:

| Span name | Attributes |
|---|---|
| `agent.<name>.run` (root) | `agent.name`, `input`, `output` or `error` |
| `agent.<name>.llm_call` (one per model call) | `model`, `tokens` (provider usage dict) |
| `tool.<tool_name>` (one per tool call) | `tool.name`, `tool.args`, `tool.result` (first 500 chars), `tool.error` |
| `subagent.<name>` | from `spawn_subagent()` |

`stream()` is not traced.

## Read traces in process

```python
agent = Agent(config, tools=tools)
await agent.run("Where is order A100?")

trace = agent.tracer.traces[-1]
for span in trace.spans:
    print(span.name, f"{span.duration_ms:.1f} ms", span.status)
print(trace.get_token_usage())          # {'input_tokens': ..., 'output_tokens': ..., 'total_tokens': ...}
print(agent.tracer.get_cost_summary())  # totals across all traces
```

`tracer.traces` grows for the life of the tracer. In a long-running service,
clear it (`tracer.traces.clear()`) or create tracers per request.

## Add your own spans

`Tracer.span(name)` is a context manager. Nested spans become children;
when the outermost span closes, the trace is passed to every exporter.

```python
from duxx_ai import Tracer
from duxx_ai.observability.tracer import ConsoleExporter, JSONExporter

tracer = Tracer(exporters=[ConsoleExporter(), JSONExporter("traces.jsonl")])

with tracer.span("pipeline") as root:
    root.set_attribute("user", "u-42")
    with tracer.span("retrieve") as s:
        s.add_event("cache_miss", key="q1")
    with tracer.span("llm_call") as s:
        s.set_attribute("tokens", {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150})

print(tracer.get_cost_summary())
```

Output (verified; durations vary):

```text
pipeline (0.0ms)
├── retrieve (0.0ms) OK
├── llm_call (0.0ms) OK
└── Tokens: 150 (in=120, out=30)
{'total_traces': 1, 'total_spans': 3, 'total_duration_ms': 0.0, 'total_tokens': 150, 'input_tokens': 120, 'output_tokens': 30}
```

If code inside a span raises, the span gets `status="error"` and an
`exception` attribute, and the exception propagates. Token usage is summed
from any span attribute named `tokens` that contains `prompt_tokens` /
`input_tokens`, `completion_tokens` / `output_tokens` and `total_tokens`.

Pass the same tracer to an agent to put its spans inside yours:
`Agent(config, tracer=tracer)`.

## Exporters

Exporters are objects; pass instances, not names.

| Exporter | Import | Output |
|---|---|---|
| `ConsoleExporter()` | `duxx_ai.observability.tracer` | A tree printed with Rich. |
| `JSONExporter(filepath="traces.jsonl")` | `duxx_ai.observability.tracer` | One JSON object per trace appended to the file (`trace_id`, `spans`, `metadata`, `duration_ms`, `token_usage`). |
| `OTelExporter(service_name="duxx_ai", endpoint=None)` | `duxx_ai` or `duxx_ai.observability.tracer` | Re-emits spans through the OpenTelemetry SDK. |
| `DuxxExporter(url, *, thread_id=None, timeout=5.0, drop_on_error=True)` | `duxx_ai.observability.duxx_exporter` | Sends spans to a `duxx-server` with `TRACE.RECORD`. |

An exporter that raises is logged as a warning and does not stop the others.

### Write your own exporter

```python
from duxx_ai.observability.tracer import TracerExporter


class PrintIdsExporter(TracerExporter):
    def export(self, trace):
        print(trace.id, [s.name for s in trace.spans])
```

## Send traces to OpenTelemetry

```bash
pip install opentelemetry-exporter-otlp
```

```python
from duxx_ai import OTelExporter, Tracer

tracer = Tracer(exporters=[OTelExporter(service_name="support-bot", endpoint="http://localhost:4317")])
```

Behaviour to be aware of:

- With an `endpoint`, spans are sent with the OTLP gRPC exporter. Without the
  `opentelemetry-exporter-otlp` package a warning is logged and nothing is
  sent.
- The constructor calls `opentelemetry.trace.set_tracer_provider(...)`, which
  replaces the global provider. If your application already configures
  OpenTelemetry, create only one `OTelExporter` and expect it to own the
  global provider.
- Spans are re-created at export time: child spans are nested under the root
  but not under each other, timestamps are the export time rather than the
  original times, and only `str`, `int`, `float` and `bool` attributes are
  copied (prefixed with `duxx_ai.`).

Use it for a quick view in Jaeger or similar; use `DuxxExporter` or your own
exporter when you need exact timings and hierarchy.

## Persist traces in DuxxDB

```bash
pip install "duxx-ai[duxxdb-server]"
```

```python
import os
from duxx_ai import Tracer
from duxx_ai.observability.duxx_exporter import DuxxExporter

tracer = Tracer(exporters=[DuxxExporter(os.environ["DUXX_SERVER_URL"], thread_id="user-42-session")])
```

`DuxxExporter` keeps the full parent-child tree and original timestamps
(converted to nanoseconds). `thread_id` tags every span so a multi-turn
conversation can be fetched with `TRACE.THREAD`. The constructor pings the
server and raises `ConnectionError` if it is unreachable. Details and query
examples: [Using DuxxDB](duxxdb.md#export-traces-to-duxxdb) and the DuxxDB
[traces primitive](https://duxxdb.readthedocs.io/en/latest/primitives/traces/).

Exports are synchronous: when a run finishes, the agent waits while every
span is sent. Keep the server close to your workers.

## Concurrency

A `Tracer` keeps one span stack. If several coroutines use the same tracer at
the same time, their spans can end up in the wrong trace. Give each
concurrent agent run its own `Tracer` (exporter instances can be shared).

## Evaluation

`AgentEvaluator` (also in `duxx_ai.observability`) runs test cases against
an agent. It is covered in [Evaluation](evaluation.md).

## See also

- [Trace replay debugger](debug-replay.md) for re-running captured steps
- See the API reference: [Observability](../reference/observability.md)
