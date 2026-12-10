# Debug

`duxx_ai.debug` is the causal trace replay debugger: `CapturingChat` and
`CapturingTool` record each LLM and tool call, and `TraceReplayer`
re-executes the recorded run with per-step overrides and diffs the
result.

!!! warning "Beta"
    `debug` is **Beta**. It talks to a running `duxx-server` daemon
    through a `redis.Redis` client (`REPLAY.*` commands). It does not
    work with the embedded `duxxdb` wheel.

The docstrings in this package use NumPy style.

Guide: [Trace replay debugger](../guides/debug-replay.md).

::: duxx_ai.debug.capture
    options:
      show_root_full_path: true
      docstring_style: numpy

::: duxx_ai.debug.replay
    options:
      show_root_full_path: true
      docstring_style: numpy
