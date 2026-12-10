# Trace replay debugger

`duxx_ai.debug` records every LLM and tool call an agent makes, then lets
you step through the recorded run later, re-execute it with changes
(another model, another prompt version, a corrected tool result, a
skipped step), and see which steps produced different output.

!!! warning "Beta"
    `debug` is **Beta**: it works and has tests
    (`tests/test_debug_replay.py`), but the API may change before 1.0.

## Requirements

Recording and replay are stored by DuxxDB's `REPLAY.*` commands, so you
need:

* a running `duxx-server` daemon (the `REPLAY.*` commands are present in
  every tagged DuxxDB release from v0.1.2 onward), and
* `redis-py`: `pip install "duxx-ai[duxxdb-server]"`.

The embedded `duxxdb` wheel is not supported: the classes below only
call `client.execute_command(...)`, which the embedded wheel does not
provide.

Commands used: `REPLAY.CAPTURE` (recording), `REPLAY.GET_SESSION`,
`REPLAY.START`, `REPLAY.STEP`, `REPLAY.RECORD`, `REPLAY.COMPLETE`,
`REPLAY.GET_RUN` and `REPLAY.DIFF` (replaying). The server-side model
is described in the [DuxxDB documentation](https://duxxdb.readthedocs.io/en/latest/).

## 1. Record a run

Wrap the functions your agent already calls. A chat function takes a
list of `{"role", "content"}` messages and returns text; a tool function
takes a dict of arguments.

```python
import redis
from duxx_ai.debug import CapturingChat, CapturingTool

# With redis-py 8 and a duxx-server older than 0.5.1, also pass protocol=2.
client = redis.Redis(host="localhost", port=6379, decode_responses=True)


def my_llm(messages, model=None, temperature=None):
    ...  # call your provider and return the assistant text


def lookup_city(args: dict) -> dict:
    return {"city": "Boston"}  # bug: order 9910 ships to Berlin


trace_id = "order-9910-run-1"   # one id per agent run
chat = CapturingChat(my_llm, client=client, trace_id=trace_id, model="gpt-4o-mini")
tool = CapturingTool(lookup_city, client=client, trace_id=trace_id, tool_name="lookup_city")

plan = chat([{"role": "system", "content": "PLANNER"},
             {"role": "user", "content": "Where does order 9910 ship?"}])
result = tool({"order_id": "9910"})
answer = chat([{"role": "system", "content": "SUMMARIZE"},
               {"role": "user", "content": f"city={result['city']}"}])
```

Each call writes one `REPLAY.CAPTURE` row under `trace_id`, in call
order:

* chat calls are stored with `kind={"kind": "llm_call"}`,
  `input={"messages": [...]}` and `output={"content": reply}`;
* tool calls are stored with `kind={"kind": "tool_call", "tool": "<tool_name>"}`,
  `input={"args": {...}}` and `output={"value": result}`.

When read back, `CapturedInvocation.kind` reports these as the strings
`"llm_call"` and `"tool_call:<tool_name>"`.

`CapturingChat` options:

| Parameter | Default | Meaning |
|---|---|---|
| `base` | required | Your chat function. |
| `client` | required | `redis.Redis` connected to `duxx-server`. |
| `trace_id` | required | Reuse the same id for every call in one run. |
| `model` | `None` | Model label stored on each step. |
| `prompt_name`, `prompt_version` | `None` | Pointer to a DuxxDB prompt version, stored on each step. |
| `span_id_fn` | `None` | Zero-argument function returning your tracer's current span id, to link steps to spans. |
| `drop_on_capture_error` | `True` | If writing the row fails, log a warning and carry on. Set `False` to raise instead. |

`CapturingTool` takes `base`, `client`, `trace_id`, `tool_name`,
`span_id_fn` and `drop_on_capture_error` with the same meaning.

If the wrapped function raises, a row is still written (with
`metadata={"error": True, "error_class": ..., "error_msg": ...}`) and the
exception is re-raised.

## 2. Inspect it

```python
from duxx_ai.debug import TraceReplayer

replayer = TraceReplayer(client, "order-9910-run-1")
for inv in replayer.invocations:
    print(inv.idx, inv.kind, inv.model, inv.output)
```

```text
0 llm_call gpt-4o-mini {'content': 'CALL_TOOL lookup_city order_id=9910'}
1 tool_call:lookup_city None {'value': {'city': 'Boston'}}
2 llm_call gpt-4o-mini {'content': 'Your order #9910 will ship to Boston.'}
```

Each item is a `CapturedInvocation` with `idx`, `kind`, `span_id`,
`model`, `prompt_name`, `prompt_version`, `input`, `output`, `metadata`
and `recorded_at_unix_ns`. The session is fetched on first access and
cached; call `replayer.reload()` to fetch it again. An unknown
`trace_id` raises `LookupError`.

## 3. Replay with overrides

Build overrides with these helpers and pass them to `replay()`:

| Helper | Effect on the step at `at_idx` |
|---|---|
| `swap_model(at_idx=, model=)` | Replaces the step's `model`. |
| `swap_prompt(at_idx=, prompt_name=, prompt_version=)` | Replaces the step's prompt pointer. The captured messages are not re-rendered; your chat function must load that version itself (see below). |
| `set_temperature(at_idx=, temperature=)` | Sets `input["temperature"]`. |
| `inject_output(at_idx=, output=)` | Uses `output` as the step's result. Your functions are not called for this step. |
| `skip(at_idx=)` | Drops the step. It shows up in the diff with no output. |

```python
from duxx_ai.debug import swap_model

result = replayer.replay(
    chat=my_llm,
    overrides=[swap_model(at_idx=0, model="gpt-4o")],
)
diff = result.diff()
print(f"{diff.differing_count}/{len(diff.steps)} steps differ")
for step in diff.steps:
    if step.differs:
        print(step.idx, step.original_output, "->", step.replayed_output)
```

`replay(*, overrides=None, chat=None, mode="live", metadata=None)`
returns a `ReplayResult` with `replay_run_id`, `mode`, `steps_executed`,
`overrides_applied` and a `diff()` method. `diff()` returns a
`ReplayDiff` with `steps` (a list of `DiffStep(idx, original_output,
replayed_output, differs)`) and `differing_count`.

### How steps are re-executed

* **LLM steps** (`kind="llm_call"`) call your `chat` function with the
  captured messages. The result is stored as `{"content": reply}`.
* **Tool steps** and any other kind are not re-run: the captured output
  is replayed as is. To change a tool result, use `inject_output`.
* **Override values reach your chat function only if it accepts them.**
  The replayer inspects the signature of `chat` and passes `model`,
  `prompt_name`, `prompt_version` and `temperature` as keyword arguments
  when the function declares them (or `**kwargs`). If you set
  `swap_model`, `swap_prompt` or `set_temperature` and the function
  cannot receive the value, a warning is logged once and the override is
  only recorded on the replay run.
* **Inputs are not re-derived.** Replay uses each step's captured input.
  Fixing step 1 does not change the messages that step 2 receives. This
  keeps the experiment to one variable at a time; to test a fix end to
  end, change the downstream input yourself with `walk()` (next section).

### Modes

| `mode` | Behaviour |
|---|---|
| `"live"` (default) | Re-executes every LLM step through `chat`. `chat` is required. |
| `"stepped"` | Same as `"live"` through `replay()`. For manual stepping use `walk()`. `chat` is required. |
| `"cached"` | Asks DuxxDB to play back the captured outputs without calling anything. Useful as a fixture in tests. |

Any other value raises `ValueError`.

## 4. Step through a run by hand

`walk()` yields one step at a time as `(run_id, invocation, record)`.
You decide what each step produces and pass it to `record(...)`. This is
how you test whether fixing one step fixes the final answer:

```python
from duxx_ai.debug import inject_output

fixed = {"city": "Berlin"}
for run_id, inv, record in replayer.walk(
    overrides=[inject_output(at_idx=1, output={"value": fixed})],
):
    messages = inv.input["messages"] if inv.kind == "llm_call" else None
    if messages and messages[0]["content"] == "SUMMARIZE":
        # Rebuild the downstream input from the corrected tool result.
        messages = [messages[0], {"role": "user", "content": f"city={fixed['city']}"}]
        record({"content": my_llm(messages)})
    elif messages:
        record({"content": my_llm(messages)})
    else:
        record(inv.output)      # tool step; already replaced by inject_output

for step in replayer.diff(run_id).steps:
    print(step.idx, step.differs, step.replayed_output)
```

```text
0 False {'content': 'CALL_TOOL lookup_city order_id=9910'}
1 True {'value': {'city': 'Berlin'}}
2 True {'content': 'Your order #9910 will ship to Berlin.'}
```

The replay run is completed automatically when the generator finishes.

## Using a prompt swap

`swap_prompt` only changes the `prompt_name` / `prompt_version` handed to
your chat function. To actually try another prompt version, accept those
arguments and replace the system message:

```python
import json

def chat_with_prompt(messages, prompt_name=None, prompt_version=None):
    if prompt_name and prompt_version is not None:
        raw = client.execute_command("PROMPT.GET", prompt_name, str(prompt_version))
        content = json.loads(raw)["content"]
        messages = [{"role": "system", "content": content}] + [
            m for m in messages if m["role"] != "system"
        ]
    return my_llm(messages)
```

## Try it without a server

`examples/trace_replay_demo.py` records a three-step run with a buggy
tool and replays it, using `FakeReplayClient` from
`tests/test_debug_replay.py`. Run it from a clone of the repository:

```bash
python examples/trace_replay_demo.py
```

The demo injects both the corrected tool output and the corrected final
reply, so its phase 3 shows what the diff looks like rather than proving
the fix; use `walk()` as above to re-run the downstream step for real.

## Related

* [Tracing and observability](tracing.md) for span-level traces
  (`Tracer`, `DuxxExporter`).
* [Self-improving loop](self-improving.md), which uses the same DuxxDB
  daemon for prompt versions.
* API reference: [Debug](../reference/debug.md).
