# Self-improving loop

`duxx_ai.self_improving` wraps a chat function in an agent that scores
every reply, looks for clusters of similar failures, drafts a revised
prompt, sends a slice of live traffic to it, and then promotes or
retires it based on the measured pass rate. Prompts and scores are
stored in DuxxDB, so the loop survives restarts of the prompt registry
and the data can be inspected with any RESP client.

!!! warning "Beta"
    `self_improving` is **Beta**: it works and has tests
    (`tests/test_self_improving.py`), but the API may change before 1.0.

## Requirements

The loop does **not** run on the embedded `duxxdb` wheel. Every
component sends RESP commands through a client object that has an
`execute_command(*args)` method, which in practice means `redis-py`
connected to a running `duxx-server` daemon.

| You need | Why | How |
|---|---|---|
| A running `duxx-server` | Stores prompt versions and eval scores, and clusters failures | See the [DuxxDB documentation](https://duxxdb.readthedocs.io/en/latest/). The `PROMPT.*` and `EVAL.*` commands used here are present in every tagged DuxxDB release from v0.1.2 onward. |
| `redis` (redis-py) | The client the loop talks through | `pip install "duxx-ai[duxxdb-server]"` |
| A chat function | Produces the agent's replies (and, by default, judges them) | Any callable `(messages: list[dict]) -> str` |

The `[duxxdb]` extra (the embedded wheel) is not used by this module.
The embedded wheel has no `execute_command` method; prompts and evals
live on the server.

### Exactly which DuxxDB commands are used

| Command | Sent by | When |
|---|---|---|
| `PROMPT.GET name prod` / `PROMPT.GET name canary` | `PromptRouter.pick`, `ImprovementLoop` | Every turn, and every loop tick |
| `PROMPT.GET name <version>` | `ImprovementLoop` | Before drafting a candidate, to read the current prompt text |
| `PROMPT.PUT name content metadata_json` | `ImprovementLoop` | When a candidate is registered |
| `PROMPT.TAG name version canary` / `... prod` | `ImprovementLoop` | Registering a canary; promoting it |
| `PROMPT.UNTAG name canary` | `ImprovementLoop` | After promotion or retirement |
| `EVAL.START dataset version prompt prompt_version model scorer metadata_json` | `EvalRunRegistry` | The first time a process sees a prompt version |
| `EVAL.SCORE run_id row_id score output_text notes_json` | `TurnRecorder` | Every turn |
| `EVAL.SCORES run_id` | `ImprovementLoop` | Every tick, to compute pass rates and recover user inputs |
| `EVAL.CLUSTER_FAILURES run_id score_threshold sim_threshold max_clusters` | `ImprovementLoop` | Every tick while no canary is active |

The loop does not use the `TRACE.*` or `COST.*` commands. (The module
docstring and the project README mention them; the code does not send
them.)

## How a turn and a tick work

```mermaid
sequenceDiagram
    participant App
    participant Agent as SelfImprovingAgent
    participant DB as duxx-server
    App->>Agent: run(user_input)
    Agent->>DB: PROMPT.GET name prod / canary
    Agent->>Agent: chat(messages), scorer(input, reply)
    Agent->>DB: EVAL.SCORE run_id row_id score reply notes
    Agent-->>App: reply
    Note over Agent,DB: background tick (every tick_secs)
    Agent->>DB: EVAL.CLUSTER_FAILURES prod_run
    Agent->>Agent: candidate_generator.propose(...)
    Agent->>DB: PROMPT.PUT + PROMPT.TAG canary
    Agent->>DB: EVAL.SCORES prod_run / canary_run
    Agent->>DB: PROMPT.TAG prod (promote) or PROMPT.UNTAG canary (retire)
```

Each `run()` call:

1. Asks `PromptRouter` which version to use. It returns the `prod`
   version, or the `canary` version for a fraction
   (`canary_traffic_pct`) of requests. The split is a hash of
   `(seed, tenant, user_input)`, so the same input from the same tenant
   always lands on the same arm. If `user_input` is empty a random
   number is used instead.
2. Sends `[system prompt] + history + [user_input]` to your `chat`
   function.
3. Scores the reply with your `scorer` (a float in `[0, 1]`).
4. Writes the score with `EVAL.SCORE` and stores a `TurnResult` on
   `agent.last_turn`.

Each loop tick (`ImprovementLoop.cycle_once`):

* **No canary yet:** call `EVAL.CLUSTER_FAILURES` on the prod version's
  run. If there is a cluster, pass its largest group (with the original
  user inputs) to the candidate generator. If it proposes something,
  store it with `PROMPT.PUT` and tag it `canary`.
* **Canary active:** compute the pass rate of both versions from
  `EVAL.SCORES` (a row passes when its score is at least 0.5). Once both
  have enough samples, promote the canary if it beats prod by
  `promote_threshold`, retire it if it is worse by `retire_threshold`,
  otherwise wait.

## Set up the prompt once

A version tagged `prod` must exist before the first `run()`; otherwise
`run()` raises `RuntimeError`.

```python
import redis

# With redis-py 8 and a duxx-server older than 0.5.1, also pass protocol=2.
client = redis.Redis(host="localhost", port=6379, decode_responses=True)
# If the server was started with a token:
# client = redis.Redis(host="localhost", port=6379, password="<token>",
#                      decode_responses=True)

v1 = int(client.execute_command(
    "PROMPT.PUT", "refund_classifier",
    "You are a refund classifier. Reply REFUND or NOT_REFUND.",
))
client.execute_command("PROMPT.TAG", "refund_classifier", str(v1), "prod")
```

## Run the agent

```python
from duxx_ai.self_improving import LoopConfig, SelfImprovingAgent


def chat(messages: list[dict]) -> str:
    # Call any LLM here and return the assistant text.
    return my_llm_client.complete(messages)


def scorer(user_input: str, reply: str) -> float:
    # Your rubric. Deterministic scorers are cheaper than an LLM judge.
    return 1.0 if reply.strip() in {"REFUND", "NOT_REFUND"} else 0.0


agent = SelfImprovingAgent(
    client,
    prompt_name="refund_classifier",
    chat=chat,
    scorer=scorer,
    canary_traffic_pct=0.10,
    loop_config=LoopConfig(tick_secs=60.0),
)

reply = agent.run("I want a refund for order #9910", idempotency_key="msg-123")
print(reply, agent.last_turn.score, agent.last_turn.prompt_tag)

# On shutdown
agent.stop()
```

`SelfImprovingAgent` is also a context manager; leaving the `with` block
calls `stop()`.

### Constructor parameters

| Parameter | Default | Meaning |
|---|---|---|
| `client` | required | Object with `execute_command`, normally `redis.Redis` connected to `duxx-server`. |
| `prompt_name` | required | The prompt under improvement. |
| `chat` | required | `(messages) -> str`. OpenAI-style `{"role", "content"}` dicts. |
| `scorer` | `LlmJudgeScorer(chat)` | `(user_input, reply) -> float`. The default judge makes a second LLM call per turn. |
| `candidate_generator` | `LlmCandidateGenerator(chat)` | Proposes a rewritten prompt from a failure cluster. |
| `canary_traffic_pct` | `0.10` | Fraction of traffic sent to the canary. `0.0` disables canaries. Must be in `[0, 1]`. |
| `loop_config` | `LoopConfig()` | Loop tunables (below). |
| `autostart` | `True` | Start the background thread in the constructor. Pass `False` and call `cycle_once()` yourself (from tests or a cron job). |

### `run()` parameters

| Parameter | Default | Meaning |
|---|---|---|
| `user_input` | required | The user's message. |
| `tenant` | `"default"` | Part of the traffic-split hash. |
| `history` | `None` | Earlier messages, inserted between the system prompt and `user_input`. |
| `idempotency_key` | `None` | Your request or message id. Retries with the same key overwrite the same score row instead of adding a new one. Without a key every call adds a row. |

If `chat` raises, a score of 0 is recorded and the exception is
re-raised. If `scorer` raises, a score of 0 is recorded and a warning
is logged.

### `LoopConfig`

| Field | Default | Meaning |
|---|---|---|
| `tick_secs` | `60.0` | Seconds between background cycles. |
| `min_canary_samples` | `20` | Canary rows needed before a decision. |
| `min_prod_samples` | `20` | Prod rows needed before a decision. |
| `promote_threshold` | `0.03` | Promote when canary pass rate ≥ prod pass rate + this. |
| `retire_threshold` | `0.05` | Retire when canary pass rate ≤ prod pass rate − this. |
| `score_threshold` | `0.5` | Passed to `EVAL.CLUSTER_FAILURES`: rows below this are failures. |
| `sim_threshold` | `0.8` | Passed to `EVAL.CLUSTER_FAILURES`: similarity needed to join a cluster. |
| `max_clusters` | `5` | Passed to `EVAL.CLUSTER_FAILURES`. Only the first (largest) cluster is used. |

!!! warning "Failure clustering on duxx-server 0.5.0 and earlier"
    Up to duxx-server 0.5.0, `EVAL.CLUSTER_FAILURES` compared `sim_threshold`
    with the cosine distance instead of the similarity. With the default 0.8
    it grouped unrelated failures and kept near-identical ones apart, so the
    candidate prompt was drafted from a mixed bag of failures. DuxxDB 0.5.1
    fixes this; no change is needed on the Duxx AI side.

The pass rate used for promotion counts rows with score ≥ 0.5. That
cut-off is fixed in the code and does not follow `score_threshold`.

## Candidate generators

| Class | Behaviour |
|---|---|
| `LlmCandidateGenerator(chat, *, system_prompt=..., max_examples=6, min_cluster_size=2)` | Shows your `chat` model the current prompt and up to `max_examples` failures (user input and reply) and asks for a rewrite between `<<<` and `>>>`. Returns `None` if the model answers `UNCHANGED`, the reply cannot be parsed, the rewrite is identical, or the cluster is smaller than `min_cluster_size`. |
| `StaticAppendGenerator(addendum, *, min_cluster_size=2, rationale=...)` | Appends a fixed text block to the prompt. Useful for tests, demos and as a baseline. |

To write your own, implement the `CandidateGenerator` protocol: a
`propose(*, prompt_name, current_content, current_version, failures)`
method that returns a `CandidateProposal` or `None`. Each
`FailureSample` has `row_id`, `score`, `output_text` and `input_text`.

## Lower-level pieces

`SelfImprovingAgent` is a thin composition. You can use the parts on
their own:

* `PromptRouter(client, prompt_name, *, canary_traffic_pct=0.10, seed=0)`:
  `pick(tenant=..., query=...)` returns a `PromptChoice(name, version, tag, content)`.
* `EvalRunRegistry(client, *, dataset_name="self_improving.live", dataset_version=1, scorer_name="self_improving.scorer", model_label="agent")`:
  `run_id_for(prompt_name, version)` opens (once) and caches an eval run.
* `TurnRecorder(client, registry, *, drop_on_error=True, input_text_note_cap=4096)`:
  `record(...)` writes one `EVAL.SCORE` row. The user input is stored in
  the row's notes (truncated to `input_text_note_cap` characters) so the
  candidate generator can see what users asked.
* `LlmJudgeScorer(chat, *, system_prompt=...)`: asks the model for `0`,
  `1` or `2` and maps it to `0.0`, `0.5` or `1.0`. Anything else scores
  `0.0`.
* `ImprovementLoop(client, *, prompt_name, eval_runs, candidate_generator, config=None)`:
  the background thread. `start()`, `stop()`, `trigger()` (wake now),
  `cycle_once()`, and a `stats` dict with `ticks`,
  `candidates_proposed`, `promotions`, `retirements`, `errors`.

## Operational notes

* **Eval runs are per process.** `EvalRunRegistry` keeps its
  `(prompt, version) -> run_id` map in memory and opens a new run with
  `EVAL.START` the first time a process sees a version. Several worker
  processes therefore write to separate runs, and each process's loop
  only sees the scores its own process recorded. A restart starts
  counting samples from zero. If you run many workers, consider running
  the loop (`autostart=True`) in only one of them, or accept that each
  worker decides independently.
* **Pass rates cover the whole run**, not a sliding window.
* **Cost.** With the default scorer and generator every turn makes two
  LLM calls (reply and judgement), and each proposal makes one more.
* **Safety.** Promotion is automatic. Review candidates in the prompt
  registry (`PROMPT.LIST`, `PROMPT.DIFF` in DuxxDB) if you need a human
  gate, or set `canary_traffic_pct=0.0` to stop routing traffic to
  canaries.

## Try it without a server

`examples/self_improving_demo.py` runs the whole loop in about a second
with no LLM and no daemon:

```bash
python examples/self_improving_demo.py
```

It uses `FakeDuxxClient` from `tests/test_self_improving.py` (run it
from a clone of the repository), a rule-based "LLM", and
`StaticAppendGenerator`. On our run it reported a pass rate of 63.3%
before the loop, 76.7% during the canary phase and 100% after
promotion. Treat this as a demonstration of the control flow, not as a
quality result: the test double returns a failure cluster that the demo
queues by hand instead of clustering semantically, and the fake model
is written to respond to the exact sentence the static generator
appends.

## Related

* [DuxxDB eval](https://duxxdb.readthedocs.io/en/latest/primitives/eval/)
  and the rest of the [DuxxDB documentation](https://duxxdb.readthedocs.io/en/latest/)
  for the server side (prompt registry, eval runs, failure clustering).
* [Evaluation](evaluation.md) for offline, in-process evaluation.
* [Trace replay debugger](debug-replay.md) to inspect individual runs.
* API reference: [Self-improving](../reference/self-improving.md).
