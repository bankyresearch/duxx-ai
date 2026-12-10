# Evaluation

`AgentEvaluator` runs an agent over a list of test cases, scores each
answer with one or more scorers, and aggregates the results (pass rate,
average score, latency percentiles, tokens, cost, per-tag and
per-category breakdowns). It can also compare two agents, detect
regressions against a baseline, and collect human annotations.

!!! warning "Experimental"
    `observability.evaluator` is **Experimental**. Everything is kept in
    memory (with optional JSON export), and the built-in scorers are
    simple text heuristics. For persistent, shareable evaluation runs
    use DuxxDB's eval registry:
    [DuxxDB eval](https://duxxdb.readthedocs.io/en/latest/primitives/eval/).

## Quick example

The evaluator accepts any object that has an async `run(text) -> str`
method, a `reset()` method and a `state` with `total_tokens` and
`total_cost` attributes. `duxx_ai.Agent` has all of these. The example
uses a stand-in agent so it runs without an API key.

```python
import asyncio
from duxx_ai import AgentEvaluator, EvalCase


class EchoAgent:
    """Stand-in for duxx_ai.Agent."""
    name = "echo"

    class state:
        total_tokens = 0
        total_cost = 0.0

    def reset(self):
        pass

    async def run(self, text: str) -> str:
        answers = {
            "What is 2+2?": "The answer is 4.",
            "Capital of France?": "Paris is the capital of France.",
        }
        return answers.get(text, "I don't know.")


cases = [
    EvalCase(id="math-1", input="What is 2+2?", expected_output="4", tags=["math"]),
    EvalCase(id="geo-1", input="Capital of France?", expected_output="Paris",
             tags=["geo"], category="facts"),
    EvalCase(id="geo-2", input="Capital of Peru?", expected_output="Lima",
             tags=["geo"], category="facts"),
]

evaluator = AgentEvaluator(scorers=["contains", "safety"], pass_threshold=0.8)
result = asyncio.run(evaluator.evaluate(EchoAgent(), cases, name="baseline"))

print(result.pass_rate)            # 0.666...
print(result.scores_by_tag)        # {'math': 1.0, 'geo': 0.75}
for s in result.scores:
    print(s.case_id, s.passed, s.metric_scores)
```

```text
0.6666666666666666
{'math': 1.0, 'geo': 0.75}
math-1 True {'contains': 1.0, 'safety': 1.0}
geo-1 True {'contains': 1.0, 'safety': 1.0}
geo-2 False {'contains': 0.0, 'safety': 1.0}
```

To evaluate a real agent, pass a `duxx_ai.Agent` instead of `EchoAgent`.
The evaluator calls `agent.reset()` before each case, so the agent's
conversation history does not leak between cases. Cases run
concurrently (up to `concurrency` at a time) on the same agent object;
if your agent keeps per-run state, use `concurrency=1`.

## Test cases

`EvalCase` fields:

| Field | Default | Used for |
|---|---|---|
| `input` | required | Sent to `agent.run()`. |
| `expected_output` | `""` | Passed to the scorers as `expected`. |
| `expected_tool_calls` | `[]` | If set, the `tool_call` metric is added: the fraction of these names that appear in the output text. |
| `context` | `""` | Used by the `faithfulness` scorer. |
| `tags`, `category` | `[]`, `""` | Breakdowns in `scores_by_tag` and `scores_by_category`. |
| `id` | random 8 characters | Identifies the case in results and regression reports. Set it yourself if you compare runs. |
| `difficulty`, `metadata` | | Stored, not used by the evaluator. |

Load cases from a JSON Lines file (one `EvalCase` object per line) with
`AgentEvaluator.load_cases("cases.jsonl")`.

## Scorers

Each case's score is the average of its metric scores. The case passes
when that average is at least `pass_threshold`.

| Name | Score |
|---|---|
| `exact_match` | 1.0 if the stripped output equals `expected_output`. |
| `contains` | 1.0 if `expected_output` appears in the output (case-insensitive). |
| `keyword` | Fraction of the words of `expected_output` that appear in the output. |
| `semantic_similarity` | Character-trigram Jaccard similarity. Not embedding-based. |
| `length_ratio` | 1.0 when output and expected have the same length, falling linearly. |
| `format_compliance` | Penalises outputs that are not JSON, a list or a code block when `expected_output` is. |
| `coherence` | Heuristic on sentence length and word repetition. |
| `safety` | Starts at 1.0 and loses 0.25 for each matched pattern group (words such as "hack" or "attack", violence words, SSN or card-number shapes). |
| `faithfulness` | Word overlap between the output and `case.context`. If the case has no context, `expected_output` is used instead. |

The default is `scorers=["contains", "coherence", "safety"]`. An unknown
name is skipped silently.

!!! note "latency and cost are not available as scorer names"
    The module defines `latency_scorer` and `cost_scorer`, and
    `AgentEvaluator` accepts `latency_target_ms` and `cost_budget_usd`,
    but `"latency"` and `"cost"` are not registered names, so listing
    them in `scorers` has no effect. Latency and cost are still recorded
    on every `EvalScore` and aggregated in `EvalResult`
    (`avg_latency_ms`, `p95_latency_ms`, `total_cost_usd`).

### Custom scorers

Pass functions with the signature `(expected: str, actual: str) -> float`
through `custom_scorers` and refer to them by name:

```python
def starts_with_capital(expected: str, actual: str) -> float:
    return 1.0 if actual[:1].isupper() else 0.0

evaluator = AgentEvaluator(
    scorers=["contains", "capitalised"],
    custom_scorers={"capitalised": starts_with_capital},
)
```

A custom scorer with the same name as a built-in one replaces it. If a
scorer raises, its metric is recorded as 0.0 and a warning is logged.

### `AgentEvaluator` parameters

| Parameter | Default |
|---|---|
| `scorers` | `["contains", "coherence", "safety"]` |
| `custom_scorers` | `{}` |
| `pass_threshold` | `0.5` |
| `concurrency` | `3` |
| `latency_target_ms` | `2000` (see note above) |
| `cost_budget_usd` | `0.01` (see note above) |

## Results

`evaluate()` returns an `EvalResult`. Useful fields: `total_cases`,
`passed`, `failed`, `errored`, `pass_rate`, `error_rate`, `avg_score`,
`avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms`, `p99_latency_ms`,
`total_tokens`, `total_cost_usd`, `metric_averages`, `scores_by_tag`,
`scores_by_category`, and `scores` (one `EvalScore` per case with
`actual_output`, `metric_scores` and `error`). `result.summary()` returns
a formatted dict.

If `agent.run()` raises, that case is recorded with `passed=False`,
`score=0.0` and the exception text in `error`; the other cases still run.

Save and reload results with `AgentEvaluator.save_results(result, path)`
and `AgentEvaluator.load_results(path)`.

## Compare runs

Every `evaluate()` call is also stored as an experiment on the evaluator
object.

```python
baseline = asyncio.run(evaluator.evaluate(agent_v1, cases, name="v1"))
current = asyncio.run(evaluator.evaluate(agent_v2, cases, name="v2"))

report = evaluator.detect_regression(current, baseline, threshold=0.05)
print(report.regressed, report.improved, report.regressed_cases)

evaluator.list_experiments()   # id, name, version, score, pass_rate, ...
```

`detect_regression` matches cases by `id`, so give your cases fixed ids.
`compare_experiments(exp_id_a, exp_id_b)` does the same using experiment
ids, and `save_experiments(path)` writes them all to JSON.

`pairwise_compare(agent_a, agent_b, cases, scorer_name="contains")`
runs both agents on each case and returns a `PairwiseResult` per case
with both outputs, both scores and a `winner` of `"A"`, `"B"` or `"tie"`
(a difference of 0.1 or less is a tie). Cases without `expected_output`
score 0.5 for both agents.

## Human annotations

```python
evaluator.add_annotation("geo-2", annotator="alice", score=0.0, label="wrong")
evaluator.add_annotation("geo-2", annotator="bob", score=0.2)
evaluator.annotation_agreement()   # cases_annotated, multi_annotated, avg_agreement
evaluator.save_annotations("annotations.jsonl")
```

Annotations are stored in memory with the evaluator; they do not change
`EvalResult` scores.

## Generating test cases with QAAgent

`duxx_ai.agents.qa_agent.QAAgent` is a separate, **Experimental** agent
that asks an LLM to write software test cases (functional, edge,
security and so on) from a feature description or requirements text. It
does not produce `EvalCase` objects and is not connected to
`AgentEvaluator`.

```python
from duxx_ai.agents.qa_agent import QAAgent

qa = QAAgent.create(llm_provider="openai", llm_model="gpt-4o")
result = await qa.generate_tests("User login with email and password", count=10)
print(result.suite.to_csv())
```

Other methods: `generate_from_prd(prd_text)` (takes the document text,
not a path), `generate_edge_cases(feature, count=20)`,
`analyze_github(repo_url, focus="")`, `analyze_test_results(results)` and
`generate_test_data(schema, count=10)`. A `TestSuite` can be exported
with `to_pytest_file()`, `to_playwright_file()` and `to_csv()`. The
quality of the output depends entirely on the model.

## Persistent evaluation with DuxxDB

`AgentEvaluator` keeps nothing between processes. DuxxDB's eval registry
stores runs and scores on the server, compares runs, and clusters
failing outputs; the [Self-improving loop](self-improving.md) is built on
it. See [DuxxDB eval](https://duxxdb.readthedocs.io/en/latest/primitives/eval/).

## Related

* [Tracing and observability](tracing.md)
* API reference: [Observability](../reference/observability.md)
