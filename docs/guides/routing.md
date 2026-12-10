# Model routing

`AdaptiveRouter` picks a model for each request: cheap models for simple
prompts, stronger models for complex ones, and the cheapest model once a
budget is spent. This guide shows how to define tiers, how the routing
decision is made, and what the budget does.

!!! warning "Beta"
    `router` is Beta: it works and has 7 tests, but the API may change
    before 1.0.

## Define tiers and route

```python
from duxx_ai import AdaptiveRouter
from duxx_ai.core.llm import LLMConfig
from duxx_ai.router.adaptive import ModelTier

router = AdaptiveRouter(
    tiers=[
        ModelTier(name="small", config=LLMConfig(provider="openai", model="gpt-4o-mini"),
                  cost_per_1k_input=0.00015, max_complexity=0.4),
        ModelTier(name="large", config=LLMConfig(provider="anthropic", model="claude-sonnet-4-5"),
                  cost_per_1k_input=0.003, max_complexity=1.0, capabilities=["tool_use"]),
    ],
    budget_limit=5.0,
)

decision = router.route("List the colours of the rainbow.")
print(decision.selected_tier, decision.complexity_score, decision.reason)
```

Output for two prompts (verified):

```text
small  0.25 Complexity 0.25 routed to small
large  0.80 Complexity 0.80 routed to large
```

The second prompt was "Analyze and compare the trade-off between two database
designs, then explain why one wins."

`route()` is synchronous and only decides. To decide **and** call the model,
use `complete()`:

```python
response, decision = await router.complete("Summarise this paragraph: ...")
print(decision.selected_tier, response.content)
```

`complete()` creates a provider for the chosen tier, sends the text as a user
message (appended to the `conversation` you pass, if any) and updates
`router.stats`. It does not pass tools.

## `ModelTier` fields

| Field | Default | Used for |
|---|---|---|
| `name` | required | Tier id in decisions and stats. |
| `config` | required | `LLMConfig` for this tier. |
| `cost_per_1k_input` | `0.0` | Ordering by price, budget accounting, `estimated_cost`. |
| `cost_per_1k_output` | `0.0` | Stored only; not used in calculations. |
| `max_complexity` | `1.0` | Highest complexity score this tier should handle. |
| `avg_latency_ms` | `0.0` | Used when `prefer_speed=True`. |
| `capabilities` | `[]` | Matched against `required_capabilities`. |

`AdaptiveRouter(tiers=None, budget_limit=None, prefer_speed=False)`. Add more
tiers later with `router.add_tier(tier)`.

## How a tier is chosen

1. **Score complexity** with `ComplexityEstimator.estimate(text, conversation)`,
   a keyword heuristic, clamped to 0 to 1:
    - start at 0.3;
    - plus 0.08 per "complex" keyword (`analyze`, `compare`, `design`,
      `debug`, `trade-off`, `strategy`, ...), minus 0.05 per "simple" keyword
      (`list`, `format`, `summarize`, `translate`, ...);
    - plus 0.08 over 100 words, 0.15 over 200 words;
    - plus 0.1 if the conversation has more than 6 messages;
    - plus 0.1 if the text mentions `code`, `function`, `api`, `database` or
      `query`.
2. **Filter by capabilities**: with `required_capabilities=["tool_use"]`, only
   tiers listing every capability remain. If none remain, all tiers are
   considered.
3. **Budget check**: if `stats.total_cost >= budget_limit`, the cheapest tier
   by `cost_per_1k_input` is chosen with the reason
   `"Budget limit reached, using cheapest tier"`.
4. **Match complexity**: the tier with the lowest `max_complexity` that is at
   least the score wins; if none is high enough, the highest tier.
5. **Speed preference**: with `prefer_speed=True`, the tier with the lowest
   `avg_latency_ms` among those whose `max_complexity` is at least 80% of the
   score is chosen instead.

The estimator is a heuristic, not a model. Check its scores on your own
prompts with `router.estimator.estimate(text)` and tune `max_complexity`
accordingly, or subclass `ComplexityEstimator` and assign it to
`router.estimator`.

## Budget and statistics

`router.stats` (`RoutingStats`) is updated by `complete()` only:

| Field | Meaning |
|---|---|
| `total_requests` | Calls made through `complete()`. |
| `requests_per_tier` | Count per tier. |
| `total_cost`, `cost_per_tier` | `total_tokens / 1000 * cost_per_1k_input`. Output tokens are priced at the input rate. |
| `avg_latency_per_tier` | Running average in milliseconds. |

`budget_limit` is a soft cap in the same units as your `cost_per_1k_input`
values (USD if you enter USD prices). It never blocks a call: once reached,
requests are routed to the cheapest tier. Stats live in memory and reset
when the router is recreated.

`RoutingDecision.estimated_cost` is a rough pre-call estimate based on word
count (`cost_per_1k_input * words / 750`).

## Use a routed model in an agent

The router is not built into `Agent`. To route per request, pick the tier
first and build the agent with that tier's config:

```python
from duxx_ai import Agent, AgentConfig

decision = router.route(user_text)
tier = router.tiers[decision.selected_tier]
agent = Agent(AgentConfig(name="routed", llm=tier.config), tools=tools)
answer = await agent.run(user_text)
```

Costs incurred this way are not added to `router.stats`.

## See also

- [LLM providers](../concepts/llm-providers.md)
- See the API reference: [Router](../reference/router.md)
