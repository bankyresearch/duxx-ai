# Reinforcement learning

`duxx_ai.rl` provides Gymnasium-style environments for LLM agents,
composable reward functions, helpers that run an agent through
episodes and collect trajectories, trainer loops, and `RLAgent`, which
ties these together around a Duxx AI `Agent`.

!!! warning "Experimental"
    `rl` is **Experimental** and has no automated tests. Read
    [What the trainers do and do not do](#what-the-trainers-do-and-do-not-do)
    before using it: no model weights are updated.

`duxx_ai.rl` has no package-level exports, so import from the
submodules (`duxx_ai.rl.core`, `duxx_ai.rl.environments`,
`duxx_ai.rl.training`, `duxx_ai.rl.agent`). The package docstring's
`from duxx_ai.rl import RLEnvironment` raises `ImportError`.

## Concepts

| Piece | Where | What it is |
|---|---|---|
| `RLEnvironment` | `rl.core` | Async environment: `reset() -> Observation`, `step(Action) -> StepResult`, `max_steps`. |
| `Observation`, `Action`, `StepResult`, `EnvState` | `rl.core` | Pydantic models. `Action.text` is what the agent said; `StepResult` has `observation`, `reward`, `done`, `truncated`, `info`. |
| `RewardFunction`, `RewardComposer` | `rl.core` | Optional reward that replaces the environment's own reward. |
| `rollout`, `batch_rollout` | `rl.core` | Run one or many episodes and return an `Episode` or a `TrajectoryBuffer`. |
| `GRPOTrainer`, `PPOTrainer`, `REINFORCETrainer`, `DPOTrainer`, `BestOfNTrainer` | `rl.training` | Collect episodes for several epochs and report statistics. |
| `RLAgent` | `rl.agent` | A Duxx AI `Agent` plus an environment, a trainer, an experience buffer and system-prompt rewriting. |

An agent here is any async function `agent_fn(observation_text) -> action_text`,
for example `Agent.run`.

## Run episodes

```python
import asyncio
import re

from duxx_ai.rl.core import batch_rollout, rollout
from duxx_ai.rl.environments import NumberGuessEnv


async def guesser(observation: str) -> str:
    """A rule-based stand-in for an LLM agent."""
    m = re.search(r"(\d+) is too (low|high)", observation)
    if not m:
        return "50"
    guess = int(m.group(1))
    return str(guess + 7 if m.group(2) == "low" else guess - 3)


async def main():
    episode = await rollout(guesser, NumberGuessEnv(max_number=100))
    print(episode.total_reward, episode.total_steps, episode.success)

    buffer = await batch_rollout(
        guesser,
        env_factory=lambda: NumberGuessEnv(max_number=100),
        n_episodes=20,
        max_concurrency=5,
    )
    print(buffer.stats())   # episodes, success_rate, reward_mean, steps_mean, ...

asyncio.run(main())
```

`rollout(agent_fn, env, reward_fn=None, max_steps=None, log_probs=False)`
resets the environment, then alternates agent and environment until
`done` or `max_steps`. The agent only sees the latest observation text,
so it must carry any memory itself. An episode counts as a success if a
step ended the episode with a positive reward. With `log_probs=True`,
`agent_fn` must return `(text, log_prob)`.

`batch_rollout` calls `env_factory()` for every episode. Always pass a
factory that creates a new environment (a class or a `lambda`), not a
shared instance, because episodes run concurrently.

`TrajectoryBuffer` offers `stats()`, `success_rate()`,
`best_episodes(n)`, `worst_episodes(n)`, `sample(batch_size)`,
`all_transitions()` and `to_training_data()` (a list of
`{"prompt", "completion", "reward", ...}` dicts you can filter and pass to
[fine-tuning](fine-tuning.md)).

## Built-in environments

| Name | Class | Task |
|---|---|---|
| `coding` | `CodingEnv(difficulty="easy")` | Write a Python function; it is run against a test. |
| `reasoning` | `ReasoningEnv(category="math")` | Answer reasoning or maths questions. |
| `number_guess` | `NumberGuessEnv(max_number=100)` | Guess a number with higher/lower hints (10 steps). |
| `blackjack` | `BlackjackEnv()` | Hit or stand. |
| `maze` | `MazeEnv(size=5)` | Navigate a text maze. |
| `qa` | `QAEnv()` | Questions with verifiable answers. |
| `tool_use` | `ToolUseEnv()` | Choose the right tool. |
| `conversation` | `ConversationEnv()` | Reach a conversational goal. |

`list_environments()` returns these, and `create_environment(name, **kwargs)`
builds one by name.

!!! danger "CodingEnv runs generated code"
    `CodingEnv` passes the agent's code to Python's `exec()` inside your
    process, with no sandbox. Run it only in a disposable container or
    VM.

### Write your own environment

```python
from duxx_ai.rl.core import Action, Observation, RLEnvironment, StepResult


class EchoEnv(RLEnvironment):
    """Reply with the word shown."""

    def __init__(self):
        super().__init__(name="echo", max_steps=3)

    async def reset(self, **kwargs) -> Observation:
        self.word = "duxx"
        return Observation(text=f"Reply with the word: {self.word}")

    async def step(self, action: Action) -> StepResult:
        ok = action.text.strip().lower() == self.word
        return StepResult(
            observation=Observation(text="ok" if ok else "wrong"),
            reward=1.0 if ok else -0.1,
            done=ok,
        )
```

## Rewards

If you pass `reward_fn` to `rollout`, `batch_rollout`, a trainer or
`RLAgent`, its value replaces the environment's reward for every step.

| Class | Value |
|---|---|
| `SuccessReward()` | 1.0 when the step ends the episode with a positive environment reward. |
| `CorrectnessReward()` | 1.0 when `result.info["correct"]` is true. |
| `CompletionReward()` | Between 0.5 and 1.0 when the episode finishes without truncation. |
| `StepPenalty(penalty=-0.01)` | A constant per step. |
| `LengthReward(target_length=100, scale=0.1)` | Higher when the action length is close to the target. |
| `FormatReward(expected_format="json")` | 1.0 for valid JSON; `"numbered_list"` scores the fraction of numbered lines. |
| `ToolUseReward(reward_per_tool=0.1)` | When `action.tool_name` is set. |
| `ConstantReward(value=0.0)` | A constant. |

Combine them with weights that sum to 1 (otherwise a warning is logged):

```python
from duxx_ai.rl.core import RewardComposer, StepPenalty, SuccessReward

reward = RewardComposer([(SuccessReward(), 0.9), (StepPenalty(-0.05), 0.1)])
```

To write one, subclass `RewardFunction`, set `name`, and implement
`compute(action, result, state) -> float`.

## What the trainers do and do not do

All trainers share `BaseTrainer.train()`: for each of `n_epochs` they
collect `n_episodes` with `batch_rollout`, record rewards, and call
`_update_policy(episodes)`. In every trainer `_update_policy` only
**computes numbers**:

* `GRPOTrainer` groups episodes by their first observation and
  normalises rewards within each group into advantages.
* `PPOTrainer` computes normalised advantages and a clipped-objective
  value with the probability ratio fixed at 1.0.
* `REINFORCETrainer` computes returns minus a mean baseline.
* `DPOTrainer` pairs the best and worst episode per group and computes
  a DPO-style loss from their reward difference.
* `BestOfNTrainer` records the best and worst rewards.

None of them computes gradients or changes a model. With a hosted LLM
behind `agent_fn` the policy is exactly the same after `train()` as
before. Use the trainers to measure an agent and collect trajectories,
not to train weights. To change model weights, export the good
trajectories (`TrajectoryBuffer.to_training_data()`) and use
[fine-tuning](fine-tuning.md) or an external RL library.

```python
from duxx_ai.rl.environments import NumberGuessEnv
from duxx_ai.rl.training import GRPOTrainer, TrainingConfig

trainer = GRPOTrainer(
    agent_fn=guesser,
    env=lambda: NumberGuessEnv(max_number=100),
    reward_fn=reward,               # the RewardComposer above
    config=TrainingConfig(n_episodes=16, n_epochs=2),
)
result = await trainer.train()   # inside an async function
print(result.to_dict())   # total_episodes, final_success_rate, best_reward, avg_reward_last_10, ...
```

`TrainingConfig` (in `rl.training`, not the fine-tuning one) has
`n_episodes=100`, `n_epochs=3`, `max_concurrency=5` and
`max_steps_per_episode=50` among others; the algorithm fields
(`learning_rate`, `gamma`, `clip_epsilon`, `group_size`, ...) are stored
but mostly unused. Trainers also accept `on_episode` and `on_update`
callbacks.

## RLAgent

`RLAgent` wraps a Duxx AI `Agent` (built from `llm_provider` and
`llm_model`, default `openai` / `gpt-4o-mini`) and an environment:

```python
from duxx_ai.rl.agent import RLAgent
from duxx_ai.rl.core import CorrectnessReward, RewardComposer, StepPenalty
from duxx_ai.rl.environments import ReasoningEnv

agent = RLAgent(
    name="math-solver",
    env=lambda: ReasoningEnv(category="math"),
    reward_fn=RewardComposer([(CorrectnessReward(), 0.9), (StepPenalty(), 0.1)]),
    trainer_type="grpo",   # grpo, ppo, reinforce, dpo, best_of_n
)

# inside an async function:
before = await agent.evaluate(n_episodes=20)
result = await agent.train(n_episodes=50, n_epochs=2)
new_prompt = await agent.self_improve()
answer = await agent.act("What is 17 * 23?")
```

* `act(observation)` resets the agent and runs it once.
* `act_best_of_n(observation, n=None)` runs it `n` times (default 4) and
  returns the reply that scores best under `reward_fn`, or the longest
  reply if there is no reward function.
* `train(...)` runs the selected trainer with `act` as the agent
  function. Every episode is added to an experience buffer.
* `self_improve()` is the only step that changes behaviour: once the
  buffer holds at least 10 episodes, it shows the LLM the best and worst
  actions and replaces the system prompt with the LLM's rewrite. During
  `train()` it is also scheduled every `self_improve_interval` (50)
  episodes.
* `evaluate(n_episodes=20)` and `get_stats()` report performance.

Every call costs LLM tokens. `RLAgent.act` uses one shared `Agent`
object while episodes run concurrently (up to 5), so conversation state
can mix between episodes. For `train()` you can lower this with
`RLAgentConfig(training_config=TrainingConfig(max_concurrency=1))`;
`evaluate()` always uses 5.

## Related

* [Evaluation](evaluation.md) for scoring agents on fixed test cases.
* [Self-improving loop](self-improving.md) for prompt improvement from
  production traffic.
* API reference: [RL](../reference/rl.md).
