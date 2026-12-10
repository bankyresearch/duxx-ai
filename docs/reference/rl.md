# Reinforcement learning

`duxx_ai.rl` contains Gymnasium-style async environments, composable
reward functions, rollout helpers, trainer loops and `RLAgent`.

!!! warning "Experimental"
    `rl` is **Experimental**. The trainers collect episodes and compute
    loss statistics, but they do not update model weights. See the
    [guide](../guides/reinforcement-learning.md#what-the-trainers-do-and-do-not-do).

`duxx_ai.rl` has no package-level exports. Import from the submodules,
for example `from duxx_ai.rl.core import RLEnvironment`.

Guide: [Reinforcement learning](../guides/reinforcement-learning.md).

::: duxx_ai.rl.core
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}
      filters: ["!^_", "!^rollout$", "!^batch_rollout$"]

::: duxx_ai.rl.core.rollout
    options:
      heading_level: 3
      docstring_options: {warn_missing_types: false}

::: duxx_ai.rl.core.batch_rollout
    options:
      heading_level: 3
      docstring_options: {warn_missing_types: false}

::: duxx_ai.rl.environments
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.rl.training
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.rl.agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}
