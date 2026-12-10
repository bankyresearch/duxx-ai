# Self-improving

`duxx_ai.self_improving` implements the closed prompt-improvement loop:
score every turn, cluster failures, draft a candidate prompt, canary it,
and promote or retire it.

!!! warning "Beta"
    `self_improving` is **Beta**. Every class here talks to a running
    `duxx-server` daemon through a `redis.Redis` client (`PROMPT.*` and
    `EVAL.*` commands). It does not work with the embedded `duxxdb`
    wheel. See the [guide](../guides/self-improving.md) for setup.

The docstrings in this package use NumPy style.

Guide: [Self-improving loop](../guides/self-improving.md).

::: duxx_ai.self_improving
    options:
      show_root_full_path: true
      docstring_style: numpy
      members: [SelfImprovingAgent]

::: duxx_ai.self_improving.router
    options:
      show_root_full_path: true
      docstring_style: numpy

::: duxx_ai.self_improving.scorer
    options:
      show_root_full_path: true
      docstring_style: numpy

::: duxx_ai.self_improving.candidate
    options:
      show_root_full_path: true
      docstring_style: numpy

::: duxx_ai.self_improving.loop
    options:
      show_root_full_path: true
      docstring_style: numpy
