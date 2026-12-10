# Router

`duxx_ai.router` contains `AdaptiveRouter`, which picks a model per
request based on estimated complexity and enforces a budget cap.

!!! warning "Beta"
    `router` is **Beta**: it works and has tests, but the API may change
    before 1.0.

Guide: [Model routing](../guides/routing.md).

::: duxx_ai.router.adaptive
    options:
      show_root_full_path: true
