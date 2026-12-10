# Memory

`duxx_ai.memory` provides `MemoryManager` with five memory tiers
(working, episodic, semantic, procedural, shared) and the pluggable
storage backends it can run on.

!!! success "Stable with DuxxBackend"
    `memory` is **Stable** when used with the DuxxDB backends and
    **experimental** with the default in-process backend (see the
    [module status table](../concepts/module-status.md)).

`DuxxBackend` needs the `[duxxdb]` extra and `DuxxServerBackend` needs
the `[duxxdb-server]` extra (`redis`). Both are imported lazily, so
`import duxx_ai.memory` works without either.

Guides: [Memory tiers](../guides/memory.md), [Using DuxxDB](../guides/duxxdb.md).

::: duxx_ai.memory.manager
    options:
      show_root_full_path: true

::: duxx_ai.memory.storage.backend
    options:
      show_root_full_path: true

::: duxx_ai.memory.storage.in_process
    options:
      show_root_full_path: true

::: duxx_ai.memory.storage.duxx_local
    options:
      show_root_full_path: true

::: duxx_ai.memory.storage.duxx_server
    options:
      show_root_full_path: true
