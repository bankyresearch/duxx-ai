# Governance

`duxx_ai.governance` contains input/output guardrails, role-based
access control, and an append-only audit log.

!!! warning "Experimental"
    `governance` is **Experimental**. The guardrails are regular
    expressions and keyword lists, not ML classifiers. RBAC and the audit
    log are in-memory helpers that you call yourself; `Agent` only wires
    in the guardrail chain.

`duxx_ai.governance` has no package-level exports. Import from the
submodules, for example `from duxx_ai.governance.rbac import RBACManager`.
`Guardrail`, `GuardrailChain` and `AuditLog` are also re-exported from
`duxx_ai`.

Guide: [Governance](../guides/governance.md).

::: duxx_ai.governance.guardrails
    options:
      show_root_full_path: true

::: duxx_ai.governance.rbac
    options:
      show_root_full_path: true

::: duxx_ai.governance.audit
    options:
      show_root_full_path: true
