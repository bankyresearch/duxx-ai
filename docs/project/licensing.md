# Licensing

## Duxx AI is Apache 2.0

The `duxx-ai` package and everything in the
[repository](https://github.com/bankyresearch/duxx-ai) are licensed
under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The full text is in the `LICENSE` file at the root of the repository.

In short, Apache 2.0 lets you use, modify and distribute the code,
including in commercial and closed-source products, provided that you:

* include a copy of the license with any distribution;
* keep existing copyright, patent, trademark and attribution notices;
* state in modified files that you changed them;
* include any `NOTICE` file contents if one is provided.

The license also grants a patent licence from contributors and ends that
licence for anyone who starts patent litigation over the work. It does
not grant rights to use the project's trade names or trademarks. This
summary is not legal advice; the license text is what applies.

There is no separate "open core" licence tier: the same Apache 2.0
license covers every module in the repository, whether it is marked
Stable, Beta or Experimental.

## DuxxDB

[DuxxDB](https://duxxdb.readthedocs.io/en/latest/), the storage engine
used by the memory backend, the self-improving loop and the replay
debugger, is a separate project, also licensed under Apache 2.0.

## Third-party dependencies

Installing Duxx AI installs its dependencies (for example `pydantic`,
`httpx`, `click`, `rich`), each under its own license. Optional extras
and the client libraries used by integrations (vector store clients,
`torch`, `transformers`, cloud SDKs and so on) have their own licenses
too, as do the hosted services and model weights you connect to. Check
those terms before you deploy, especially for model weights used with
[fine-tuning](../guides/fine-tuning.md).

## What is not in this repository

Some capabilities described in older Duxx material are **not** part of
the open-source package. According to the README, they are delivered
only through **dxVerb**, a commercial managed platform built on the Duxx
Stack:

| Capability | What the open-source package has instead |
|---|---|
| Managed cloud fine-tuning | Local LoRA training with `duxx_ai.finetune` on your own hardware. |
| Model storage and serving | `FineTunePipeline.export()` writes the adapter to a local directory; serving is up to you. |
| Credentials manager | None. Pass keys as arguments or environment variables. The n8n importer tries to import `duxx_ai.credentials`, which does not exist in the package, so it reports each credentialed node as needing manual configuration. |
| Hosted Studio | None. `duxx-ai studio` only prints a waitlist link. |
| Multi-tenant governance | `governance` provides guardrails, in-process RBAC and an audit log; there is no tenant management layer. Some DuxxDB-backed features accept a `tenant` value. |
| Productised vertical agent fleet | The pre-configured agents in `duxx_ai.templates`. |

The repository's `docs/ENTERPRISE_CAPABILITIES.md`,
`docs/COMPARISON.md` and `docs/UNIQUENESS_AND_BENEFITS.md` are
positioning documents. They mention reference projects in
`examples/enterprise/` that are no longer in the repository, and some
features they list are planned DuxxDB server features rather than
features of this package. These documentation pages describe what the
code on `main` does.

For dxVerb access, the README asks you to contact the maintainers.

## Contributions

Contributions are accepted under Apache 2.0 (section 5 of the license).
See [Contributing](contributing.md).
