# Agents and templates

`duxx_ai.templates` contains pre-configured agent templates
(`AgentTemplate` subclasses with a system prompt and tool list), and
`duxx_ai.agents` contains `QAAgent`, a test-case generation agent.

!!! warning "Experimental"
    `templates` and `agents.qa_agent` are **Experimental**. Templates are
    starting points; expect to adjust the system prompt and tools.

Guide: [Agent templates](../guides/templates.md).

::: duxx_ai.templates
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}
      members: [TEMPLATES]

::: duxx_ai.templates._base
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}
      filters: ["!^_", "!^create$"]

::: duxx_ai.templates._base.AgentTemplate.create
    options:
      heading_level: 3
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.email_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.call_center_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.marketing_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.investment_banker
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.portfolio_manager
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.deep_researcher
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.code_builder
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.security_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.devops_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.compliance_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.finance_manager
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.templates.virtual_cxo
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}

::: duxx_ai.agents.qa_agent
    options:
      show_root_full_path: true
      docstring_options: {warn_missing_types: false}
