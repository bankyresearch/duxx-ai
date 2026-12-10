# Agent templates

Templates are pre-configured agents for common business roles: a system
prompt, a set of tools and a guardrail chain. Use them as starting points,
then adjust the prompt and tools for your case.

!!! warning "Experimental"
    `templates` is Experimental. The templates construct correctly, but
    several of their tools return placeholder data, and the model setting you
    pass is currently ignored (see [Known issue](#known-issue-llm_config-is-ignored)).

## List the templates

```bash
duxx-ai templates list
duxx-ai templates info deep_researcher
```

Or in Python:

```python
from duxx_ai.templates import TEMPLATES

for name, cls in TEMPLATES.items():
    print(name, cls.info()["category"])
```

## Available templates

Tools and guardrails below were read from agents built with
`cls.create()` on this branch.

| Name | Class | Category | Tools | Guardrails |
|---|---|---|---|---|
| `email_agent` | `EmailAgent` | Communication | `calculator`, `read_inbox`, `send_email`, `reply_email`, `search_email` | PII (emails allowed), prompt injection |
| `call_center_agent` | `CallCenterAgent` | Customer Service | `read_file`, `web_request`, `json_query` | PII, prompt injection, topic |
| `marketing_agent` | `MarketingAgent` | Marketing | `web_request`, `calculator`, `python_exec` | prompt injection |
| `investment_banker` | `InvestmentBankerAgent` | Finance | `calculator`, `python_exec`, `web_request`, `stock_price`, `financial_ratios`, `market_analysis`, `portfolio_metrics`, `currency_convert` | PII, prompt injection |
| `portfolio_manager` | `PortfolioManagerAgent` | Finance | same as `investment_banker` | PII, prompt injection |
| `finance_manager` | `FinanceManagerAgent` | Finance | same as `investment_banker` | PII, prompt injection |
| `deep_researcher` | `DeepResearcherAgent` | Research | `web_request`, `python_exec`, `read_file`, `write_file`, `json_query`, `calculator` | prompt injection, token budget (200,000) |
| `code_builder` | `CodeBuilderAgent` | Engineering | `python_exec`, `bash_exec`, `read_file`, `write_file`, `list_files`, `web_request` | prompt injection, content filter |
| `security_agent` | `SecurityAgent` | Security | `read_file`, `web_request`, `python_exec`, `scan_vulnerabilities`, `check_ssl`, `analyze_log`, `check_compliance` | PII, prompt injection |
| `devops_agent` | `DevOpsAgent` | Operations | `bash_exec`, `web_request`, `read_file`, `list_files`, `deploy_service`, `rollback`, `check_status`, `get_logs`, `scale_service` | prompt injection |
| `compliance_agent` | `ComplianceAgent` | Governance | `read_file`, `web_request`, `json_query` | PII, prompt injection |
| `virtual_cfo` | `VirtualCFO` | Executive | `calculator`, `python_exec`, `web_request` | PII, prompt injection, token budget |
| `virtual_cmo` | `VirtualCMO` | Executive | `calculator`, `python_exec`, `web_request` | PII, prompt injection, token budget |
| `virtual_chro` | `VirtualCHRO` | Executive | `calculator`, `python_exec`, `web_request` | PII, prompt injection, token budget |

The email and devops domain tools (`send_email`, `deploy_service`, ...) are
placeholders that return canned text; see [Tools](tools.md). Several
templates include `python_exec` or `bash_exec`, which run code on your
machine; read [Security](../operations/security.md) before using them.

## Create an agent from a template

```python
from duxx_ai.templates import DeepResearcherAgent

agent = DeepResearcherAgent.create()
result = await agent.run("Compile a short report on solid-state batteries.")
```

`create(llm_config=None, tools=None, guardrails=None, **kwargs)`:

- `tools`: extra `Tool` objects added to the template's tools.
- `guardrails`: a `GuardrailChain` that replaces the template's chain.
- `**kwargs`: passed to `AgentConfig` (for example `max_iterations=5`).
- `llm_config`: see the known issue below.

`create()` returns an ordinary [`Agent`](agents.md), so everything on that
page applies.

## Known issue: `llm_config` is ignored

Every template passes your `LLMConfig` to `AgentConfig` as `llm_config=`,
but the field is called `llm`, so the value is silently dropped and the agent
always uses the default model (`openai` / `gpt-4o`). The same applies to
`duxx-ai templates run --provider/--model`.

Until this is fixed, set the model after creating the agent:

```python
from duxx_ai.core.llm import LLMConfig, create_provider
from duxx_ai.templates import SecurityAgent

agent = SecurityAgent.create()
agent.config.llm = LLMConfig(provider="anthropic", model="claude-sonnet-4-5")
agent.provider = create_provider(agent.config.llm)
```

## Customise a template

Change the prompt or tools on the created agent:

```python
agent = DeepResearcherAgent.create(max_iterations=6)
agent.config.system_prompt += "\nAlways answer in British English."
agent.tools.pop("python_exec", None)          # remove a tool you do not want
agent.register_tool(my_search_tool)           # add your own
```

Or write your own template class:

```python
from duxx_ai.core.agent import AgentConfig
from duxx_ai.governance.guardrails import GuardrailChain, PromptInjectionGuardrail
from duxx_ai.templates import AgentTemplate
from duxx_ai.tools.builtin import get_builtin_tools


class TriageAgent(AgentTemplate):
    name = "triage"
    description = "Routes support tickets"
    category = "Customer Service"
    default_tools = ["json_query"]

    @classmethod
    def _build_config(cls, llm_config=None, **kwargs):
        config = AgentConfig(name=cls.name, system_prompt="You triage support tickets.", **kwargs)
        if llm_config is not None:
            config.llm = llm_config
        return config

    @classmethod
    def _build_tools(cls, extra_tools=None):
        return get_builtin_tools(cls.default_tools) + list(extra_tools or [])

    @classmethod
    def _build_guardrails(cls):
        return GuardrailChain([PromptInjectionGuardrail()])


agent = TriageAgent.create()
```

Subclasses must implement `_build_config` and `_build_tools`;
`_build_guardrails` defaults to an empty chain. Adding your class to
`duxx_ai.templates.TEMPLATES` makes it visible to the CLI in the same process
only.

## QA agent

`duxx_ai.agents.qa_agent` contains an Experimental QA test-case generation
agent. It is not part of `TEMPLATES`. See the
[API reference](../reference/templates.md).

## See also

- [Command-line interface](cli.md) for `templates list/info/run`
- [Governance](governance.md) for the guardrail classes
- See the API reference: [Agents and templates](../reference/templates.md)
