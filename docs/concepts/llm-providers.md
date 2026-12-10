# LLM providers

Every agent talks to a model through an `LLMProvider`. You pick the provider
with a string in `LLMConfig`, and Duxx AI builds the matching provider class.
This page lists every provider that ships in `duxx_ai/core/llm.py`, the
environment variable each one reads, and what has and has not been tested.

## Configure a model with `LLMConfig`

```python
from duxx_ai import Agent, AgentConfig
from duxx_ai.core.llm import LLMConfig

config = AgentConfig(
    name="assistant",
    llm=LLMConfig(provider="anthropic", model="claude-sonnet-4-5"),
)
agent = Agent(config=config)
```

`LLMConfig` fields:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `provider` | `str` | `"openai"` | Key in the provider table below. Unknown keys raise `ValueError`. |
| `model` | `str` | `"gpt-4o"` | Model name, passed to the API unchanged. |
| `api_key` | `str` | `""` | API key. If empty, read from the provider's environment variable. |
| `base_url` | `str \| None` | `None` | Override the API endpoint (needed for self-hosted and some cloud providers). |
| `temperature` | `float` | `0.7` | Sampling temperature. |
| `max_tokens` | `int` | `4096` | Maximum output tokens per call. |
| `extra` | `dict` | `{}` | Provider-specific options. Only Bedrock reads it today (`extra={"region": "eu-west-1"}`). |

!!! tip "Keep keys out of code"
    Leave `api_key` empty and set the environment variable instead. Duxx AI
    reads it at call time through `LLMConfig.get_api_key()`.

The model name is never validated: any string the provider's API accepts
works. Duxx AI does not keep a list of supported models.

## How providers are implemented

There are three kinds of provider:

1. **Native implementations** with their own request format:
   `openai`, `anthropic`, `google`/`gemini` and `bedrock`.
2. **`local`**, which reuses the OpenAI client against your own `base_url`.
3. **OpenAI-compatible providers**: every other key. Each one sets a default
   `base_url` and sends OpenAI-style requests to
   `{base_url}/chat/completions` with an `Authorization: Bearer <key>` header.

```mermaid
flowchart LR
    A[AgentConfig.llm] --> B[create_provider]
    B --> C{provider key}
    C -->|openai| D[OpenAIProvider]
    C -->|anthropic| E[AnthropicProvider]
    C -->|google / gemini| F[GoogleProvider]
    C -->|bedrock| G[BedrockProvider]
    C -->|local and 60+ others| H[OpenAI-compatible request to base_url]
```

!!! warning "Only some providers are exercised"
    The repository tests do not call any real model API. The OpenAI,
    Anthropic and OpenAI-compatible paths share well-known request formats,
    but individual vendor endpoints have not been verified. If a vendor's
    OpenAI-compatible endpoint lives at a different path, set `base_url`
    yourself.

## Native providers

| Key | Class | Env var | Default endpoint | Notes |
|---|---|---|---|---|
| `openai` | `OpenAIProvider` | `OPENAI_API_KEY` | `https://api.openai.com/v1` | Tool calling and streaming. |
| `anthropic` | `AnthropicProvider` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com/v1` | Messages API, `anthropic-version: 2023-06-01`. Tool calling and streaming. Streaming does not send `temperature`. |
| `google`, `gemini` | `GoogleProvider` | `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` | Key is sent as a `?key=` query parameter. |
| `bedrock` | `BedrockProvider` | none (AWS credential chain) | AWS SDK | Needs `pip install boto3`. Uses the Converse API. Region from `extra["region"]`, default `us-east-1`. |
| `local` | `LocalProvider` | none | must set `base_url` | OpenAI-compatible server such as vLLM, llama.cpp or Ollama. |

!!! bug "Known issue: Google provider with tools"
    `GoogleProvider.complete()` raises `KeyError: 'name'` when the agent has
    any tools, because it reads `schema["name"]` from a schema whose name is
    nested under `"function"`. Use Gemini only for tool-free agents, or call it
    through an OpenAI-compatible gateway such as `openrouter`.

!!! note "Conversation history with Google and Bedrock"
    These two providers send only message text. Earlier tool calls and tool
    results in the conversation are sent as plain (often empty) text turns.

## OpenAI-compatible providers

All of these delegate to `OpenAIProvider`. The env var is read only when
`api_key` is empty.

| Key | Env var | Default `base_url` |
|---|---|---|
| `groq` | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` |
| `mistral` | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` |
| `deepseek` | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` |
| `together` | `TOGETHER_API_KEY` | `https://api.together.xyz/v1` |
| `fireworks` | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` |
| `cohere`, `cohere_command` | `COHERE_API_KEY` | `https://api.cohere.ai/v2` |
| `perplexity` | `PERPLEXITY_API_KEY` | `https://api.perplexity.ai` |
| `xai` | `XAI_API_KEY` | `https://api.x.ai/v1` |
| `cerebras` | `CEREBRAS_API_KEY` | `https://api.cerebras.ai/v1` |
| `sambanova` | `SAMBANOVA_API_KEY` | `https://api.sambanova.ai/v1` |
| `ai21` | `AI21_API_KEY` | `https://api.ai21.com/studio/v1` |
| `nvidia` | `NVIDIA_API_KEY` | `https://integrate.api.nvidia.com/v1` |
| `anyscale` | `ANYSCALE_API_KEY` | `https://api.endpoints.anyscale.com/v1` |
| `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` |
| `lepton` | `LEPTON_API_KEY` | `https://llm.lepton.run/api/v1` |
| `replicate` | `REPLICATE_API_TOKEN` | `https://openai-proxy.replicate.com/v1` |
| `ollama` | none | `http://localhost:11434/v1` |
| `lmstudio` | none | `http://localhost:1234/v1` |
| `vllm` | none | `http://localhost:8000/v1` |
| `huggingface` | `HF_TOKEN` | `https://api-inference.huggingface.co/v1` |
| `moonshot` | `MOONSHOT_API_KEY` | `https://api.moonshot.cn/v1` |
| `zhipu`, `glm` | `ZHIPU_API_KEY` | `https://open.bigmodel.cn/api/paas/v4` |
| `qwen`, `dashscope` | `DASHSCOPE_API_KEY` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `yi` | `YI_API_KEY` | `https://api.lingyiwanwu.com/v1` |
| `nebius` | `NEBIUS_API_KEY` | `https://api.studio.nebius.ai/v1` |
| `deepinfra` | `DEEPINFRA_API_KEY` | `https://api.deepinfra.com/v1/openai` |
| `baichuan` | `BAICHUAN_API_KEY` | `https://api.baichuan-ai.com/v1` |
| `minimax` | `MINIMAX_API_KEY` | `https://api.minimax.chat/v1` |
| `stepfun` | `STEPFUN_API_KEY` | `https://api.stepfun.com/v1` |
| `spark` | `SPARK_API_KEY` | `https://spark-api-open.xf-yun.com/v1` |
| `volcengine` | `VOLC_API_KEY` | `https://ark.cn-beijing.volces.com/api/v3` |
| `doubao` | `ARK_API_KEY` | `https://ark.cn-beijing.volces.com/api/v3` |
| `qianfan` | `QIANFAN_API_KEY` | `https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop` |
| `hunyuan` | `HUNYUAN_API_KEY` | `https://api.hunyuan.cloud.tencent.com/v1` |
| `konko` | `KONKO_API_KEY` | `https://api.konko.ai/v1` |
| `friendli` | `FRIENDLI_TOKEN` | `https://inference.friendli.ai/v1` |
| `novita` | `NOVITA_API_KEY` | `https://api.novita.ai/v3/openai` |
| `featherless` | `FEATHERLESS_API_KEY` | `https://api.featherless.ai/v1` |
| `pipeshift` | `PIPESHIFT_API_KEY` | `https://api.pipeshift.com/v1` |
| `llama_api` | `LLAMA_API_KEY` | `https://api.llama-api.com` |
| `maritalk` | `MARITALK_API_KEY` | `https://chat.maritaca.ai/api` |
| `writer` | `WRITER_API_KEY` | `https://api.writer.com/v1` |
| `aimlapi` | `AIMLAPI_API_KEY` | `https://api.aimlapi.com/v1` |
| `edenai` | `EDENAI_API_KEY` | `https://api.edenai.run/v2` |
| `predictionguard` | `PREDICTIONGUARD_API_KEY` | `https://api.predictionguard.com` |
| `gradient` | `GRADIENT_ACCESS_TOKEN` | `https://api.gradient.ai/api` |
| `oci_genai` | `OCI_API_KEY` | `https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130` |
| `watsonx` | `WATSONX_API_KEY` | `https://us-south.ml.cloud.ibm.com/ml/v1` |
| `upstage` | `UPSTAGE_API_KEY` | `https://api.upstage.ai/v1/solar` |
| `reka` | `REKA_API_KEY` | `https://api.reka.ai/v1` |
| `dappier` | `DAPPIER_API_KEY` | `https://api.dappier.com/v1` |
| `greennode` | `GREENNODE_API_KEY` | `https://api.greennode.ai/v1` |
| `aleph_alpha` | `ALEPH_ALPHA_API_KEY` | `https://api.aleph-alpha.com` |
| `netmind` | `NETMIND_API_KEY` | `https://api.netmind.ai/v1` |
| `abso` | `ABSO_API_KEY` | `https://api.abso.ai/v1` |

### Providers that need your own `base_url`

These defaults contain placeholders. Always pass `base_url`:

| Key | Env var | Placeholder in default URL |
|---|---|---|
| `azure_openai` | `AZURE_OPENAI_API_KEY` | `YOUR_RESOURCE`, `YOUR_DEPLOYMENT` |
| `cloudflare` | `CLOUDFLARE_API_TOKEN` | `{account_id}` |
| `runpod` | `RUNPOD_API_KEY` | `{endpoint_id}` |
| `modal` | `MODAL_TOKEN_ID` | `YOUR_APP` |
| `baseten` | `BASETEN_API_KEY` | `{model_id}` |
| `snowflake_cortex` | `SNOWFLAKE_API_KEY` | `YOUR_ACCOUNT` |
| `databricks` | `DATABRICKS_TOKEN` | `YOUR_WORKSPACE` |
| `sagemaker` | none | region-specific runtime URL |

!!! warning "Azure OpenAI authentication"
    The `azure_openai` provider sends the key as `Authorization: Bearer`,
    not the `api-key` header that Azure key authentication expects, and it
    does not add an `api-version` query parameter. Test it against your
    deployment before relying on it.

## Use a local model

```python
from duxx_ai.core.llm import LLMConfig

# Ollama running on this machine
LLMConfig(provider="ollama", model="llama3.1")

# Any OpenAI-compatible server
LLMConfig(provider="local", model="my-model", base_url="http://localhost:8080/v1")
```

No key is needed for `ollama`, `lmstudio`, `vllm` and `local`.

## Retries and fallback

`AgentConfig` has two fields that affect model calls:

- `retry` (`RetryConfig`): `max_retries=3`, `backoff_factor=1.0`. The agent
  retries only when the error text contains `timeout`, `rate`, `429`, `500`,
  `502` or `503`; the wait is `backoff_factor * 2**attempt` plus up to 0.5 s of
  jitter. The `retry_on` field exists but is not read.
- `fallback_llm` (`LLMConfig | None`): if the primary provider still fails,
  the agent makes one call to this provider.

```python
from duxx_ai import AgentConfig
from duxx_ai.core.llm import LLMConfig

AgentConfig(
    llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
    fallback_llm=LLMConfig(provider="anthropic", model="claude-haiku-4-5"),
)
```

## Caching, rate limiting and structured output

`duxx_ai.core.llm` also has helpers you can use around any provider:

- `LLMCache(ttl_seconds=300, max_entries=1000)`: in-memory response cache keyed
  on the system prompt, the last 10 messages and the tool names.
- `RateLimiter(max_requests_per_minute=60)`: async token bucket; `await limiter.acquire()`.
- `CachedProvider(provider, cache_ttl=300, rate_limit_rpm=0)`: wraps a provider
  with both. Streaming calls are rate limited but not cached.
- `with_structured_output_async(provider, schema, conversation, system_prompt="", max_retries=2)`:
  asks for JSON matching a Pydantic model and retries on parse errors. The
  synchronous `with_structured_output` only raises `NotImplementedError`.

```python
from duxx_ai.core.llm import CachedProvider, create_provider

agent.provider = CachedProvider(create_provider(agent.config.llm), cache_ttl=600, rate_limit_rpm=60)
```

## Write your own provider

Subclass `LLMProvider` and implement `complete()` and `stream()`. Then either
assign an instance to `agent.provider`, or register it in the `PROVIDERS`
table so `LLMConfig(provider="my-key")` finds it:

```python
from duxx_ai.core.llm import PROVIDERS, LLMProvider, LLMResponse


class EchoProvider(LLMProvider):
    async def complete(self, conversation, tools=None, system_prompt=None):
        return LLMResponse(content=conversation.messages[-1].content, model="echo")

    async def stream(self, conversation, tools=None, system_prompt=None):
        yield conversation.messages[-1].content


PROVIDERS["echo"] = EchoProvider
```

The [quickstart](../getting-started/quickstart.md) uses this technique to run
an agent offline.

## Cost tracking

`Agent.state.total_cost` is an estimate. It multiplies total tokens by a flat
per-1K price for a handful of model-name prefixes (`gpt-4o`, `gpt-4o-mini`,
`gpt-4`, `gpt-3.5-turbo`, `claude-sonnet`, `claude-haiku`, `claude-opus`) and
is `0.0` for every other model. The first name that appears anywhere in the
model string wins, so `gpt-4o-mini` is priced at the `gpt-4o` rate. Do not use
it for billing.

See the API reference: [Core](../reference/core.md).
