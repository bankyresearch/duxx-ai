# Fine-tuning

`duxx_ai.finetune` turns agent traces or other data into a training set
and runs LoRA fine-tuning of an open-weight model with Hugging Face
libraries (or Unsloth, if installed).

!!! warning "Experimental"
    `finetune` is **Experimental** and is not covered by the test suite.
    The dataset helpers run anywhere. Training needs the heavy
    `[finetune]` extra and, in practice, an NVIDIA GPU with CUDA. The
    training code passes arguments in the style of older TRL and
    Transformers releases (for example `tokenizer=` and
    `max_seq_length=` directly to `SFTTrainer`, and `load_in_4bit=` to
    `from_pretrained`); recent releases of those libraries changed these
    arguments, so you may need to pin older versions. The project
    roadmap plans to move fine-tuning into a separate package.

Managed cloud fine-tuning, model storage and serving are not part of
this repository; see [Licensing](../project/licensing.md).

## Install

```bash
pip install "duxx-ai[finetune]"
```

This installs `torch`, `transformers`, `peft`, `trl`, `datasets`,
`bitsandbytes` and `accelerate`. Unsloth is not included; if you install
it yourself, `train()` uses it automatically.

## Workflow

```mermaid
flowchart LR
    T[Agent traces<br/>traces.jsonl] --> D[TraceToDataset]
    O[Other sources<br/>HF, S3, files, DB] --> M[DatasetManager]
    D --> M
    M -->|validate, stats, split| J[train.jsonl]
    J --> P[FineTunePipeline.train]
    P --> E[evaluate / export]
```

### 1. Record traces

`Tracer` with a `JSONExporter` writes one JSON line per trace. Spans
whose attributes contain `input` and `output` (as `Agent.run` sets on
its root span) become training samples.

```python
from duxx_ai import Agent, AgentConfig, Tracer
from duxx_ai.observability.tracer import JSONExporter

tracer = Tracer(exporters=[JSONExporter("traces.jsonl")])
agent = Agent(config=AgentConfig(name="support-bot"), tracer=tracer)
# ... run the agent on real traffic ...
```

### 2. Build a dataset

```python
from duxx_ai.finetune import DatasetManager, TraceToDataset

count = TraceToDataset.from_traces("traces.jsonl", "train.jsonl", format="chat")

dm = DatasetManager()
dm.load_jsonl("train.jsonl")      # returns the number of samples
print(dm.validate())              # valid, errors, warnings, detected_format
print(dm.stats())                 # token counts and distribution (~4 chars per token)
dm.split(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, output_dir="./datasets")
```

`TraceToDataset.from_traces` supports `format="chat"` (one
`{"messages": [...]}` sample per trace) and `format="instruction"` (one
`{"instruction", "output"}` sample per span). The CLI does the same:
`duxx-ai finetune prepare traces.jsonl -o dataset.jsonl --format chat`.

`DatasetManager` recognises three sample formats: `chat`
(`{"messages": [...]}`), `instruction` (`{"instruction", "output"}`) and
`text` (`{"text": ...}`). Other loaders:

| Method | Source |
|---|---|
| `load_jsonl(path, name="")` | A local JSON Lines file. |
| `load_from_list(samples, name="in-memory")` | A Python list of dicts. |
| `load_from_huggingface(dataset_name, split="train", subset=None, max_samples=None, auto_convert=True)` | A Hugging Face dataset (needs `datasets`); columns are mapped to `chat` format automatically. |
| `load_from_connector(connector, name="", max_samples=None)` | Any connector below. |
| `DatasetManager.from_traces(traces_path, output_path=None)` | Shortcut for `TraceToDataset` + `load_jsonl`. |

Use `preview(n=10)` to inspect samples and `export_all(path)` to write
everything to one file.

### Connectors

`duxx_ai.finetune.connectors` reads raw data. Each connector has
`load(max_samples=None) -> list[dict]` and `test_connection()`.
`create_connector(source_type, **kwargs)` builds one by name.

| `source_type` | Class | Main arguments | Needs |
|---|---|---|---|
| `huggingface` | `HuggingFaceConnector` | `dataset_name, split="train", subset=None, token=None` | `datasets` |
| `s3` | `S3Connector` | `bucket, key, region="us-east-1", access_key="", secret_key=""` | `boto3` |
| `gcs` | `GCSConnector` | `bucket, blob_name, credentials_path=""` | `google-cloud-storage` |
| `azure` | `AzureBlobConnector` | `container, blob_name, connection_string=""` | `azure-storage-blob` |
| `google_drive` | `GoogleDriveConnector` | `file_id, credentials_path=""` | Google API client |
| `database` | `DatabaseConnector` | `connection_string, query="", db_type="sql", collection=""` | a database driver |
| `local` | `LocalFileConnector` | `path` | |

Files are parsed by extension (for example `.jsonl`, `.json`, `.csv`).

### Converting columns

`duxx_ai.finetune.converter` maps arbitrary columns onto the training
formats. `ColumnMapper.suggest_mapping(columns)` guesses which column is
the user turn and which is the assistant turn from the column names;
`FormatConverter.auto_convert(data, target_format=None, system_prompt=..., column_mapping=None)`
converts a list of dicts; `FormatConverter.preview_conversion(...)` shows
the result for a few rows.

## 3. Train

```python
from duxx_ai.finetune import FineTunePipeline, TrainingConfig

config = TrainingConfig(
    base_model="unsloth/Qwen2.5-7B",
    output_dir="./support-bot-lora",
    epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    load_in_4bit=True,
)
pipeline = FineTunePipeline(training_config=config)
result = pipeline.train("datasets/train.jsonl")
print(result.model_path, result.final_loss, result.total_steps)
```

Or from the command line:
`duxx-ai finetune train --dataset datasets/train.jsonl --model unsloth/Qwen2.5-7B --epochs 3 -o ./support-bot-lora`.

`train()` tries Unsloth first and falls back to Transformers + PEFT +
TRL. Both paths apply LoRA with `lora_r`, `lora_alpha`, `lora_dropout`
and `target_modules`, train with `SFTTrainer`, and save the adapter and
tokenizer to `output_dir`.

`TrainingConfig` fields and defaults:

| Field | Default | Used |
|---|---|---|
| `base_model` | `unsloth/Qwen2.5-7B` | yes |
| `output_dir` | `./duxx_ai-finetuned` | yes |
| `lora_r`, `lora_alpha`, `lora_dropout` | `16`, `32`, `0.05` | yes |
| `target_modules` | the attention and MLP projections (`q_proj` ... `down_proj`) | yes |
| `epochs`, `batch_size`, `gradient_accumulation_steps` | `3`, `4`, `4` | yes |
| `learning_rate`, `warmup_ratio`, `weight_decay` | `2e-4`, `0.1`, `0.01` | yes |
| `max_seq_length`, `fp16`, `load_in_4bit` | `2048`, `True`, `True` | yes |
| `device` | `auto` | PEFT path only (`device_map`) |
| `method` | `lora` | **not read**: training is always LoRA, even with `--method full` on the CLI |
| `num_gpus` | `1` | not read |

`DatasetConfig(source="traces")` with `pipeline.train()` and no dataset
path reads `traces.jsonl` from the current directory and writes
`<output_dir>/dataset.jsonl`.

## 4. Evaluate and export

```python
from duxx_ai.finetune import EvalConfig

scores = pipeline.evaluate(EvalConfig(eval_dataset="datasets/val.jsonl", num_samples=100))
print(scores.scores)               # {"loss": ...}

path = pipeline.export()           # the output_dir with the saved adapter
```

* `evaluate()` computes the average language-model loss on up to
  `num_samples` rows. It returns only `loss`, whatever you put in
  `EvalConfig.metrics`. Without `eval_dataset` it returns the training
  loss.
* `export(format="safetensors", quantize=None)` returns the model
  directory. `format="gguf"` does not convert anything: it logs the
  llama.cpp `convert-hf-to-gguf.py` command to run yourself and returns
  the same directory.

## Reference data

| Helper | What it gives you |
|---|---|
| `MODEL_REGISTRY`, `list_models(tier=None)`, `get_model_info(key)` | 12 base models with suggested LoRA settings: `qwen2.5-7b`, `qwen2.5-14b`, `qwen2.5-72b`, `qwen2.5-coder-7b`, `llama3-8b`, `llama3-70b`, `mistral-7b`, `mixtral-8x7b`, `phi3.5-mini`, `phi4-14b`, `gemma2-9b`, `deepseek-r1-8b`. `list_models` returns dicts. |
| `CHAT_TEMPLATES`, `format_sample(...)`, `format_dataset_for_training(samples, template_name="chatml")` | Prompt templates `alpaca`, `chatml`, `llama3`, `phi3` and helpers that render samples to `{"text": ...}`. The trainer does not call these for you. |
| `GGUF_QUANT_METHODS`, `list_quant_methods()` | Descriptions of llama.cpp quantisation types (`q2_k` to `q8_0`). Informational only. |
| `FineTuneJobManager`, `job_manager` | An in-memory job tracker (`create_job`, `update_job`, `cancel_job`, ...). It does not start or stop training; you update it from your own code. |
| `duxx_ai.finetune.popular_datasets` | A curated list of public Hugging Face datasets (`list_popular_datasets(category=None)`, `get_popular_dataset(hf_id)`, `list_categories()`). |

## Related

* [Tracing and observability](tracing.md) for producing traces.
* [Reinforcement learning](reinforcement-learning.md).
* API reference: [Fine-tuning](../reference/finetune.md).
