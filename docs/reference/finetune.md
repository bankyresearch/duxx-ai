# Fine-tuning

`duxx_ai.finetune` contains the LoRA/QLoRA training pipeline, dataset
tooling, data-source connectors, a small model and chat-template
registry, and a job tracker.

!!! warning "Experimental"
    `finetune` is **Experimental**. Training needs the heavy `[finetune]`
    extra (PyTorch, Transformers, PEFT, TRL, Datasets, bitsandbytes,
    Accelerate) and, in practice, a CUDA GPU. Dataset helpers work
    without it.

Guide: [Fine-tuning](../guides/fine-tuning.md).

::: duxx_ai.finetune.pipeline
    options:
      show_root_full_path: true

::: duxx_ai.finetune.datasets
    options:
      show_root_full_path: true

::: duxx_ai.finetune.converter
    options:
      show_root_full_path: true

::: duxx_ai.finetune.connectors
    options:
      show_root_full_path: true

::: duxx_ai.finetune.registry
    options:
      show_root_full_path: true

::: duxx_ai.finetune.popular_datasets
    options:
      show_root_full_path: true
