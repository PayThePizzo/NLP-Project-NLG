# Configuration

The default model and experiment settings are loaded from
[`config/config.json`](../../config/config.json). Override the file used by a
run with `python run.py --config path/to/config.json`.

## Configuration fields

- `language_models`: models scored on original text. Each entry has a unique
  display `name`, a Hugging Face `model` identifier, and a pinned `revision`.
- `generators`: models used for story generation. Entries have the same model
  fields and a `chat` boolean. When `chat` is true (the default), the tokenizer
  must provide a chat template.
- `max_new_tokens`: maximum generated continuation length.
- `warmups`: untimed-by-output warmup calls before measured generation.
- `seeds`: random seeds for sampling strategies. Deterministic strategies use
  only the first configured seed.

Models are loaded as causal language models in float32. `run.py` sets PyTorch
to two CPU threads, uses batch size one, and enables the KV cache for
generation. The CLI `--device` option controls placement; it is not a
configuration-file field.

The method registry and its exact generation options live in
[`decoders.py`](../../decoders.py). See [Data and Protocol](../concepts/data.md)
for the fixed input set and [Pipeline Overview](../concepts/pipeline.md) for
how these settings are used.
