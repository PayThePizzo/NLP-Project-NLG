# From Next-Token Prediction to Storytelling

This site documents a reproducible experiment with two complementary tasks:
score held-out original text with causal language models, and generate short
stories from a shared set of creative prompts. The code records the model,
decoding, data, and runtime settings so results can be inspected and compared.

```mermaid
flowchart LR
    A[Install and configure] --> B[Run experiment]
    B --> C[Perplexity results]
    B --> D[Generated stories]
    D --> E[Rate blinded outputs]
    E --> F[Aggregate metrics]
```

## Start here

- [Installation](getting_started/install.md) — create an environment and
  install dependencies.
- [Usage](getting_started/usage.md) — run the smoke test or full experiment.
- [Configuration](getting_started/configuration.md) — choose models, device,
  and generation settings.

## Understand the experiment

- [Pipeline overview](concepts/pipeline.md) — follow each stage from data load
  through evaluation.
- [Data and protocol](concepts/data.md) — inspect the source datasets, split
  boundaries, transformations, and scoring protocol.
- [Results and ratings](concepts/results.md) — understand output artifacts,
  metrics, and blinded human ratings.

## Reference

The [API reference](reference/run.md) documents the Python entry points,
generation strategies, metrics, and I/O helpers.
