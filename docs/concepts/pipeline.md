# Pipeline overview

The project has two commands. `run.py` scores original text and generates
stories; `evaluate.py` validates those generation records, creates or checks
blinded rating artifacts, and computes per-generator/per-strategy summaries.

```mermaid
flowchart TD
    cfg[config/config.json] --> run[run.py]
    lm[data/lm_test.jsonl] --> run
    creative[data/creative_test.jsonl] --> run
    run --> metadata[settings.json<br/>run state, versions, device, hashes]
    run --> ppl[lm_results.csv<br/>per-model pooled perplexity]
    run --> records[JSONL<br/>generator × strategy × seed]
    run --> log[pipeline.log]
    metadata --> eval[evaluate.py]
    records --> eval
    eval --> sheet[human_ratings.csv<br/>blinded items]
    eval --> key[private_key.json<br/>keep private]
    sheet --> rate[Human rating]
    rate --> eval
    eval --> summary[generation_results.csv]
```

## 1. Load a reproducible run

`run.py` reads the configuration and the two packaged test JSONL files. It
chooses the requested device (or CUDA, MPS, then CPU for `auto`), records the
data hashes and software versions in `settings.json`, and marks the run as
`running`. Existing output directories are not overwritten.

The `--quick` option narrows each input list to its first two records, changes
the token budget to 16, and uses one warmup. It is an execution check, not a
quality benchmark.

## 2. Score original text

For each configured language model, the pipeline tokenizes each document's
prompt and reference together and sums next-token negative log-likelihood
(NLL). Overlapping windows have a context of 1024 tokens and stride 512; every
token after the first is scored exactly once. It pools NLL and token counts
across documents before computing perplexity:

$$
\mathrm{PPL} = \exp\left(\frac{\sum_i \mathrm{NLL}_i}
{\sum_i \mathrm{scored\ tokens}_i}\right)
$$

This task does not use a decoding strategy. Compare perplexity only across
models and tokenizers for which the scoring protocol is meaningful.

## 3. Generate stories

For each generator, the pipeline uses the same creative prompts. It optionally
formats each prompt with that tokenizer's chat template, then generates up to
the configured token budget with EOS stopping and the KV cache. Every strategy
has configured generation parameters in [`decoders.py`](../../decoders.py).

Sampling strategies run with every configured seed; deterministic strategies
use only the first seed. Before timed generation, the model receives the
configured number of warmups. Generation records are written as one JSONL
file per generator, strategy, and seed.

## 4. Validate and evaluate

`evaluate.py` requires a completed `settings.json` and checks that every output
file has exactly the expected unique prompts. It checks consistency across
files, calculates aggregate metrics, and creates `generation_results.csv`.
When neither rating artifact exists, it also samples up to 30 prompts per
generator/strategy pair and creates a blinded rating sheet and a private
mapping. Existing ratings are preserved and validated on subsequent runs.

See [Data and Protocol](data.md) for data lineage and
[Results and Ratings](results.md) for file schemas and metric definitions.
