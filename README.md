# From Next-Token Prediction to Storytelling

This project compares causal language models on two tasks: predicting held-out
original text and generating short stories from creative prompts. It measures
perplexity for the first task and generation quality, diversity, repetition,
length, and speed for the second.

> Individual exam project. The report is at most 3 pages; discuss the report
> and runnable code directly during the exam. No advance submission.

## Get started

Use Python 3.12 or newer from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py --quick
python evaluate.py --results results/quick
```

The quick run is a smoke test, not experimental evidence. For the full run,
use `python run.py` followed by `python evaluate.py --results results/full`.
Each run needs a fresh output directory. Model weights are downloaded on first
use. Choose `--device cpu`, `--device cuda`, or `--device mps` if automatic
device selection is unsuitable.

## Documentation

The [MkDocs site](docs/index.md) is the user guide and technical reference:

- [Pipeline overview](docs/concepts/pipeline.md) explains the run and evaluate
  stages.
- [Data and protocol](docs/concepts/data.md) describes the input splits,
  provenance, and evaluation setup.
- [Results and ratings](docs/concepts/results.md) documents generated files,
  metrics, and blinded human evaluation.
- [Configuration](docs/getting_started/configuration.md) explains model and
  experiment settings.

The separate [results website](website/WEBSITE.md) presents run metrics and
per-model generation records.

## What gets compared?

| Task | Included evaluation data | Baselines | Results |
|---|---|---|---|
| Original-text language modeling | 200 OpenWebText documents | DistilGPT-2, GPT-2, Qwen3-0.6B, Gemma 3 1B PT, Llama 3.2 1B | Pooled token loss and perplexity |
| Creative story generation | 40 Quest writing prompts | SmolLM2, Qwen3-0.6B, Gemma 3 1B IT, Llama 3.2 1B Instruct | Greedy, beam (3 beams), nucleus (p=0.9), top-k, typical, and min-p; quality, diversity, repetition, length, and time |

Model revisions are pinned in `config/config.json`. Every generator receives
the same prompts; `chat: true` applies its tokenizer's chat template. Set
`chat: false` for a base model without a chat template. Separate development
files contain 200 OpenWebText documents and 10 creative premises; they are not
used by `run.py`. Sources, transformations, and hashes are recorded in
`data/source_info.json`.

## How it works

- **Perplexity:** Score original text with gold context using 1024-token
  windows and 512-token stride. Pool token losses before exponentiating.
  Decoding does not affect this score. OpenWebText may overlap with
  pretraining.
- **Generation:** Same prompts, up to 256 new tokens, batch size 1, KV cache,
  EOS stopping, and ten warmups. Sampling methods use seeds 42–44; deterministic
  methods use seed 42. Timing includes tokenization, generation, synchronization,
  and decoding, but excludes model loading and evaluation.
- **Outputs:** `lm_results.csv` contains one row per language model.
  Generation records are written once per generator, strategy, and seed.
  `generation_results.csv` summarizes each generator/strategy pair. Repetition
  measures duplicated word trigrams; diversity compares trigram sets for the
  same prompt across seeds. Single-seed strategies have no diversity estimate.

Fill `human_ratings.csv` with relevance and coherence ratings from **1 (very
poor) to 5 (excellent)** for up to 30 prompts per generator/decoder pair.
Keep `private_key.json` away from raters. Rerun `evaluate.py` to include
ratings; blank ratings remain unrated.

In your report, describe the setup, data, metrics, and hardware; use compact
tables and three examples; and discuss benefits, costs, and limitations.
Inspect empty or unfinished stories and the fraction hitting the token limit.
High diversity alone does not imply quality.

**Data note:** [Quest prompts](https://github.com/IlyaGusev/quest) are linked
by the [min-p paper](https://arxiv.org/abs/2407.01082). We adapt the original
instructions into a 150-word story request; the token budget does not guarantee
a complete story. This is a course adaptation, not an official AlpacaEval
dataset or an exact paper reproduction. Source license included. OWT:
[dataset](https://huggingface.co/datasets/Skylion007/openwebtext).

Optional offline checks: `python -m unittest test_project -v` (no model
downloads).
