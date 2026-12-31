# From Next-Token Prediction to Storytelling

Compare how language models predict original text and how instruction-tuned
models turn creative prompts into stories. This project measures the trade-off
between **quality, diversity, repetition, and speed** across several models
and decoding strategies.

> Individual exam project. The report is at most 3 pages; discuss the report
> and runnable code directly during the exam. No advance submission.

## Get started

Use Python 3.10+ from the repository root:

```bash
pip install -r requirements.txt
python run.py --quick
python evaluate.py --results results/quick
```

The quick run is a smoke test, not experimental evidence. For the full
evaluation, run `python run.py` followed by
`python evaluate.py --results results/full`. Each run needs a fresh output
directory. Models are downloaded on first use. Edit `config/config.json` to
select models and settings; use `--device mps`, `--device cuda`, or
`--device cpu` when automatic device selection is unsuitable.

## What gets compared?

| Task | Included evaluation data | Baselines | Results |
|---|---|---|---|
| Original-text language modeling | 200 OpenWebText documents | DistilGPT-2, GPT-2, Qwen3-0.6B, Gemma 3 1B PT, Llama 3.2 1B | Pooled token loss and perplexity |
| Creative story generation | 40 Quest writing prompts | SmolLM2, Qwen3-0.6B, Gemma 3 1B IT, Llama 3.2 1B Instruct | Greedy, beam (3 beams), nucleus (p=0.9), top-k, typical, and min-p; quality, diversity, repetition, length, and time |

The model revisions are pinned in `config/config.json`. Every configured
generator receives the same prompts; `chat: true` applies its tokenizer's chat
template. Set `chat: false` for a base model without a chat template.
Development data (200 OWT documents and 10 separate story premises) is for
tuning; keep it separate from evaluation. Sources, revisions, transformations,
and hashes: `data/source_info.json`.

## How it works

- **Perplexity:** Score original text with gold context using 1024-token
  windows and 512-token stride. Pool token losses before exponentiating.
  Decoding does not affect this score; compare models only with compatible
  tokenizers and scoring protocols. OpenWebText may overlap with pretraining.
- **Generation:** Same prompts, up to 256 new tokens, batch size 1, KV cache,
  EOS stopping, and ten warmups. Sampling methods use seeds 42–44; deterministic
  methods use seed 42. Timing includes tokenization, generation, and decoding,
  but excludes model loading and evaluation.
- **Outputs:** `lm_results.csv` contains one row per language model.
  `generation_results.csv` summarizes each generator/decoder pair. Stochastic
  metrics include standard deviation across seed means. Repetition counts
  repeated word trigrams; diversity compares trigram sets for the same prompt
  across seeds. One-run methods have no cross-seed diversity estimate.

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
