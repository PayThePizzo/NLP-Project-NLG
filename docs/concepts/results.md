# Results and human ratings

Run outputs are written to a fresh directory, usually `results/full` or
`results/quick`. `run.py` writes:

| Artifact | Contents |
|---|---|
| `settings.json` | Run status, config, selected device, dtype, versions, input IDs and hashes, token budget, and warmups |
| `pipeline.log` | Run log with task/model/strategy/seed context |
| `lm_results.csv` | One pooled perplexity row per configured language model |
| `<generator>__<strategy>_seed<seed>.jsonl` | One output record per evaluation prompt |

Each generation record includes `id`, `prompt`, `continuation`, elapsed
`seconds`, generated `tokens`, `hit_limit`, `generator`, `method`, and `seed`.
`hit_limit` is true when the continuation reaches the token budget without
ending in the tokenizer's EOS token.

After generation completes, `settings.json` is marked `complete`. Then run:

```bash
python evaluate.py --results results/full
```

The evaluator validates prompt identity and output consistency before writing
`generation_results.csv`, with one row per generator/strategy pair.

## Automatic metrics

| Metric | Interpretation |
|---|---|
| `seconds` | Mean measured generation time, averaged first over prompts per seed and then across seeds |
| `words` | Mean continuation word count using a Unicode-aware word tokenizer |
| `repetition` | Fraction of trigram positions that are duplicates; 0 means no repeated trigrams |
| `diversity` | Mean pairwise Jaccard distance between continuation trigram sets for the same prompt across seeds |
| `hit_token_limit_fraction` | Fraction of outputs that reached their budget without EOS |
| `empty_outputs` | Number of whitespace-only continuations |

For time, word count, and repetition, the summary includes the sample standard
deviation of seed means when more than one seed is present. Diversity is
`None` when there are fewer than two comparable runs or no prompt has
non-empty trigram sets in both runs. Deterministic strategies use one seed, so
they have no cross-seed diversity estimate. High diversity does not by itself
mean higher quality.

## Blinded ratings

On the first evaluation, the evaluator samples up to 30 prompt IDs, then makes
one rating item per generator/strategy and sampled prompt from that pair's
lowest-numbered seed. `human_ratings.csv` includes the prompt, response, and
blank `relevance_1_to_5` and `coherence_1_to_5` fields. Rate each dimension
with an integer from 1 (very poor) to 5 (excellent); blank cells are ignored.

`private_key.json` maps item IDs back to generator, strategy, prompt ID, and
response. Keep this file private from raters. Evaluation preserves entered
scores and checks that the rating sheet and key still match the generated
outputs. Do not edit the response text or reuse these rating artifacts after
changing outputs; start from a fresh results directory instead.

The final CSV includes means and rated counts for relevance and coherence.
Unrated dimensions have a blank/`None` mean and a zero count.

## Interpretation cautions

- A quick run is a smoke test only.
- Compare perplexity with compatible tokenizers and scoring protocols.
- Model files are loaded in float32; timing and feasibility depend on hardware.
- `hit_token_limit_fraction` flags possible truncation but does not judge
  whether a response is otherwise complete.
- Human ratings cover a sampled subset, not every generated prompt.
