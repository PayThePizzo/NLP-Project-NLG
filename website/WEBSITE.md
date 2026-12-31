# Results website

This dependency-free static site presents model metadata, held-out language
modeling metrics, and individual creative-generation records. It reads the
repository's run outputs without changing them.

## Export

From the repository root, export the quick-check run:

```bash
python website/export_results.py
```

By default this reads `results/quick/settings.json`,
`results/quick/lm_results.csv`, and its per-generator/strategy/seed JSONL
files, writes `website/data/results.json`, and creates model profile pages in
`website/models/`. Language-model profiles compare perplexity across the
language-model set; generator profiles chart time, continuation length,
repetition, and token-budget hits by decoding strategy. Each generation is
shown as a prompt/response conversation with its complete record metadata
available in an expandable details panel. Use `--results PATH` for a different run directory and
`--output PATH` to choose another JSON destination.

## View locally

From the repository root, run:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000/website/>. A local HTTP server is needed
because browsers restrict fetching JSON from `file://` pages.

The site uses only local HTML, CSS, JavaScript, and exported JSON—no CDN or
third-party runtime dependencies. Prompt text, answers, and model metadata are
rendered with DOM `textContent`; generation cards include an expandable view
of all fields preserved from each JSONL record. Charts are drawn with native
SVG.
