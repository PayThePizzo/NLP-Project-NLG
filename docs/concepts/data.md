# Data and evaluation protocol

The experiment keeps language modeling and creative generation as separate
evaluation tracks. Test files are packaged under `data/`; development files
are kept separate and are not loaded by `run.py`. The provenance record,
source revisions, transformation notes, and SHA-256 checksums are in
[`data/source_info.json`](../../data/source_info.json).

```mermaid
flowchart LR
    subgraph Original text
        OWT[OpenWebText train split] --> OWTsplit[Disjoint source ranges]
        OWTsplit --> OWTdev[Development sample<br/>200 documents]
        OWTsplit --> OWTtest[Evaluation sample<br/>200 documents]
        OWTtest --> LMprompt[First 50 words<br/>prompt]
        LMprompt --> LMref[Remaining document text<br/>reference]
    end
    subgraph Creative writing
        Quest[Quest writing prompts<br/>200 source rows] --> Normalize[Normalize and deduplicate premises]
        Normalize --> Qsplit[Development 10<br/>Evaluation 40]
        Qsplit --> Adapt[Adapt to short-story instruction]
        Adapt --> Qprompt[Shared evaluation prompts]
    end
```

## OpenWebText track

The packaged data is based on `Skylion007/openwebtext`, train split, with
source and Parquet revisions pinned in `source_info.json`. Its metadata records
8,013,769 source rows ordered by pinned Parquet shard and row position. The
course split reserves the last 100,000 rows as a holdout, then assigns
disjoint zero-based, end-exclusive source ranges:

| Partition | Source range | Packaged records |
|---|---:|---:|
| Training range | `[0, 7,913,769)` | Not packaged |
| Development | `[7,913,769, 7,923,769)` | 200 |
| Evaluation | `[7,923,769, 8,013,769)` | 200 |

Within each partition, eligible documents have at least 100 words. The data
metadata describes uniform reservoir sampling of 200 distinct prompts with
seed 42. Each packaged record contains a 50-word `prompt`, its remaining
`reference`, an ID, and the original source document index. The development
and evaluation selections are distinct.

This is an MDLM-inspired course split. It is not a claim of exact replication
of another work's preprocessing or ordering, and OpenWebText may overlap with
model pretraining.

## Creative-writing track

The creative set comes from the `writing_prompts` subset of
[Quest](https://github.com/IlyaGusev/quest), pinned to a source commit. The
source file has 200 rows and 199 unique premises after case/whitespace
normalization and stripping surrounding quotes. The first source variant for
each normalized premise is retained; unique premises are split into 10
development and 40 evaluation prompts using seed 42.

The project replaces the original long-form instruction with:

> Write a complete short story in at most 150 words based on this prompt:

The source prompt remains available in each record as `original_prompt`; the
adapted text is `prompt`. The model's generation budget is in tokens, not
words, so the 150-word request does not guarantee a complete or length-limited
story. This is a course adaptation of one source within the creative-writing
collection linked by the min-p paper, not the official AlpacaEval instruction
set or an exact paper reproduction. The repository includes its source license
at `third_party/QUEST_LICENSE`.

## Runtime protocol

`run.py` reads only `lm_test.jsonl` and `creative_test.jsonl`. It pins model
revisions from the config, loads causal language models in float32, and records
input hashes, package versions, selected device, and IDs in `settings.json`.

For original text, scoring uses context windows of 1024 tokens with stride 512
and sums each next-token loss once. For generation, all generators see the
same prompts, batch size is one, generation enables KV cache, and each
configured strategy gets its own run. The defaults are 256 new tokens, ten
warmups, and seeds 42, 43, and 44. Sampling uses all seeds; deterministic
strategies use only seed 42. `--quick` instead uses two records, one warmup,
and 16 new tokens.

Prompt records are not silently truncated to fit. A prompt whose tokenized
length plus the generation budget exceeds the model's `max_position_embeddings`
raises an error.

For generated files, timing covers tokenization, generation, device
synchronization, and decoding; it excludes model loading and the later
evaluation step. Compare timing only with hardware and runtime settings in
mind.
