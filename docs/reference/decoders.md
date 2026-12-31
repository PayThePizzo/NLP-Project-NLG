# decoders

Generation strategies supported by the installed Transformers integration.
The run loop imports `DECODING_METHODS`, so adding or removing a registry item
changes which strategies are executed for each generator.

| Name | Generation behavior |
|---|---|
| `greedy` | Deterministic single-beam decoding |
| `beam` | Deterministic search with three beams |
| `nucleus` | Sampling with `top_p=0.9` and top-k filtering disabled |
| `top_k` | Sampling from the top 50 token candidates |
| `typical` | Typical sampling with `typical_p=0.95` |
| `min_p` | Min-p sampling with `min_p=0.1` |

Sampling methods use all configured seeds. Deterministic methods use only the
first seed. See [Data and Protocol](../concepts/data.md) for the experiment
protocol and [Results and Ratings](../concepts/results.md) for output details.

---

::: decoders.decoding_options

---
