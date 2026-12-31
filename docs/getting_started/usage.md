# Usage

Run commands from the repository root.

## Smoke test

```bash
python run.py --quick
python evaluate.py --results results/quick
```

Quick mode uses two language-model documents and two creative prompts, a
16-token generation budget, and one warmup. It still loads configured models
and executes the configured decoding strategies, so it checks wiring rather
than experimental quality.

## Full experiment

```bash
python run.py
python evaluate.py --results results/full
```

The default output locations are `results/quick` and `results/full`. The run
refuses to overwrite an existing output directory; choose a fresh path with
`--output`, for example:

```bash
python run.py --output results/replicate-01 --device cuda
python evaluate.py --results results/replicate-01
```

`--device` accepts `auto`, `cpu`, `cuda`, or `mps`. `--debug` enables detailed
diagnostics across model loading, data flow, decoding, evaluation, and metric
calculation; messages include counts and IDs but not prompt or response text.
The run writes a `pipeline.log` file inside the results directory.
Generation and rating artifacts are described in [Results and
Ratings](../concepts/results.md).
