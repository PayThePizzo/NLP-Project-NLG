"""Run original-text perplexity and three text-generation baselines."""

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    """Read JSON records from a non-empty JSON Lines file.

    Blank lines are ignored. The resulting records are checked for unique
    ``"id"`` values before being returned.

    Args:
        path (str | pathlib.Path): JSON Lines file to read.

    Returns:
        list[dict[str, Any]]: Decoded records in file order.

    Warns:
        Every record must have a unique, hashable ``"id"`` field.

    Raises:
        ValueError: If the file contains no records or duplicate IDs.
        json.JSONDecodeError: If a non-blank line is not valid JSON.
        KeyError: If a record does not contain ``"id"``.
        TypeError: If a decoded record is not a mapping, its ID is not
            hashable, or ``path`` is not a supported path value.
        OSError: If the file cannot be read.
    """
    rows = [
        json.loads(s)
        for s in Path(path).read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty data with unique IDs")
    return rows


def save_json(path, value):
    """Serialize a value as indented UTF-8 JSON and write it to a file.

    Serialization preserves non-ASCII characters, rejects NaN and infinity,
    and appends a newline to the JSON document.

    Args:
        path (str | pathlib.Path): Destination file. Parent directories are
            not created automatically.
        value (Any): JSON-serializable value to write.

    Returns:
        None: The file is written in place.

    Warns:
        An existing destination file is overwritten.

    Raises:
        TypeError: If ``path`` is not a supported path value or ``value``
            contains a value that the JSON encoder cannot serialize.
        ValueError: If ``value`` contains NaN or infinity.
        OSError: If the destination cannot be written.
    """
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    """Write mapping rows to a UTF-8 CSV file.

    The keys in the first mapping define the CSV header and the field order.
    The file is opened with ``newline=""`` for correct CSV newline handling.

    Args:
        path (str | pathlib.Path): Destination file. Parent directories are
            not created automatically.
        rows (list[dict[str, Any]]): Non-empty mappings to write. Each row
            should use the same fields as the first row.

    Returns:
        None: The CSV file is written in place.

    Warns:
        An existing destination file is overwritten. Rows with keys not
        present in the first row cause ``csv.DictWriter`` to raise
        ``ValueError``.

    Raises:
        IndexError: If ``rows`` is empty.
        TypeError: If ``path`` or ``rows`` has an incompatible type.
        ValueError: If a row contains fields not present in the first row.
        OSError: If the destination cannot be written.
    """
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    """Calculate the SHA-256 digest of a file's raw bytes.

    Args:
        path (str | pathlib.Path): File to hash.

    Returns:
        str: The lowercase, 64-character hexadecimal SHA-256 digest.

    Warns:
        The file contents are read into memory before hashing.

    Raises:
        TypeError: If ``path`` is not a supported path value.
        OSError: If the file cannot be read.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_document(model, ids, device, context=1024, stride=512):
    """Sum causal language-model loss over each target token exactly once.

    The input token sequence is processed in overlapping windows. Each token
    after position zero is scored once using its preceding gold tokens as
    context; targets already scored in an earlier window are masked out.

    Args:
        model: Callable causal language model whose output has a ``logits``
            tensor shaped ``(1, window_length, vocabulary_size)``.
        ids (list[int]): Token IDs for one document.
        device (str | torch.device): Device on which to create input tensors.
        context (int): Maximum input window size. Defaults to ``1024``.
        stride (int): Distance between window starts. Must be positive and
            smaller than ``context``. Defaults to ``512``.

    Returns:
        tuple[float, int]: Total negative log-likelihood in nats and the
        number of scored target tokens. For fewer than two input tokens, the
        count is zero.

    Warns:
        This function imports PyTorch when called. The token sequence must fit
        the model's positional context when each window is evaluated.

    Raises:
        ValueError: If ``stride`` is not in the interval
            ``1 <= stride < context``.
        AssertionError: If the windows fail to score exactly
            ``max(0, len(ids) - 1)`` targets.
        ImportError: If PyTorch is unavailable.
        RuntimeError: If model inference or device operations fail.
    """
    import torch

    if not 1 <= stride < context:
        raise ValueError("Require 1 <= stride < context")
    total_nll, count, previous_end = 0.0, 0, 0
    with torch.inference_mode():
        for start in range(0, len(ids), stride):
            end = min(start + context, len(ids))
            # Overlapping windows add context without scoring old targets again.
            first = max(previous_end, start + 1)
            if first < end:
                chunk = torch.tensor([ids[start:end]], device=device)
                logits = model(input_ids=chunk, use_cache=False).logits
                # The logit at position j-1 predicts token j; exclude earlier targets.
                prediction = logits[:, first - start - 1 : -1, :].float()
                target = chunk[:, first - start :]
                loss = torch.nn.functional.cross_entropy(
                    prediction.reshape(-1, prediction.shape[-1]),
                    target.reshape(-1),
                    reduction="none",
                )
                total_nll += loss.cpu().double().sum().item()
                count += target.numel()
            previous_end = end
            if end == len(ids):
                break
    assert count == max(0, len(ids) - 1), "Missing or duplicated targets"
    return total_nll, count


def decoding_options(method):
    """Return generation parameters for one supported decoding method.

    Args:
        method (str): Decoding method: ``"greedy"``, ``"beam"``, or
            ``"nucleus"``.

    Returns:
        dict[str, bool | int | float]: Parameters suitable for constructing a
        Transformers ``GenerationConfig``. Greedy uses deterministic
        single-beam decoding; beam uses three beams; nucleus samples with
        ``top_p=0.9`` and ``top_k=0``.

    Warns:
        The returned dictionary is a new mutable object; changing it does not
        change the defaults returned by later calls.

    Raises:
        ValueError: If ``method`` is not one of the supported names.
    """
    if method == "greedy":
        return {"do_sample": False, "num_beams": 1}
    if method == "beam":
        return {
            "do_sample": False,
            "num_beams": 3,
            "early_stopping": True,
            "length_penalty": 1.0,
        }
    if method == "nucleus":
        return {
            "do_sample": True,
            "num_beams": 1,
            "temperature": 1.0,
            "top_p": 0.9,
            "top_k": 0,
        }
    raise ValueError("Unknown decoding method")


def synchronize(device):
    """Wait for queued work to finish on a supported accelerator.

    CUDA and Apple MPS devices are synchronized. Other device names cause no
    synchronization action.

    Args:
        device (str): Device name, typically ``"cuda"``, ``"mps"``, or
            ``"cpu"``.

    Returns:
        None: Synchronization is performed for its side effect.

    Warns:
        PyTorch is imported when this function is called, even if ``device``
        does not require synchronization.

    Raises:
        ImportError: If PyTorch is unavailable.
        RuntimeError: If the requested backend synchronization fails.
    """
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load(spec, device, cache):
    """Load a configured causal language model and its tokenizer.

    The model and tokenizer are loaded from the Hugging Face model specified
    by ``spec``, pinned to its requested revision and using the supplied cache
    directory. The model is converted to float32, moved to ``device``, and put
    into evaluation mode.

    Args:
        spec (dict[str, Any]): Model settings containing ``"model"`` and
            ``"revision"``.
        device (str | torch.device): Target model device.
        cache (str | pathlib.Path): Transformers cache directory.

    Returns:
        tuple[PreTrainedTokenizer, PreTrainedModel]: The loaded tokenizer and
        evaluation-mode causal language model.

    Warns:
        Transformers may download model and tokenizer files if they are not
        already present in the cache. Loading uses float32, which can require
        substantial memory.

    Raises:
        KeyError: If ``spec`` lacks ``"model"`` or ``"revision"``.
        ImportError: If PyTorch or Transformers is unavailable.
        OSError: If model files cannot be accessed or downloaded.
        ValueError: If the model or tokenizer configuration cannot be loaded.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    options = {"revision": spec["revision"], "cache_dir": str(cache)}
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], **options)
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["model"], torch_dtype=torch.float32, **options
        )
        .to(device)
        .eval()
    )
    return tokenizer, model


def main():
    """Run the language-model scoring and text-generation experiment.

    Command-line options select the configuration file, output directory,
    compute device, and optional quick-check mode. The function loads the test
    data and configured models, writes language-model scores and generation
    records, and marks the result settings complete after successful
    generation.

    Args:
        None: Arguments are parsed from the process command line.

    Returns:
        None: Results and run settings are written to the selected output
        directory.

    Warns:
        Model weights may be downloaded. The output directory must not already
        exist; quick-check results are intended only to verify execution, not
        as final experimental results. A failure during execution can leave
        the output directory and settings marked ``"running"``.

    Raises:
        SystemExit: If argument parsing fails, ``--help`` is requested, or the
            selected output directory already exists.
        FileNotFoundError: If the config or input data files are missing.
        json.JSONDecodeError: If the configuration or an input JSON Lines
            record is malformed.
        KeyError: If required configuration or input fields are missing.
        ValueError: If model context constraints or generation protocol
            requirements are not met.
        OSError: If result files cannot be created or written.
        ImportError: If PyTorch or Transformers is unavailable.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.json")
    p.add_argument(
        "--output",
        help="Fresh result directory; defaults to results/full or results/quick",
    )
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument(
        "--quick",
        action="store_true",
        help="Two examples, short outputs: execution check only",
    )
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    out = ROOT / (a.output or ("results/quick" if a.quick else "results/full"))
    if out.exists():
        p.error("Result directory already exists; choose a new --output")
    import torch
    import transformers
    from transformers import GenerationConfig, set_seed

    torch.set_num_threads(2)
    device = a.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    documents = read_jsonl(ROOT / "data/lm_test.jsonl")
    prompts = read_jsonl(ROOT / "data/creative_test.jsonl")
    if a.quick:
        # A small slice and short generation budget verify the pipeline only.
        documents, prompts = documents[:2], prompts[:2]
    budget, warmups = (16, 1) if a.quick else (cfg["max_new_tokens"], cfg["warmups"])
    out.mkdir(parents=True)
    # Keep settings marked "running" until all scoring and generation steps finish.
    settings = {
        "status": "running",
        "quick_check": a.quick,
        "config": cfg,
        "device": device,
        "dtype": "float32",
        "batch_size": 1,
        "cpu_threads": 2,
        "hardware": (
            torch.cuda.get_device_name() if device == "cuda" else platform.platform()
        ),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "max_new_tokens": budget,
        "warmups": warmups,
        "document_ids": [r["id"] for r in documents],
        "prompt_ids": [r["id"] for r in prompts],
        "data_hashes": {
            n: file_hash(ROOT / "data" / n)
            for n in ["lm_test.jsonl", "creative_test.jsonl"]
        },
    }
    save_json(out / "settings.json", settings)

    # Evaluation 1: ORIGINAL text. One PPL per model, not per decoding method.
    lm_results = []
    for spec in cfg["language_models"]:
        tokenizer, model = load(spec, device, ROOT / ".cache")
        if model.config.max_position_embeddings < 1024:
            raise ValueError("This protocol requires a context window of at least 1024")
        nll, tokens = 0.0, 0
        for i, row in enumerate(documents):
            ids = tokenizer.encode(
                row["prompt"] + " " + row["reference"],
                add_special_tokens=False,
                verbose=False,
            )
            if a.quick:
                ids = ids[:128]
            loss, n = score_document(model, ids, device)
            # Pool token losses before exponentiating; do not average document PPLs.
            nll, tokens = nll + loss, tokens + n
            print(f"PPL {spec['name']}: {i+1}/{len(documents)}", flush=True)
        lm_results.append(
            {
                "model": spec["name"],
                "nll_nats_per_token": nll / tokens,
                "perplexity": math.exp(nll / tokens),
                "scored_tokens": tokens,
                "documents": len(documents),
                "quick_check": a.quick,
            }
        )
        write_csv(out / "lm_results.csv", lm_results)
        # Release each model before loading the next one.
        del model, tokenizer
        gc.collect()

    # Evaluation 2: generate stories from the SAME prompts under each decoder.
    tokenizer, model = load(cfg["generator"], device, ROOT / ".cache")
    if cfg["generator"].get("chat", True) and not tokenizer.chat_template:
        raise ValueError(
            "Set generator.chat=false for a base LM without a chat template"
        )

    @torch.inference_mode()
    def generate(row, generation):
        """Generate one continuation and measure its elapsed inference time.

        The prompt is optionally formatted with the tokenizer's chat
        template, tokenized without added special tokens, and passed to the
        model. The generated token IDs are decoded with special tokens
        removed.

        Args:
            row (dict[str, Any]): Prompt record containing ``"id"`` and
                ``"prompt"``.
            generation (transformers.GenerationConfig): Generation settings
                passed to the model.

        Returns:
            dict[str, Any]: Record containing ``id``, ``prompt``,
            ``continuation``, elapsed ``seconds``, generated ``tokens``, and
            boolean ``hit_limit`` indicating whether generation reached the
            token budget without ending in EOS.

        Warns:
            Prompts are not truncated. The measured duration includes
            tokenization, generation, decoding, and the post-generation
            device synchronization.

        Raises:
            KeyError: If the prompt record lacks ``"id"`` or ``"prompt"``.
            ValueError: If the prompt and generation budget exceed the model's
                context window.
            RuntimeError: If tokenization, model generation, decoding, or
                device synchronization fails.
        """
        # Keep earlier device work outside this timing interval.
        synchronize(device)
        start = time.perf_counter()
        text = row["prompt"]
        if cfg["generator"].get("chat", True):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
            device
        )
        length = inputs.input_ids.shape[1]
        if length + budget > model.config.max_position_embeddings:
            raise ValueError(
                "Prompt plus generation budget exceeds context; do not silently truncate"
            )
        output = model.generate(**inputs, generation_config=generation)[
            0, length:
        ].tolist()
        # Wait for generation to finish before recording elapsed time.
        synchronize(device)
        continuation = tokenizer.decode(output, skip_special_tokens=True)
        # An EOS token at the budget boundary means generation stopped naturally.
        return {
            "id": row["id"],
            "prompt": row["prompt"],
            "continuation": continuation,
            "seconds": time.perf_counter() - start,
            "tokens": len(output),
            "hit_limit": len(output) == budget and output[-1] != tokenizer.eos_token_id,
        }

    for method in ["greedy", "beam", "nucleus"]:
        generation = GenerationConfig(
            **decoding_options(method),
            max_new_tokens=budget,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        for i in range(warmups):
            generate(prompts[i % len(prompts)], generation)
        # Sampling uses multiple seeds; deterministic methods need only one.
        seeds = cfg["seeds"] if method == "nucleus" else [cfg["seeds"][0]]
        for seed in seeds:
            set_seed(seed)  # Warmups must not consume the recorded sampling stream.
            with (out / f"{method}_seed{seed}.jsonl").open("w", encoding="utf-8") as f:
                for i, row in enumerate(prompts):
                    result = {
                        **generate(row, generation),
                        "method": method,
                        "seed": seed,
                    }
                    # Flush each record so progress survives interruption.
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{method}, seed {seed}: {i+1}/{len(prompts)}", flush=True)
    settings["status"] = "complete"
    save_json(out / "settings.json", settings)
    print(f"Finished. Next: python evaluate.py --results {out}")


if __name__ == "__main__":
    main()
