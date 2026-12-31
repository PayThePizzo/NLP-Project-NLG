"""Run the two-track language-model evaluation experiment.

The pipeline scores original-text documents with pooled causal-language-model
loss, then generates stories from the same prompt set with every configured
generator and decoding strategy. It writes run metadata, per-model perplexity,
and per-generator/strategy/seed JSONL records for the separate evaluator.
"""

import gc
import json
import math
import platform
from pathlib import Path
import time
from cli import build_run_parser
from io_utils import file_hash, read_jsonl, save_json, write_csv
from decoders import DECODING_METHODS, decoding_options
from logger import get_logger, setup_logging, update_log_file

log = get_logger("run")

ROOT = Path(__file__).resolve().parent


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

    # Validate the stride parameter and initialize scoring variables.
    if not 1 <= stride < context:
        raise ValueError("Require 1 <= stride < context")

    log.debug(
        "Scoring document tokens=%d context=%d stride=%d expected_targets=%d",
        len(ids),
        context,
        stride,
        max(0, len(ids) - 1),
    )
    total_nll, count, previous_end = 0.0, 0, 0

    # Use inference mode to avoid gradient computation and reduce memory usage.
    with torch.inference_mode():
        # For each window start
        for start in range(0, len(ids), stride):
            # Determine the end of the current window, ensuring it does not exceed the sequence length.
            end = min(start + context, len(ids))
            # Determine the first target token in this window that has not been scored yet.
            first = max(previous_end, start + 1)
            
            # Only score if there are unscored targets in this window.
            if first < end:
                # Create a tensor for the current window of token IDs and move it to the specified device.
                chunk = torch.tensor([ids[start:end]], device=device)
                # Compute the model's logits for the current window without using cached states.
                logits = model(input_ids=chunk, use_cache=False).logits
                # The logit at position j-1 predicts token j; exclude earlier targets.
                prediction = logits[:, first - start - 1 : -1, :].float()
                # The target tokens for this window are the unscored tokens starting from 'first' to 'end'.
                target = chunk[:, first - start :]
                # Compute the cross-entropy loss for the predicted tokens against the target tokens, summing over all positions without reduction.
                loss = torch.nn.functional.cross_entropy(
                    prediction.reshape(-1, prediction.shape[-1]),
                    target.reshape(-1),
                    reduction="none",
                )
                # Accumulate the total negative log-likelihood and the count of scored tokens.
                total_nll += loss.cpu().double().sum().item()
                # Update the count of scored tokens and the previous end position for the next window.
                count += target.numel()
            
            # Update the previous_end to the current end for the next iteration.
            previous_end = end
            
            # Break the loop if the end of the current window reaches the end of the sequence.
            if end == len(ids):
                break

    # Ensure that the total number of scored tokens matches the expected count, 
    # which is the maximum of zero and the length of the input sequence minus one. 
    # This assertion checks for any missing or duplicated targets in the scoring process.    
    assert count == max(0, len(ids) - 1), "Missing or duplicated targets"

    log.debug("Scored document targets=%d total_nll=%.4f", count, total_nll)
    return total_nll, count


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

    pass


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

    # Validate the model specification and prepare loading options.
    options = {
        "revision": spec["revision"], 
        "cache_dir": str(cache)
    }
    log.debug(
        "Loading model=%s revision=%s device=%s dtype=float32 cache=%s",
        spec["model"],
        spec["revision"],
        device,
        cache,
    )
    # Load the tokenizer and model from the Hugging Face repository, 
    # applying the specified revision and cache directory. 
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], **options)
    log.debug(
        "Tokenizer loaded for model=%s vocab_size=%s",
        spec["model"],
        getattr(tokenizer, "vocab_size", "unknown"),
    )

    # Load the model, convert it to float32, move it to the specified device, and set it to evaluation mode.
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["model"], torch_dtype=torch.float32, **options
        )
        .to(device)
        .eval()
    )

    log.debug(
        "Model ready model=%s context=%s parameters=%d",
        spec["model"],
        getattr(model.config, "max_position_embeddings", "unknown"),
        sum(parameter.numel() for parameter in model.parameters()),
    )
    return tokenizer, model


def main():
    """Run language-model scoring and text generation for configured models.

    Command-line options select the configuration file, output directory,
    compute device, and optional quick-check mode. The function loads the test
    data and configured language models and generators, writes one perplexity
    result per language model and generation records per generator, decoding
    method, and seed, then marks the run complete.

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
    p = build_run_parser(description=__doc__)
    a = p.parse_args()

    # Load the configuration. 
    cfg = json.loads((ROOT / a.config).read_text())
    # Determine the output directory based on the provided arguments. 
    out = ROOT / (a.output or ("results/quick" if a.quick else "results/full"))

    # If the output directory already exists, an error is raised to prevent overwriting existing results.
    if out.exists():
        p.error("Result directory already exists; choose a new --output")

    import torch
    import transformers
    from transformers import GenerationConfig, set_seed

    # Set the number of threads for PyTorch to 2 to limit CPU usage during model inference.
    torch.set_num_threads(2)
    # Determine the device to use for model inference based on the command-line argument and availability of CUDA or MPS. 
    device = a.device
    
    # If "auto" is specified, it will choose CUDA if available, otherwise MPS if available, and default to CPU if neither is available.
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )

    # Load the input documents and prompts from JSON Lines files.
    documents = read_jsonl(ROOT / "data/lm_test.jsonl")
    prompts = read_jsonl(ROOT / "data/creative_test.jsonl")

    # If the quick-check mode is enabled, only a small slice of the documents and prompts is used to 
    # verify that the pipeline executes correctly without running the full experiment.
    if a.quick:
        # A small slice and short generation budget verify the pipeline only.
        documents, prompts = documents[:2], prompts[:2]
    
    # Set the generation budget and warmup iterations based on whether quick-check mode is enabled.
    budget, warmups = (16, 1) if a.quick else (cfg["max_new_tokens"], cfg["warmups"])

    # Create the output directory, including any necessary parent directories. If the directory already exists, no error is raised due to exist_ok=True.    
    out.mkdir(parents=True)
    setup_logging(debug=a.debug, log_dir=out)
    log.info(
        "🚀 Starting run | output=%s device=%s quick=%s budget=%d warmups=%d docs=%d prompts=%d",
        out,
        device,
        a.quick,
        budget,
        warmups,
        len(documents),
        len(prompts),
    )
    log.debug(
        "Run plan config=%s requested_device=%s language_models=%d generators=%d strategies=%s seeds=%s",
        ROOT / a.config,
        a.device,
        len(cfg["language_models"]),
        len(cfg.get("generators", [])),
        DECODING_METHODS,
        cfg["seeds"],
    )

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
    # Save the initial settings to a JSON file in the output directory. 
    # This allows for tracking the configuration and state of the experiment, even if it is interrupted or fails before completion.
    save_json(out / "settings.json", settings)

    # =============================================================================
    # EVALUATION 1: ORIGINAL text. One PPL per model, not per decoding method.
    # =============================================================================
    lm_results = []
    
    # For each language model specified in the configuration
    for spec in cfg["language_models"]:
        log.set_context(task="ppl", model=spec["name"])
        log.info("📥 Loading PPL model %s", spec["model"])

        # Load the tokenizer and model for the specified language model
        tokenizer, model = load(spec, device, ROOT / ".cache")

        # Ensure that the model's context window is at least 1024 tokens. 
        if model.config.max_position_embeddings < 1024:
            # If the model's maximum position embeddings are less than 1024, a ValueError is raised.
            log.error(
                "❌ PPL model %s context window is too small: %d",
                spec["name"],
                model.config.max_position_embeddings,
            )
            raise ValueError("This protocol requires a context window of at least 1024")

        nll, tokens = 0.0, 0
        
        # For each document in the loaded documents
        for i, row in enumerate(documents):
            # Concatenate the prompt and reference text, then tokenize the result.
            ids = tokenizer.encode(
                row["prompt"] + " " + row["reference"],
                add_special_tokens=False,
                verbose=False,
            )

            # If quick-check mode is enabled, only the first 128 tokens are used for scoring to speed up execution.
            if a.quick:
                ids = ids[:128]

            log.debug(
                "Prepared PPL document %d/%d id=%s tokens=%d",
                i + 1,
                len(documents),
                row["id"],
                len(ids),
            )
            # The token IDs are then scored using the score_document function, 
            # which computes the negative log-likelihood (NLL) and counts the number of scored tokens.
            loss, n = score_document(model, ids, device)

            # Pool token losses before exponentiating; do not average document PPLs.
            nll, tokens = nll + loss, tokens + n
            log.info("PPL %s: %d/%d", spec["name"], i + 1, len(documents))

        ppl = math.exp(nll / tokens)
        log.info("✅ PPL done | model=%s ppl=%.4f tokens=%d", spec["name"], ppl, tokens)
        # Append the results for the current model.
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
        # Write the language model results to a CSV file in the output directory.
        write_csv(out / "lm_results.csv", lm_results)

        # Release each model before loading the next one.
        del model, tokenizer
        # Explicitly call the garbage collector to free up memory used by the model and tokenizer.
        gc.collect()

    # =============================================================================
    # EVALUATION 2: enerate stories from the SAME prompts under each decoder.
    # =============================================================================
    # Validate that the configuration contains a non-empty list of generators.
    if not cfg.get("generators"):
        raise ValueError("config['generators'] must be a non-empty list")

    # Validate that each generator specification contains a unique name and does not include path separators.
    gen_names = [spec["name"] for spec in cfg["generators"]]

    # Check for uniqueness of generator names by comparing the length of the list of names to the length of the set of names (which removes duplicates). If they are not equal, a ValueError is raised.
    if len(gen_names) != len(set(gen_names)):
        raise ValueError("Generator names in config['generators'] must be unique")

    # Check for path separators in generator names. If any name contains a forward slash or backslash, a ValueError is raised.
    if any("/" in name or "\\" in name for name in gen_names):
        raise ValueError("Generator names must not contain path separators")

    # For each generator specification in the configuration
    for spec in cfg["generators"]:
        # Validate that the generator specification contains a "name" key. 
        # If not, a KeyError is raised.
        gen_name = spec["name"]
        use_chat = spec.get("chat", True)

        log.set_context(task="gen", model=gen_name)
        log.info("📥 Loading generator %s (chat=%s)", spec["model"], use_chat)

        # Load the tokenizer and model for the specified generator. 
        # The model is loaded from the Hugging Face repository using 
        # the provided specification, and it is moved to the 
        # specified device (CPU, CUDA, or MPS). 
        # The tokenizer is also loaded to handle text encoding and decoding.
        tokenizer, model = load(spec, device, ROOT / ".cache")

        # Validate that if the generator is set to use chat mode, 
        # the tokenizer must have a chat template defined.
        if use_chat and not tokenizer.chat_template:
            raise ValueError(
                f"Set chat=false for generator '{gen_name}' (base LM without a chat template)"
            )
        log.debug(
            "Generator ready name=%s chat=%s has_chat_template=%s prompts=%d context=%s",
            gen_name,
            use_chat,
            bool(tokenizer.chat_template),
            len(prompts),
            getattr(model.config, "max_position_embeddings", "unknown"),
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
            # Keep the device synchronized before starting the timer to ensure 
            # accurate measurement of the generation time.
            synchronize(device)

            # Start the timer to measure the elapsed time for the generation process.
            start = time.perf_counter()
            # Extract the prompt text from the input row, 
            # which is expected to contain an "id" and a "prompt" key.
            text = row["prompt"]

            # If the generator is set to use chat mode, 
            # the prompt text is formatted using the tokenizer's chat template.
            if use_chat:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )

            # Tokenize the prompt text without adding special tokens,
            # and move the resulting tensors to the specified device.
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
                device
            )
            # Length of the tokenized input is calculated to ensure that 
            # the total length of the prompt plus the generation budget 
            # does not exceed the model's maximum position embeddings.
            length = inputs.input_ids.shape[1]
            log.debug(
                "Tokenized prompt id=%s input_tokens=%d generation_budget=%d",
                row["id"],
                length,
                budget,
            )

            # If it does, a ValueError is raised to prevent silent truncation of the input.
            if length + budget > model.config.max_position_embeddings:
                raise ValueError(
                    "Prompt plus generation budget exceeds context; do not silently truncate"
                )

            # Generate the continuation using the model's generate method, 
            # starting from the specified length to capture only the newly generated tokens. 
            # The output is converted to a list of token IDs.
            output = model.generate(**inputs, generation_config=generation)[
                0, length:
            ].tolist()

            # Wait for generation to finish before recording elapsed time.
            synchronize(device)
            
            # Decode the generated token IDs into a string, skipping any special tokens that may be present in the output.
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

        # For each decoding method
        for method in DECODING_METHODS:
            options = decoding_options(method)
            log.debug(
                "Preparing strategy=%s options=%s sampling=%s",
                method,
                options,
                options["do_sample"],
            )
            # Generate a GenerationConfig object with the specified decoding method, 
            # maximum new tokens, and other relevant parameters.
            generation = GenerationConfig(
                **options,
                max_new_tokens=budget,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

            log.set_context(task="warmup", model=gen_name, method=method)
            # For each warmup iteration, generate a continuation for the prompts to prime the model and stabilize performance.
            for i in range(warmups):
                log.debug("Warmup %d/%d", i + 1, warmups)
                generate(prompts[i % len(prompts)], generation)

            # Sampling uses multiple seeds; deterministic methods need only one.
            seeds = cfg["seeds"] if options["do_sample"] else [cfg["seeds"][0]]
            log.debug("Strategy seed plan method=%s seeds=%s", method, seeds)

            # For each seed
            for seed in seeds:
                log.set_context(
                    task="gen", model=gen_name, method=method, seed=seed
                )

                # Set the random seed for reproducibility.
                set_seed(seed)

                # With the output file opened for writing in UTF-8 encoding, 
                with (out / f"{gen_name}__{method}_seed{seed}.jsonl").open("w", encoding="utf-8") as f:
                    # For each prompt
                    for i, row in enumerate(prompts):
                        # Generate a continuation for the current prompt using the specified generation configuration.
                        result = {
                            **generate(row, generation),
                            "generator": gen_name,
                            "method": method,
                            "seed": seed,
                        }

                        # Write the result as a JSON line to the output file, 
                        # ensuring that non-ASCII characters are preserved.
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f.flush()

                        log.info(
                            "%s | %s, seed %d: %d/%d",
                            gen_name,
                            method,
                            seed,
                            i + 1,
                            len(prompts),
                        )
                        log.debug(
                            "id=%s tokens=%d sec=%.2f hit_limit=%s",
                            result["id"],
                            result["tokens"],
                            result["seconds"],
                            result["hit_limit"],
                        )

        del model, tokenizer
        gc.collect()
        log.debug("Released generator model resources name=%s", gen_name)

    log.clear_context()
    # Mark the settings as complete and save them to the output directory
    settings["status"] = "complete"
    # Save the final settings to a JSON file in the output directory, indicating that the experiment has finished successfully.
    save_json(out / "settings.json", settings)
    log.debug("Run completed settings_path=%s", out / "settings.json")
    log.info("🏁 Finished. Next: python evaluate.py --results %s", out)


if __name__ == "__main__":
    main()
