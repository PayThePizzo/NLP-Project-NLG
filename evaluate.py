"""Validate, summarize, and collect human ratings for generation runs.

The evaluator checks completed-run metadata and generation records, creates or
validates a blinded rating sheet and private mapping, then aggregates automatic
and human metrics into a generator-by-decoding-strategy CSV.
"""

import csv
import json
from pathlib import Path
import random
import statistics as st
from cli import build_evaluate_parser
from io_utils import read_jsonl, save_json, write_csv
from metrics import words, trigrams, repetition, diversity
from logger import get_logger, setup_logging, update_log_file

log = get_logger("evaluate")


def evaluate(folder):
    """Summarize generated outputs by generator and method, and manage ratings.

    The results directory is checked for a completed run and consistent
    prompts, methods, and seeds. If neither rating file exists, this function
    creates a blinded ``human_ratings.csv`` and its matching ``private_key.json``
    using up to 30 prompts per generator/method pair. It validates existing
    rating entries, calculates
    per-generator/method generation and human-rating metrics, writes
    ``generation_results.csv``, and returns those summaries.

    Args:
        folder (str | pathlib.Path): Results directory containing
            ``settings.json`` and one or more ``*_seed*.jsonl`` generation
            files. The settings file must have ``status`` set to
            ``"complete"`` and include ``prompt_ids`` and ``quick_check``.
            Generation records must include ``id``, ``prompt``,
            ``continuation``, ``generator``, ``method``, ``seed``,
            ``seconds``, and ``hit_limit``.

    Returns:
        list[dict[str, Any]]: One summary dictionary per generator/method pair,
        containing prompt and seed counts, the quick-check flag, mean
        generation time, word count and repetition, standard deviations across
        seed means, trigram diversity, token-limit and empty-output measures,
        and human relevance/coherence means and rated counts.

    Warns:
        ``private_key.json`` maps blinded rating item IDs to generators,
        methods, prompt IDs, and responses; keep it private from raters.
        Existing ratings are preserved on reruns. If either rating file
        exists, both must remain present. Changing the evaluated outputs
        requires a fresh results directory.

    Raises:
        ValueError: If the run is incomplete, prompt IDs differ from the
            settings or between files, a file mixes generators, methods, or
            seeds, a generator/method/seed combination is duplicated, a
            generation file is empty or has duplicate IDs, no outputs are
            found, the rating files are inconsistent, outputs or rating rows
            have been changed, or a non-blank rating is not an integer from 1
            to 5.
        FileNotFoundError: If a required input file is missing.
        json.JSONDecodeError: If a JSON settings, key, or generation record
            cannot be decoded.
        KeyError: If settings, generation records, or rating rows lack a
            required field.
        OSError: If an input or output file cannot be read or written.
        TypeError: If ``folder`` cannot be converted to a path.
    """
    # Convert the input folder to a Path object for consistent path handling.
    folder = Path(folder)
    log.info("🚀 Starting evaluation for %s", folder)

    # Load the settings file to check for completion and retrieve prompt IDs.
    settings = json.loads((folder / "settings.json").read_text())
    log.debug("📋 Loaded run settings: status=%s quick_check=%s", settings["status"], settings["quick_check"])

    update_log_file(folder)
    log.set_context(task="eval")
    log.debug(
        "Evaluation inputs settings=%s expected_prompt_count=%d",
        folder / "settings.json",
        len(settings["prompt_ids"]),
    )

    # Check that the run is marked as complete in the settings file.
    if settings["status"] != "complete":
        log.error("❌ Cannot evaluate incomplete run: status=%s", settings["status"])
        raise ValueError("Run is incomplete")

    # Initialize a dictionary to group runs by (generator, method) pairs 
    # and a variable to hold the expected prompts.
    runs_by_pair = {}
    expected_prompts = None

    # Iterate over all JSONL files in the folder that match the pattern "*_seed*.jsonl".
    for path in sorted(folder.glob("*_seed*.jsonl")):
        log.debug("📂 Loading generation file %s", path.name)
        # Read the JSONL file and extract the prompts into a dictionary keyed by prompt ID.
        rows = read_jsonl(path)
        prompts = {row["id"]: row["prompt"] for row in rows}

        # Validate that the prompts in the file match the expected prompt IDs from the settings.
        if sorted(prompts) != sorted(settings["prompt_ids"]):
            log.error("❌ Prompt IDs do not match settings in %s", path.name)
            raise ValueError("Missing or extra prompt IDs")

        # Validate that all files have identical prompts; if not, raise an error.
        if expected_prompts is not None and prompts != expected_prompts:
            log.error("❌ Inconsistent prompts across generation files")
            raise ValueError("Generators and methods must receive identical prompts")

        # Store the prompts for validation in subsequent iterations.
        expected_prompts = prompts
        generator = rows[0]["generator"]
        method = rows[0]["method"]
        seed = rows[0]["seed"]

        # Validate that all rows in the file have the same generator, method, and seed; if not, raise an error.
        if any(
            row["generator"] != generator
            or row["method"] != method
            or row["seed"] != seed
            for row in rows
        ):
            log.error("❌ Mixed generator, method, or seed values in %s", path.name)
            raise ValueError("Use one file per generator, method, and seed")

        # Validate that all prompt IDs in the file are unique; if not, raise an error.
        pair = (generator, method)
        runs = runs_by_pair.setdefault(pair, [])

        if any(run[0]["seed"] == seed for run in runs):
            log.error("❌ Duplicate seed %s for %s/%s", seed, generator, method)
            raise ValueError("Duplicate run seed")

        runs.append(rows)
        log.debug(
            "✅ Loaded %s: generator=%s method=%s seed=%s records=%d",
            path.name,
            generator,
            method,
            seed,
            len(rows),
        )

    if not runs_by_pair:
        log.error("❌ No generated outputs found in %s", folder)
        raise ValueError("No generated outputs found")

    log.info("📊 Loaded %d generator/method pairs", len(runs_by_pair))
    for (generator, method), runs in sorted(runs_by_pair.items()):
        log.info(
            "🧪 Pair %s/%s: seeds=%d prompts=%d",
            generator,
            method,
            len(runs),
            len(runs[0]),
        )
        log.debug(
            "Pair run detail generator=%s method=%s seeds=%s",
            generator,
            method,
            [run[0]["seed"] for run in runs],
        )

    # Create the rating sheet once. Later evaluations preserve all entered ratings.
    rating_path = folder / "human_ratings.csv"
    key_path = folder / "private_key.json"

    # If neither the rating sheet nor the private key exists, 
    # create them by sampling up to 30 prompts and generating blinded items for human evaluation.
    if not rating_path.exists() and not key_path.exists():
        log.info("📝 Creating blinded rating artifacts")
        sampled_prompt_ids = random.Random(42).sample(
            sorted(expected_prompts), min(30, len(expected_prompts))
        )
        log.debug("🎲 Selected %d prompts for human ratings", len(sampled_prompt_ids))
        rating_items = []

        for (generator, method), runs in sorted(runs_by_pair.items()):
            primary = min(runs, key=lambda run: run[0]["seed"])

            for row in primary:
                if row["id"] in sampled_prompt_ids:
                    rating_items.append((generator, method, row))

        random.Random(42).shuffle(rating_items)
        log.debug(
            "Prepared blinded rating items prompts=%d pairs=%d items=%d",
            len(sampled_prompt_ids),
            len(runs_by_pair),
            len(rating_items),
        )
        private_key, rating_rows = {}, []

        for i, (generator, method, row) in enumerate(rating_items):
            
            item = f"R{i:03d}"

            private_key[item] = {
                "generator": generator,
                "method": method,
                "prompt_id": row["id"],
                "response": row["continuation"],
            }

            rating_rows.append(
                {
                    "item": item,
                    "prompt": row["prompt"],
                    "response": row["continuation"],
                    "relevance_1_to_5": "",
                    "coherence_1_to_5": "",
                }
            )

        write_csv(rating_path, rating_rows)
        save_json(key_path, private_key)

        log.info("✅ Created blinded human_ratings.csv (%d items)", len(rating_rows))
    else:
        log.info("📋 Existing human rating artifacts found; validating against outputs")

    # Ratings and their private mapping must be kept together for validation.
    if not rating_path.exists() or not key_path.exists():
        log.error("❌ Both human_ratings.csv and private_key.json must be present")
        raise ValueError("Both rating sheet and private key must be present")

    # Load the private key to validate existing ratings against the current outputs.
    private_key = json.loads(key_path.read_text())
    log.debug("Loaded private rating key items=%d", len(private_key))
    # Compare against the same primary run used when the rating sheet was created.
    current_outputs = {}

    for pair, runs in runs_by_pair.items():
        primary_run = min(runs, key=lambda run: run[0]["seed"])
        current_outputs[pair] = {
            row["id"]: row["continuation"] for row in primary_run
        }

    expected_rating_count = len(runs_by_pair) * min(30, len(expected_prompts))

    if len(private_key) != expected_rating_count:
        log.error(
            "❌ Rating key mismatch: expected=%d actual=%d",
            expected_rating_count,
            len(private_key),
        )
        raise ValueError(
            "Generators, methods, or outputs changed; use a fresh results directory for new ratings"
        )

    for item, info in private_key.items():
        pair = (info["generator"], info["method"])
        pair_outputs = current_outputs.get(pair, {})
        current_response = pair_outputs.get(info["prompt_id"])

        if current_response != info["response"]:
            log.error("❌ Stored rating response changed for item %s", item)
            raise ValueError(
                "Generators, methods, or outputs changed; use a fresh results directory for new ratings"
            )
    log.debug("Validated private rating key against current outputs")

    # Require exactly one rating row for each blinded item.
    with rating_path.open(encoding="utf-8", newline="") as f:
        rating_rows = list(csv.DictReader(f))

    # Validate that the number of rating rows matches the number of items in the private key and that all item IDs are present without duplicates.
    if len(rating_rows) != len(private_key) or {
        row["item"] for row in rating_rows
    } != set(private_key):
        log.error("❌ Rating rows removed or duplicated")
        raise ValueError("Rating rows were removed or duplicated")

    human_scores = {}
    blank_ratings = {"relevance_1_to_5": 0, "coherence_1_to_5": 0}

    # Blank cells are unrated; only entered integer scores contribute to means.
    # Validate that the response text in the rating sheet matches the stored response in the private key and that any entered ratings are integers from 1 to 5.
    for row in rating_rows:
        info = private_key[row["item"]]

        if row["response"] != info["response"]:
            log.error("❌ Rating response text changed for item %s", row["item"])
            raise ValueError("Response text in rating sheet changed")

        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            if row[col].strip():
                value = int(row[col])

                if value not in range(1, 6):
                    log.error("❌ Invalid rating in %s for item %s: %r", col, row["item"], row[col])
                    raise ValueError("Use integer ratings from 1 to 5")

                pair = (info["generator"], info["method"])
                pair_scores = human_scores.setdefault(pair, {})
                pair_scores.setdefault(col, []).append(value)
            else:
                blank_ratings[col] += 1

    log.debug(
        "Validated rating rows=%d blank_relevance=%d blank_coherence=%d",
        len(rating_rows),
        blank_ratings["relevance_1_to_5"],
        blank_ratings["coherence_1_to_5"],
    )

    for col in ["relevance_1_to_5", "coherence_1_to_5"]:
        rated_count = sum(
            len(scores_by_metric.get(col, []))
            for scores_by_metric in human_scores.values()
        )
        log.info("⭐ %s: %d ratings entered", col, rated_count)

    summary = []

    for (generator, method), runs in sorted(runs_by_pair.items()):
        log.set_context(task="eval", model=generator, method=method)

        row = {
            "generator": generator,
            "method": method,
            "prompts": len(runs[0]),
            "seeds": len(runs),
            "quick_check": settings["quick_check"],
        }

        metric_functions = [
            ("seconds", lambda record: record["seconds"]),
            ("words", lambda record: len(words(record["continuation"]))),
            ("repetition", lambda record: repetition(record["continuation"])),
        ]
        for name, measure in metric_functions:
            seed_means = [st.mean(measure(record) for record in run) for run in runs]
            row[name] = st.mean(seed_means)
            row[name + "_seed_sd"] = (
                st.stdev(seed_means) if len(seed_means) > 1 else None
            )

        row["diversity"] = diversity(runs)
        hit_limit_values = (
            record["hit_limit"] for run in runs for record in run
        )
        row["hit_token_limit_fraction"] = st.mean(hit_limit_values)
        row["empty_outputs"] = sum(
            not record["continuation"].strip()
            for run in runs
            for record in run
        )
        log.debug(
            "Automatic metrics generator=%s method=%s prompts=%d seeds=%d diversity=%s hit_limit_fraction=%.3f empty=%d",
            generator,
            method,
            row["prompts"],
            row["seeds"],
            row["diversity"],
            row["hit_token_limit_fraction"],
            row["empty_outputs"],
        )

        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            ratings_for_metric = human_scores.get((generator, method), {}).get(col, [])
            row[col] = st.mean(ratings_for_metric) if ratings_for_metric else None
            row[col + "_rated_count"] = len(ratings_for_metric)
            if not ratings_for_metric:
                log.warning(
                    "⚠️ No human ratings entered for %s/%s %s",
                    generator,
                    method,
                    col,
                )

        # Format the diversity value to three decimal places if it is not None; otherwise, use "n/a".
        div_str = (
            f"{row['diversity']:.3f}" if row["diversity"] is not None else "n/a"
        )

        log.info(
            "📈 Summary %s/%s | words=%.1f rep=%.3f div=%s empty=%d",
            generator,
            method,
            row["words"],
            row["repetition"],
            div_str,
            row["empty_outputs"],
        )

        summary.append(row)

    log.clear_context()
    # The returned rows and CSV contain the same per-method summaries.
    write_csv(folder / "generation_results.csv", summary)
    log.info("🏁 Saved generation_results.csv and human_ratings.csv in %s", folder)

    return summary


if __name__ == "__main__":
    p = build_evaluate_parser(description=__doc__)
    args = p.parse_args()
    setup_logging(debug=args.debug)
    try:
        evaluate(args.results)
    except Exception as error:
        log.error("❌ Evaluation failed: %s", error)
        raise