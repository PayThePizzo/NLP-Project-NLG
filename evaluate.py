"""Summarize generation diagnostics and prepare/read a blinded quality-rating sheet."""

import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st
from io_utils import read_jsonl, save_json, write_csv
from metrics import words, trigrams, repetition, diversity


def evaluate(folder):
    """Summarize generated outputs and prepare or read human ratings.

    The results directory is checked for a completed run and consistent
    prompts, methods, and seeds. If neither rating file exists, this function
    creates a blinded ``human_ratings.csv`` and its matching ``private_key.json``
    using up to 30 prompts. It validates existing rating entries, calculates
    per-method generation and human-rating metrics, writes
    ``generation_results.csv``, and returns those summaries.

    Args:
        folder (str | pathlib.Path): Results directory containing
            ``settings.json`` and one or more ``*_seed*.jsonl`` generation
            files. The settings file must have ``status`` set to
            ``"complete"`` and include ``prompt_ids`` and ``quick_check``.
            Generation records must include ``id``, ``prompt``,
            ``continuation``, ``method``, ``seed``, ``seconds``, and
            ``hit_limit``.

    Returns:
        list[dict[str, Any]]: One summary dictionary per method, containing
        prompt and seed counts, the quick-check flag, mean generation time,
        word count and repetition, standard deviations across seed means,
        trigram diversity, token-limit and empty-output measures, and human
        relevance/coherence means and rated counts.

    Warns:
        ``private_key.json`` maps blinded rating item IDs to methods, prompt
        IDs, and responses; keep it private from raters. Existing ratings are
        preserved on reruns. If either rating file exists, both must remain
        present. Changing the evaluated outputs requires a fresh results
        directory.

    Raises:
        ValueError: If the run is incomplete, prompt IDs differ from the
            settings or between methods, a file mixes methods or seeds, a
            method/seed pair is duplicated, a generation file is empty or has
            duplicate IDs, no outputs are found, the rating files are
            inconsistent, outputs or rating rows have been changed, or a
            non-blank rating is not an integer from 1 to 5.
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

    # Load the settings file to check for completion and retrieve prompt IDs.
    settings = json.loads((folder / "settings.json").read_text())

    # Check that the run is marked as complete in the settings file.
    if settings["status"] != "complete":
        raise ValueError("Run is incomplete")

    # Keep each seed as an independent run within its generation method.
    runs_by_method = {}
    expected_prompts = None

    # For each generation file matching the pattern *_seed*.jsonl, read the records and validate their consistency.
    for path in sorted(folder.glob("*_seed*.jsonl")):
        # Read the JSON Lines file
        rows = read_jsonl(path)
        # Extract the prompt IDs
        prompts = {row["id"]: row["prompt"] for row in rows}

        # Check that the prompt IDs match those specified in the settings file.
        if sorted(prompts) != sorted(settings["prompt_ids"]):
            raise ValueError("Missing or extra prompt IDs")

        # Matching IDs alone is insufficient if prompt text changed between runs.
        if expected_prompts is not None and prompts != expected_prompts:
            raise ValueError("Methods must receive identical prompts")

        # Get the expected prompts from the first file for comparison with subsequent files.
        expected_prompts = prompts
        method = rows[0]["method"]
        seed = rows[0]["seed"]

        # Check that all records in the file have the same method and seed.
        if any(row["method"] != method or row["seed"] != seed for row in rows):
            raise ValueError("Use one file per method and seed")

        # Group the runs by method and seed, ensuring that each method has unique seeds and that no duplicates exist.
        runs = runs_by_method.setdefault(method, [])

        # A method may have several seeds, but each seed must identify one run.
        if any(run[0]["seed"] == seed for run in runs):
            raise ValueError("Duplicate run seed")

        runs.append(rows)

    # If no generated outputs were found in the results directory, raise an error.
    if not runs_by_method:
        raise ValueError("No generated outputs found")

    # Create the rating sheet once. Later evaluations preserve all entered ratings.
    rating_path = folder / "human_ratings.csv"
    key_path = folder / "private_key.json"

    # If neither the rating sheet nor the private key exists, create a new blinded rating sheet and its corresponding private key.
    if not rating_path.exists() and not key_path.exists():
        # Use a fixed sample and the lowest seed so the rating set is reproducible.
        sampled_prompt_ids = random.Random(42).sample(
            sorted(expected_prompts), min(30, len(expected_prompts))
        )
        rating_items = []

        for method, runs in sorted(runs_by_method.items()):
            primary = min(runs, key=lambda run: run[0]["seed"])

            for row in primary:
                if row["id"] in sampled_prompt_ids:
                    rating_items.append((method, row))

        # Shuffle the combined items so raters cannot infer method from ordering.
        random.Random(42).shuffle(rating_items)
        private_key, rating_rows = {}, []

        # For each item in the shuffled list
        for i, (method, row) in enumerate(rating_items):
            # Create a unique item ID with zero-padded numbering.
            item = f"R{i:03d}"

            # Store the method mapping separate from the sheet shown to raters.
            private_key[item] = {
                "method": method,
                "prompt_id": row["id"],
                "response": row["continuation"],
            }

            # Prepare the rating row with empty fields for human ratings.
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

    # Ratings and their private mapping must be kept together for validation.
    if not rating_path.exists() or not key_path.exists():
        raise ValueError("Both rating sheet and private key must be present")

    # Load the private key to validate existing ratings against the current outputs.
    private_key = json.loads(key_path.read_text())
    # Compare against the same primary run used when the rating sheet was created.
    current_outputs = {}

    # For each method
    for method, runs in runs_by_method.items():
        # Find the primary run with the lowest seed for consistency in validation.
        primary_run = min(runs, key=lambda run: run[0]["seed"])
        # Store the current outputs for each method, mapping prompt IDs to their corresponding continuations.
        current_outputs[method] = {
            row["id"]: row["continuation"] for row in primary_run
        }

    # Calculate the expected number of ratings based on the number of methods and the number of sampled prompts (up to 30).
    expected_rating_count = len(runs_by_method) * min(30, len(expected_prompts))

    # Validate that the number of items in the private key matches the expected count based on the number of methods and sampled prompts.
    if len(private_key) != expected_rating_count:
        raise ValueError(
            "Methods or outputs changed; use a fresh results directory for new ratings"
        )

    # Reject stale keys if a method's primary-seed response has changed.
    for info in private_key.values():
        # Get the current outputs for the method specified in the private key.
        method_outputs = current_outputs.get(info["method"], {})
        current_response = method_outputs.get(info["prompt_id"])

        # If the current response does not match the stored response in the private key
        if current_response != info["response"]:
            # Raise an error indicating that methods or outputs have changed and a fresh results directory is needed for new ratings.
            raise ValueError(
                "Methods or outputs changed; use a fresh results directory for new ratings"
            )

    # Require exactly one rating row for each blinded item.
    with rating_path.open(encoding="utf-8", newline="") as f:
        rating_rows = list(csv.DictReader(f))

    # Validate that the number of rating rows matches the number of items in the private key and that all item IDs are present without duplicates.
    if len(rating_rows) != len(private_key) or {
        row["item"] for row in rating_rows
    } != set(private_key):
        raise ValueError("Rating rows were removed or duplicated")

    human_scores = {}

    # Blank cells are unrated; only entered integer scores contribute to means.
    # Validate that the response text in the rating sheet matches the stored response in the private key and that any entered ratings are integers from 1 to 5.
    for row in rating_rows:
        info = private_key[row["item"]]

        if row["response"] != info["response"]:
            raise ValueError("Response text in rating sheet changed")

        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            if row[col].strip():
                value = int(row[col])

                if value not in range(1, 6):
                    raise ValueError("Use integer ratings from 1 to 5")

                method_scores = human_scores.setdefault(info["method"], {})
                method_scores.setdefault(col, []).append(value)

    summary = []

    # Average within each seed first, then summarize across seeds.
    for method, runs in sorted(runs_by_method.items()):
        row = {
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
            # Each seed contributes equally, regardless of record count.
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

        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            ratings_for_metric = human_scores.get(method, {}).get(col, [])
            row[col] = st.mean(ratings_for_metric) if ratings_for_metric else None
            row[col + "_rated_count"] = len(ratings_for_metric)

        summary.append(row)

    # The returned rows and CSV contain the same per-method summaries.
    write_csv(folder / "generation_results.csv", summary)
    print(f"Saved generation_results.csv and human_ratings.csv in {folder}")

    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results/full")
    evaluate(p.parse_args().results)
