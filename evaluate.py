"""Summarize generation diagnostics and prepare/read a blinded quality-rating sheet."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import re
import statistics as st
from run import read_jsonl, save_json, write_csv


def words(text):
    """Split text into lowercase word tokens.

    Words are matched with a Unicode-aware regular expression; internal straight
    and curly apostrophes are kept as part of a token.

    Args:
        text (str): Text to tokenize.

    Returns:
        list[str]: Lowercase word tokens in their original order.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    normalized_text = text.lower()

    # Keep straight and curly apostrophes inside contractions.
    word_pattern = r"\b\w+(?:['’]\w+)*\b"

    return re.findall(word_pattern, normalized_text)


def trigrams(text):
    """Create consecutive three-word token sequences from text.

    The text is first tokenized by :func:`words`, then each overlapping window
    of three tokens is returned.

    Args:
        text (str): Text from which to create word trigrams.

    Returns:
        list[tuple[str, str, str]]: Ordered trigrams. Returns an empty list
        when fewer than three words are present.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    tokens = words(text)
    trigrams = []

    for start in range(len(tokens) - 2):
        # Advance by one token so adjacent trigram windows overlap.
        trigram = tuple(tokens[start : start + 3])
        trigrams.append(trigram)

    return trigrams


def repetition(text):
    """Measure repeated word trigrams in a text.

    The function counts the fraction of trigram positions that are duplicates:
    ``1 - (number of unique trigrams / number of trigram positions)``.

    Args:
        text (str): Text to measure.

    Returns:
        float: A value from ``0.0`` (no repeated trigrams) toward ``1.0``
        (all trigram positions share the same trigram). Returns ``0.0`` when
        the text has fewer than three words.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    # Count the number of trigram positions and the number of unique trigrams.
    trigram_list = trigrams(text)

    if not trigram_list:
        return 0.0

    # Use a set to count unique trigrams, then compute the repeated fraction.
    unique_trigrams = set(trigram_list)
    repeated_fraction = 1 - len(unique_trigrams) / len(trigram_list)

    return repeated_fraction


def diversity(runs):
    """Measure pairwise trigram-set diversity across generation runs.

    For each prompt ID in the first run, the function builds a set of
    continuation trigrams for every run. It computes the Jaccard distance for
    each pair of runs with non-empty trigram sets, then returns the mean of
    those distances.

    Args:
        runs (list[list[dict[str, Any]]]): Runs to compare. Each record must
            contain an ``"id"`` prompt identifier and a ``"continuation"``
            string.

    Returns:
        float | None: Mean Jaccard distance between comparable run outputs.
        Returns ``None`` if there are fewer than two runs or no prompt has
        non-empty trigram sets in a comparable pair.

    Warns:
        Records in every run should have the same prompt IDs. An ID from the
        first run that is absent from another run raises ``KeyError``.

    Raises:
        KeyError: If a record lacks ``"id"`` or ``"continuation"``, or a
            prompt ID from the first run is missing in another run.
        TypeError: If ``runs`` or its records do not have the expected
            list/dictionary structure, or a continuation is not a string.
    """
    if len(runs) < 2:
        return None

    # Cache each prompt's trigram set once for every run.
    trigrams_by_run = []

    for run in runs:
        # Build a dictionary mapping prompt IDs to their trigram sets.
        prompt_trigrams = {}

        for record in run:
            prompt_id = record["id"]
            continuation = record["continuation"]
            prompt_trigrams[prompt_id] = set(trigrams(continuation))

        trigrams_by_run.append(prompt_trigrams)

    distances = []
    # The first run defines which prompt IDs are compared across runs.
    prompt_ids = trigrams_by_run[0]

    # Compare every pair of runs for each prompt ID.
    for prompt_id in prompt_ids:
        for first_run, second_run in itertools.combinations(trigrams_by_run, 2):
            first_trigrams = first_run[prompt_id]
            second_trigrams = second_run[prompt_id]

            # Skip pairs where either run has no trigrams for this prompt.
            if not first_trigrams or not second_trigrams:
                continue

            # Jaccard distance is one minus the shared fraction of both sets.
            shared_trigrams = first_trigrams & second_trigrams
            all_trigrams = first_trigrams | second_trigrams
            distance = 1 - len(shared_trigrams) / len(all_trigrams)
            distances.append(distance)

    if not distances:
        return None
    return st.mean(distances)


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
    folder = Path(folder)

    # Only completed runs are eligible for evaluation.
    settings = json.loads((folder / "settings.json").read_text())
    if settings["status"] != "complete":
        raise ValueError("Run is incomplete")

    # Keep each seed as an independent run within its generation method.
    runs_by_method = {}
    expected_prompts = None

    for path in sorted(folder.glob("*_seed*.jsonl")):
        rows = read_jsonl(path)
        prompts = {row["id"]: row["prompt"] for row in rows}

        if sorted(prompts) != sorted(settings["prompt_ids"]):
            raise ValueError("Missing or extra prompt IDs")

        # Matching IDs alone is insufficient if prompt text changed between runs.
        if expected_prompts is not None and prompts != expected_prompts:
            raise ValueError("Methods must receive identical prompts")

        expected_prompts = prompts
        method = rows[0]["method"]
        seed = rows[0]["seed"]

        if any(row["method"] != method or row["seed"] != seed for row in rows):
            raise ValueError("Use one file per method and seed")

        runs = runs_by_method.setdefault(method, [])

        # A method may have several seeds, but each seed must identify one run.
        if any(run[0]["seed"] == seed for run in runs):
            raise ValueError("Duplicate run seed")

        runs.append(rows)

    if not runs_by_method:
        raise ValueError("No generated outputs found")

    # Create the rating sheet once. Later evaluations preserve all entered ratings.
    rating_path = folder / "human_ratings.csv"
    key_path = folder / "private_key.json"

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

        for i, (method, row) in enumerate(rating_items):
            item = f"R{i:03d}"
            # Keep the method mapping separate from the sheet shown to raters.
            private_key[item] = {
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

    # Ratings and their private mapping must be kept together for validation.
    if not rating_path.exists() or not key_path.exists():
        raise ValueError("Both rating sheet and private key must be present")

    private_key = json.loads(key_path.read_text())
    # Compare against the same primary run used when the rating sheet was created.
    current_outputs = {}
    for method, runs in runs_by_method.items():
        primary_run = min(runs, key=lambda run: run[0]["seed"])
        current_outputs[method] = {
            row["id"]: row["continuation"] for row in primary_run
        }

    expected_rating_count = len(runs_by_method) * min(30, len(expected_prompts))
    if len(private_key) != expected_rating_count:
        raise ValueError(
            "Methods or outputs changed; use a fresh results directory for new ratings"
        )

    # Reject stale keys if a method's primary-seed response has changed.
    for info in private_key.values():
        method_outputs = current_outputs.get(info["method"], {})
        current_response = method_outputs.get(info["prompt_id"])
        if current_response != info["response"]:
            raise ValueError(
                "Methods or outputs changed; use a fresh results directory for new ratings"
            )

    # Require exactly one rating row for each blinded item.
    with rating_path.open(encoding="utf-8", newline="") as f:
        rating_rows = list(csv.DictReader(f))

    if len(rating_rows) != len(private_key) or {
        row["item"] for row in rating_rows
    } != set(private_key):
        raise ValueError("Rating rows were removed or duplicated")

    human_scores = {}

    # Blank cells are unrated; only entered integer scores contribute to means.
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
