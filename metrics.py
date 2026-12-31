"""Metrics for measuring repetition and diversity in text."""

import itertools
import re
import statistics as st
from logger import get_logger, setup_logging, update_log_file

log = get_logger("metrics")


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

    tokens = re.findall(word_pattern, normalized_text)
    log.debug("🔤 Tokenized text into %d words", len(tokens))
    return tokens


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

    log.debug("Built %d word trigrams from %d words", len(trigrams), len(tokens))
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
        log.debug("📉 Repetition unavailable for text with fewer than 3 words")
        return 0.0

    # Use a set to count unique trigrams, then compute the repeated fraction.
    unique_trigrams = set(trigram_list)
    repeated_fraction = 1 - len(unique_trigrams) / len(trigram_list)
    log.debug("📉 Repetition fraction=%.3f", repeated_fraction)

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
        log.debug("Diversity unavailable for runs=%d; need at least two", len(runs))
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
    skipped_pairs = 0
    # The first run defines which prompt IDs are compared across runs.
    prompt_ids = trigrams_by_run[0]

    # Compare every pair of runs for each prompt ID.
    for prompt_id in prompt_ids:
        for first_run, second_run in itertools.combinations(trigrams_by_run, 2):
            first_trigrams = first_run[prompt_id]
            second_trigrams = second_run[prompt_id]

            # Skip pairs where either run has no trigrams for this prompt.
            if not first_trigrams or not second_trigrams:
                skipped_pairs += 1
                continue

            # Jaccard distance is one minus the shared fraction of both sets.
            shared_trigrams = first_trigrams & second_trigrams
            all_trigrams = first_trigrams | second_trigrams
            distance = 1 - len(shared_trigrams) / len(all_trigrams)
            distances.append(distance)

    if not distances:
        log.debug(
            "Diversity unavailable prompts=%d runs=%d skipped_pairs=%d",
            len(prompt_ids),
            len(runs),
            skipped_pairs,
        )
        return None
    mean_distance = st.mean(distances)
    log.debug(
        "Diversity calculated prompts=%d runs=%d distances=%d skipped_pairs=%d mean=%.3f",
        len(prompt_ids),
        len(runs),
        len(distances),
        skipped_pairs,
        mean_distance,
    )
    return mean_distance

