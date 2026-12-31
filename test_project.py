"""Optional checks: python -m unittest test_project -v (no downloads)."""

import csv
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from run import score_document
from cli import build_evaluate_parser, build_run_parser
from decoders import DECODING_METHODS, decoding_options
from io_utils import  save_json, file_hash
from metrics import repetition, diversity
from evaluate import evaluate

ROOT = Path(__file__).resolve().parent

class Checks(unittest.TestCase):
    """Offline regression tests for scoring, decoding, and evaluation helpers."""

    def test_run_cli_arguments(self):
        parser = build_run_parser()

        defaults = parser.parse_args([])
        self.assertEqual(defaults.config, "config/config.json")
        self.assertIsNone(defaults.output)
        self.assertEqual(defaults.device, "auto")
        self.assertFalse(defaults.quick)
        self.assertFalse(defaults.debug)

        args = parser.parse_args(
            [
                "--config",
                "custom.json",
                "--output",
                "results/custom",
                "--device",
                "cpu",
                "--quick",
                "--debug",
            ]
        )
        self.assertEqual(args.config, "custom.json")
        self.assertEqual(args.output, "results/custom")
        self.assertEqual(args.device, "cpu")
        self.assertTrue(args.quick)
        self.assertTrue(args.debug)

    def test_evaluate_cli_arguments(self):
        parser = build_evaluate_parser()

        defaults = parser.parse_args([])
        self.assertEqual(defaults.results, "results/full")
        self.assertFalse(defaults.debug)

        args = parser.parse_args(["--results", "results/custom", "--debug"])
        self.assertEqual(args.results, "results/custom")
        self.assertTrue(args.debug)

    def test_loss_and_window_coverage(self):
        """Check token coverage and summed loss across overlapping windows.

        Exercises multiple sequence lengths and valid stride values against a
        model stub with uniform logits.

        Args:
            None: Uses fixed test data and a local model stub.

        Returns:
            None: Assertions report whether every target is scored once and
            the expected uniform-distribution loss is returned.

        Warns:
            Requires PyTorch; no model download is performed.

        Raises:
            AssertionError: If the scored-token count or loss differs from the
                expected value.
            ImportError: If PyTorch is unavailable.
        """
        import torch

        class Uniform:
            def __call__(self, input_ids, use_cache=False):
                """Return uniform zero logits for the supplied token batch.

                Args:
                    input_ids (torch.Tensor): Input batch whose shape
                        determines the returned sequence dimensions.
                    use_cache (bool): Accepted for compatibility with the
                        scoring helper; ignored.

                Returns:
                    types.SimpleNamespace: Object with ``logits``, a zero
                    tensor shaped ``(1, sequence_length, 4)``.

                Warns:
                    ``use_cache`` is accepted but ignored.

                Raises:
                    AttributeError: If ``input_ids`` has no ``shape``
                        attribute.
                    IndexError: If ``input_ids.shape`` has fewer than two
                        dimensions.
                """
                return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

        for length in [1, 2, 7, 8, 9, 20, 33]:
            for stride in [1, 3, 7]:
                # Cover window boundaries and the one-token edge case.
                loss, n = score_document(Uniform(), [0] * length, "cpu", 8, stride)
                self.assertEqual(n, length - 1)
                self.assertAlmostEqual(loss, n * math.log(4), places=5)

    def test_causal_shift(self):
        """Compare summed token loss with the Transformers causal-LM loss.

        Constructs a small randomly initialized GPT-2 model and checks that
        :func:`run.score_document` scores the same next-token targets as the
        model's built-in causal loss.

        Args:
            None: Uses a fixed token sequence and a randomly initialized
            in-memory model.

        Returns:
            None: Assertions compare the target count and summed loss.

        Warns:
            Requires PyTorch and Transformers. The model is initialized
            locally; no model download is performed.

        Raises:
            AssertionError: If the target count or loss differs from the
                built-in causal-LM result.
            ImportError: If PyTorch or Transformers is unavailable.
        """
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        torch.set_num_threads(2)
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=8, n_positions=16, n_embd=8, n_layer=1, n_head=2)
        ).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.inference_mode():
            # Built-in causal loss shifts labels for next-token prediction.
            expected = model(ids, labels=ids).loss.item() * 4
        loss, n = score_document(model, ids[0].tolist(), "cpu", 16, 8)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(loss, expected, places=5)

    def test_decoders(self):
        """Check supported generation methods and their core options.

        Verifies every registered method has a usable generation config shape,
        and checks representative behavior for deterministic and sampling
        strategies.

        Args:
            None: Uses fixed decoding method names.

        Returns:
            None: Assertions verify selected option values.

        Warns:
            No model loading or downloads are performed.

        Raises:
            AssertionError: If a method's options do not match the expected
                decoding configuration.
        """
        self.assertEqual(
            DECODING_METHODS,
            ("greedy", "beam", "nucleus", "top_k", "typical", "min_p"),
        )
        self.assertEqual(decoding_options("top_k")["top_k"], 50)
        self.assertEqual(decoding_options("typical")["typical_p"], 0.95)
        self.assertEqual(decoding_options("min_p")["min_p"], 0.1)
        self.assertEqual(decoding_options("nucleus")["top_k"], 0)
        self.assertEqual(decoding_options("beam")["num_beams"], 3)
        self.assertFalse(decoding_options("greedy")["do_sample"])
        with self.assertRaises(ValueError):
            decoding_options("contrastive")

    def test_repetition(self):
        """Check repeated-trigram scoring on repeated and short text.

        Args:
            None: Uses fixed text examples.

        Returns:
            None: Assertions verify the expected repetition scores.

        Warns:
            No model loading or downloads are performed.

        Raises:
            AssertionError: If either repetition score differs from its
                expected value.
        """
        self.assertEqual(repetition("a b c a b c"), 0.25)
        self.assertEqual(repetition("short"), 0)

    def test_diversity(self):
        """Check diversity for one run and identical or disjoint outputs.

        Args:
            None: Uses small fixed run records.

        Returns:
            None: Assertions verify the ``None``, zero, and maximal-distance
            cases.

        Warns:
            No model loading or downloads are performed.

        Raises:
            AssertionError: If the diversity results differ from the expected
                values.
        """
        # Identical sets have zero distance; disjoint sets have distance one.
        a = [{"id": "a", "continuation": "a b c"}]
        b = [{"id": "a", "continuation": "d e f"}]
        self.assertIsNone(diversity([a]))
        self.assertEqual(diversity([a, a]), 0)
        self.assertEqual(diversity([a, b]), 1)

    def test_packaged_samples(self):
        """Verify packaged data hashes and separation of development/test prompts.

        Checks every packaged data file against its recorded hash and confirms
        the expected creative-prompt counts and no premise overlap.

        Args:
            None: Reads the repository's packaged data files.

        Returns:
            None: Assertions verify hashes, counts, and premise separation.

        Warns:
            This test depends on the packaged data files being present and
            unchanged.

        Raises:
            AssertionError: If a hash, prompt count, or premise separation
                check fails.
            FileNotFoundError: If a required packaged file is missing.
            json.JSONDecodeError: If a packaged JSON data file is malformed.
        """
        info = json.loads((ROOT / "data/source_info.json").read_text())
        for name, expected in info["packaged_files"].items():
            self.assertEqual(file_hash(ROOT / "data" / name), expected)
        dev = [
            json.loads(s)
            for s in (ROOT / "data/creative_dev.jsonl").read_text().splitlines()
        ]
        test = [
            json.loads(s)
            for s in (ROOT / "data/creative_test.jsonl").read_text().splitlines()
        ]
        self.assertEqual((len(dev), len(test)), (10, 40))
        self.assertFalse({r["premise"] for r in dev} & {r["premise"] for r in test})

    def test_blank_ratings_and_preservation(self):
        """Verify new rating sheets, rating preservation, and score collection.

        Builds a minimal completed run in a temporary directory, evaluates it
        twice to ensure the sheet is preserved, then enters a rating and
        checks that it is reflected in the method summary.

        Args:
            None: Creates all test inputs in a temporary directory.

        Returns:
            None: Assertions verify the empty initial score, unchanged sheet,
            blinded columns, and entered rating.

        Warns:
            The test writes temporary CSV, JSON, and JSON Lines files, which
            are removed when the temporary directory closes.

        Raises:
            AssertionError: If the rating sheet or evaluation summary does
                not match the expected behavior.
            OSError: If temporary test files cannot be created or accessed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create a completed run with independent outputs for two generators.
            save_json(
                root / "settings.json",
                {"status": "complete", "quick_check": True, "prompt_ids": ["a"]},
            )
            for generator, continuation in [
                ("generator-a", "a b c"),
                ("generator-b", "d e f"),
            ]:
                row = {
                    "id": "a",
                    "prompt": "story",
                    "continuation": continuation,
                    "generator": generator,
                    "method": "greedy",
                    "seed": 42,
                    "seconds": 0.1,
                    "tokens": 3,
                    "hit_limit": False,
                }
                (root / f"{generator}__greedy_seed42.jsonl").write_text(
                    json.dumps(row) + "\n"
                )
            first = evaluate(root)
            self.assertEqual(
                {row["generator"] for row in first}, {"generator-a", "generator-b"}
            )
            self.assertTrue(all(row["method"] == "greedy" for row in first))
            self.assertTrue(all(row["relevance_1_to_5"] is None for row in first))
            sheet = root / "human_ratings.csv"
            before = sheet.read_text()
            # Re-evaluation must preserve scores already entered by a rater.
            evaluate(root)
            self.assertEqual(sheet.read_text(), before)
            with sheet.open(newline="") as f:
                rows = list(csv.DictReader(f))
            # The private key maps generators and methods; the sheet exposes neither.
            self.assertNotIn("method", rows[0])
            self.assertNotIn("generator", rows[0])
            private_key = json.loads((root / "private_key.json").read_text())
            expected_scores = {"generator-a": 4, "generator-b": 2}
            for rating in rows:
                generator = private_key[rating["item"]]["generator"]
                rating["relevance_1_to_5"] = str(expected_scores[generator])
            from run import write_csv

            write_csv(sheet, rows)
            summaries = {
                row["generator"]: row for row in evaluate(root)
            }
            self.assertEqual(
                {
                    generator: row["relevance_1_to_5"]
                    for generator, row in summaries.items()
                },
                expected_scores,
            )

    def test_refuses_incomplete_run(self):
        """Verify evaluation rejects a run not marked complete.

        Writes minimal running-state settings to a temporary directory and
        asserts that :func:`evaluate.evaluate` raises ``ValueError``.

        Args:
            None: Uses a temporary directory containing incomplete settings.

        Returns:
            None: The test passes when evaluation rejects the incomplete run.

        Warns:
            The test writes a temporary JSON file, which is removed when the
            temporary directory closes.

        Raises:
            AssertionError: If evaluation does not raise ``ValueError``.
            OSError: If the temporary settings file cannot be created.
        """
        with tempfile.TemporaryDirectory() as tmp:
            save_json(Path(tmp) / "settings.json", {"status": "running"})
            with self.assertRaises(ValueError):
                evaluate(tmp)


if __name__ == "__main__":
    unittest.main()
