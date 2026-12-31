#!/usr/bin/env python3
"""Export an experiment run as data and model pages for the static website."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


SITE_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = SITE_ROOT.parent / "results" / "quick"
DEFAULT_OUTPUT = SITE_ROOT / "data" / "results.json"


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_lm_results(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in tuple(row.items()):
            if value is None:
                continue
            if value.lower() in {"true", "false"}:
                row[key] = value.lower() == "true"
                continue
            try:
                row[key] = int(value)
            except ValueError:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def read_generations(results_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object in {path}:{line_number}")
                required = {"id", "prompt", "continuation", "seconds", "tokens",
                            "hit_limit", "generator", "method", "seed"}
                missing = required - record.keys()
                if missing:
                    raise ValueError(
                        f"Missing generation fields in {path}:{line_number}: "
                        f"{', '.join(sorted(missing))}"
                    )
                record["source_file"] = path.name
                records.append(record)
    return records


def page_id(kind: str, name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{kind}-{slug}"


def write_model_pages(models: list[dict[str, Any]]) -> None:
    model_dir = SITE_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    expected: set[str] = set()
    for model in models:
        if not model.get("page_id"):
            model["page_id"] = page_id(model["kind"], model["name"])
        expected.add(f'{model["page_id"]}.html')
        (model_dir / f'{model["page_id"]}.html').write_text(
            MODEL_PAGE.replace("__MODEL_ID__", model["page_id"]),
            encoding="utf-8",
        )
    for path in model_dir.glob("*.html"):
        if path.name not in expected:
            path.unlink()


MODEL_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f6f7f5">
  <title>Model results · StoryLab</title>
  <link rel="stylesheet" href="../styles.css">
  <script src="../site.js" defer></script>
</head>
<body data-page="model" data-model-id="__MODEL_ID__">
  <header class="site-header">
    <a class="brand" href="../index.html"><span class="brand-mark">S</span> StoryLab <span class="brand-sub">/ evaluation</span></a>
    <a class="back-link" href="../index.html">← All results</a>
  </header>
  <main class="model-main">
    <p class="eyebrow">MODEL PROFILE</p>
    <div id="model-content"><p class="loading">Loading model data…</p></div>
  </main>
  <footer class="site-footer">A reproducible comparison of text generation and next-token prediction.</footer>
</body>
</html>
"""


def export(results_dir: Path, output_path: Path) -> dict[str, Any]:
    settings_path = results_dir / "settings.json"
    lm_path = results_dir / "lm_results.csv"
    for path in (settings_path, lm_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required run artifact not found: {path}")

    settings = read_json(settings_path)
    config = settings.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"Expected a config object in {settings_path}")

    lm_metrics = {row.get("model"): row for row in read_lm_results(lm_path)}
    language_models = []
    for metadata in config.get("language_models", []):
        if metadata.get("name") in lm_metrics:
            language_models.append({
                **metadata,
                "kind": "language-model",
                "page_id": page_id("lm", metadata["name"]),
                "metrics": lm_metrics[metadata["name"]],
            })

    generation_records = read_generations(results_dir)
    by_generator: dict[str, list[dict[str, Any]]] = {}
    for record in generation_records:
        by_generator.setdefault(record["generator"], []).append(record)
    generators = []
    for metadata in config.get("generators", []):
        records = by_generator.get(metadata.get("name"), [])
        if records:
            generators.append({
                **metadata,
                "kind": "generator",
                "page_id": page_id("gen", metadata["name"]),
                "records": records,
            })

    models = language_models + generators
    payload = {
        "schema_version": 1,
        "experiment": {
            "status": settings.get("status", "unknown"),
            "quick_check": settings.get("quick_check", False),
            "device": settings.get("device"),
            "dtype": settings.get("dtype"),
            "hardware": settings.get("hardware"),
            "torch": settings.get("torch"),
            "transformers": settings.get("transformers"),
            "batch_size": settings.get("batch_size"),
            "max_new_tokens": settings.get("max_new_tokens"),
            "warmups": settings.get("warmups"),
            "documents": len(settings.get("document_ids", [])),
            "prompts": len(settings.get("prompt_ids", [])),
        },
        "language_models": language_models,
        "generators": generators,
        "models": models,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_model_pages(models)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Run output directory containing settings.json, lm_results.csv and JSONL files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination JSON file (default: website/data/results.json)",
    )
    args = parser.parse_args()
    payload = export(args.results, args.output)
    print(
        f"Exported {len(payload['language_models'])} language models, "
        f"{len(payload['generators'])} generators and "
        f"{sum(len(model['records']) for model in payload['generators'])} generations "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
