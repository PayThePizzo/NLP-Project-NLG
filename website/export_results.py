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


def read_generations(
    results_dir: Path, expected_prompt_ids: set[str]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    identities: set[tuple[str, str, int]] = set()
    for path in sorted(results_dir.glob("*.jsonl")):
        file_records: list[dict[str, Any]] = []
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
                file_records.append(record)
        if not file_records:
            raise ValueError(f"Generation file contains no records: {path}")
        file_ids = [record["id"] for record in file_records]
        if len(set(file_ids)) != len(file_ids) or set(file_ids) != expected_prompt_ids:
            raise ValueError(
                f"Generation prompt IDs in {path.name} do not match settings.json"
            )
        identity = (
            file_records[0]["generator"],
            file_records[0]["method"],
            file_records[0]["seed"],
        )
        if any(
            (record["generator"], record["method"], record["seed"]) != identity
            for record in file_records
        ):
            raise ValueError(f"Generation file mixes run identities: {path.name}")
        if identity in identities:
            raise ValueError(f"Duplicate generator/strategy/seed data: {path.name}")
        identities.add(identity)
        records.extend(file_records)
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


def export(results_dir: Path) -> dict[str, Any]:
    output_path = DEFAULT_OUTPUT
    settings_path = results_dir / "settings.json"
    lm_path = results_dir / "lm_results.csv"
    for path in (settings_path, lm_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required run artifact not found: {path}")

    settings = read_json(settings_path)
    if settings.get("status") != "complete":
        raise ValueError(f"Run is not complete: {settings.get('status', 'missing status')}")
    config = settings.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"Expected a config object in {settings_path}")

    lm_metrics = {row.get("model"): row for row in read_lm_results(lm_path)}
    configured_language_models = config.get("language_models", [])
    missing_language_models = {
        metadata.get("name") for metadata in configured_language_models
    } - lm_metrics.keys()
    if missing_language_models:
        raise ValueError(
            "Missing language-model metrics: "
            + ", ".join(sorted(missing_language_models))
        )
    language_models = []
    for metadata in configured_language_models:
        language_models.append({
            **metadata,
            "kind": "language-model",
            "page_id": page_id("lm", metadata["name"]),
            "metrics": lm_metrics[metadata["name"]],
        })

    generation_records = read_generations(
        results_dir, set(settings.get("prompt_ids", []))
    )
    by_generator: dict[str, list[dict[str, Any]]] = {}
    for record in generation_records:
        by_generator.setdefault(record["generator"], []).append(record)
    generators = []
    for metadata in config.get("generators", []):
        records = by_generator.get(metadata.get("name"), [])
        if not records:
            raise ValueError(f"No generation records found for {metadata.get('name')}")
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
    args = parser.parse_args()
    payload = export(args.results)
    print(
        f"Exported {len(payload['language_models'])} language models, "
        f"{len(payload['generators'])} generators and "
        f"{sum(len(model['records']) for model in payload['generators'])} generations "
        f"to {DEFAULT_OUTPUT}"
    )


if __name__ == "__main__":
    main()
