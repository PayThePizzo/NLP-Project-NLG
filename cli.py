"""Command-line interface for the application."""

import argparse


def build_run_parser(description=None):
    """Build the argument parser for running an experiment."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Path to the JSON configuration file",
    )
    parser.add_argument(
        "--output",
        help="Fresh result directory; defaults to results/full or results/quick",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Compute device to use",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Two examples, short outputs: execution check only",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging",
    )
    return parser


def build_evaluate_parser(description=None):
    """Build the argument parser for evaluating experiment results."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--results",
        default="results/full",
        help="Results directory to evaluate",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging",
    )
    return parser

