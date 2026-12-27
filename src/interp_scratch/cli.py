"""Command line for the three experiments, the report and the demo."""

from __future__ import annotations

import logging
import os

import torch
import typer

from interp_scratch import experiments as ex

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))


@app.command()
def handbuilt() -> None:
    """Run every head tool on the hand-built induction model with planted decoys."""
    _setup()
    ex.run_handbuilt()


@app.command()
def induction() -> None:
    """Train three induction models and score their heads, with random-init controls."""
    _setup()
    ex.run_trained_induction()


@app.command()
def topics() -> None:
    """Train three latent-topic models; compare feature finders, steering and the lens."""
    _setup()
    ex.run_topics()


@app.command()
def report() -> None:
    """Write results/RESULTS.md and the README results section from results/*.json."""
    _setup()
    from interp_scratch.report import write_report

    write_report()


@app.command()
def demo() -> None:
    """A short offline tour: the hand-built model and what each tool says about it."""
    from interp_scratch.demo import run_demo

    run_demo()


def main() -> None:
    app()
