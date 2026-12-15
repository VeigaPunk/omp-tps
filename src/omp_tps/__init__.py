"""Measure the throughput OMP endpoints actually serve to this machine."""

__version__ = "0.2.0"

from .cli import cli, main

__all__ = ["__version__", "cli", "main"]
