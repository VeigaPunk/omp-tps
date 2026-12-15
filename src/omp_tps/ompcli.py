"""Subprocess access to the ``omp`` command-line interface."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any


class OmpTimeout(RuntimeError):
    pass


def collapse(text: object, limit: int = 200) -> str:
    return " ".join(str(text or "").split())[:limit]


def _detail(stderr: object) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    tail = " ".join(str(stderr or "").split())[-300:]
    return f": {tail}" if tail else ""


def omp(
    *args: str,
    timeout: int = 60,
    cwd: Path | None = None,
    capture: bool = False,
) -> dict[str, Any]:
    """Run an OMP JSON command, optionally writing its debug capture in *cwd*."""
    env = None
    if capture:
        env = os.environ.copy()
        env["PI_REQ_DEBUG"] = "1"
    try:
        result = subprocess.run(
            ["omp", *args, "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=cwd,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise OmpTimeout(f"omp {args[0]} timed out after {timeout}s{_detail(exc.stderr)}") from None
    if result.returncode and args[0] != "bench":
        raise RuntimeError(f"omp {args[0]} exited {result.returncode}{_detail(result.stderr)}")
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(
            f"omp {args[0]} returned no valid JSON (exit {result.returncode}){_detail(result.stderr)}"
        ) from None
    if not isinstance(payload, dict):
        raise TypeError(f"unexpected omp {args[0]} response")
    return payload


def version(timeout: int = 60) -> str:
    """Return the OMP version without invoking a model."""
    try:
        result = subprocess.run(
            ["omp", "--version"], capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise OmpTimeout(f"omp --version timed out after {timeout}s{_detail(exc.stderr)}") from None
    if result.returncode:
        raise RuntimeError(f"omp --version exited {result.returncode}{_detail(result.stderr)}")
    return result.stdout.strip().splitlines()[0] if result.stdout.strip() else "unknown"
