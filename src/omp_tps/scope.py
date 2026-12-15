"""Catalog selection, scope matching, and reasoning-effort resolution."""

import argparse
import fnmatch
import re
import sys
from typing import Any

from .ompcli import omp

EFFORTS = {"off", "none", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"}
# omp bench resolves both suffixes to "no effort".
UNSET_EFFORTS = {"auto", "inherit"}
DEFAULT = "default"
NON_CHAT = re.compile(r"embed|rerank", re.IGNORECASE)

Model = dict[str, Any]


def candidates(pattern: str, catalog: dict[str, Model]) -> tuple[list[str], bool]:
    """Return matching keys and whether every match may be selected."""
    if pattern in catalog:
        return [pattern], True
    pattern = pattern.lower()
    if any(c in pattern for c in "*?["):
        parts = pattern.split("/")

        def match(path: list[str], index: int = 0) -> bool:
            if index == len(parts):
                return not path
            if parts[index] == "**":
                return match(path, index + 1) or (bool(path) and match(path[1:], index))
            return bool(path) and fnmatch.fnmatchcase(path[0], parts[index]) and match(path[1:], index + 1)

        return [
            key
            for key, model in catalog.items()
            if match(key.lower().split("/")) or match(model["id"].lower().split("/"))
        ], True
    exact = [key for key, model in catalog.items() if pattern in (key.lower(), model["id"].lower())]
    if not exact and "/" not in pattern:
        exact = [key for key, model in catalog.items() if pattern in model["id"].lower()]
    return exact, False


def matches(pattern: str, catalog: dict[str, Model]) -> list[str]:
    keys, every = candidates(pattern, catalog)
    return keys if every or len(keys) == 1 else []


def split_effort(pattern: str, find: Any) -> tuple[list[str], str | None, int]:
    """Resolve one selector, giving a literal model name precedence over an effort suffix."""
    found, ambiguous = find(pattern)
    base, separator, suffix = pattern.rpartition(":")
    if not found and separator and suffix in EFFORTS | UNSET_EFFORTS:
        found, base_ambiguous = find(base)
        if found:
            return found, suffix, 0
        ambiguous = ambiguous or base_ambiguous
    return found, None, ambiguous


def targets(args: argparse.Namespace) -> tuple[dict[str, str | None], dict[str, Model]]:
    catalog = {
        model["selector"]: model
        for model in omp("models")["models"]
        if model.get("kind", "chat") == "chat"
    }
    # OMP lists some embedding models as chat; they cannot answer a chat prompt.
    skipped = [
        key for key, model in catalog.items() if NON_CHAT.search(f"{model.get('id', '')} {model.get('name', '')}")
    ]
    for key in skipped:
        catalog.pop(key)
    if skipped:
        print(f"Skipped {len(skipped)} embedding/rerank rows: {', '.join(skipped)}", file=sys.stderr)
    selected: dict[str, str | None] = {}
    if args.models:
        missing = []
        for arg in args.models:
            found, effort, _ = split_effort(arg, lambda pattern: ([pattern] if pattern in catalog else [], 0))
            if not found:
                missing.append(arg)
            for key in found:
                selected.setdefault(key, effort)
        if missing:
            raise RuntimeError("not in OMP chat catalog: " + ", ".join(sorted(missing)))
        return selected, catalog

    scope = [] if args.all else omp("config", "get", "enabledModels")["value"]
    if not scope:
        if not args.all:
            print(f"enabledModels is empty: using the whole chat catalog ({len(catalog)} models)", file=sys.stderr)
        return dict.fromkeys(catalog), catalog

    def find(pattern: str) -> tuple[list[str], int]:
        keys, every = candidates(pattern, catalog)
        return (keys, 0) if every or len(keys) == 1 else ([], len(keys))

    roles: Any = {}
    if any(pattern.startswith(("@", "pi/")) for pattern in scope):
        roles = omp("config", "get", "modelRoles")["value"]
        if not isinstance(roles, dict):
            print("Skipped role lookups: modelRoles is not a mapping", file=sys.stderr)
            roles = {}
    absent = ambiguous = bad_roles = 0
    for entry in scope:
        pattern = entry
        if entry.startswith(("@", "pi/")):
            pattern = roles.get(entry.removeprefix("@").removeprefix("pi/"), entry)
            if not isinstance(pattern, str):
                print(f"Skipped scope entry {entry}: its modelRoles value is not a selector string", file=sys.stderr)
                bad_roles += 1
                continue
        found, effort, count = split_effort(pattern, find)
        if count:
            print(f"Skipped scope entry {entry}: ambiguous, matches {count} chat models", file=sys.stderr)
            ambiguous += 1
        elif not found:
            print(f"Skipped scope entry {entry}: not in the chat catalog", file=sys.stderr)
            absent += 1
        for key in found:
            selected.setdefault(key, effort)
    if absent or ambiguous or bad_roles:
        counts = [f"{absent} not in the chat catalog", f"{ambiguous} ambiguous"]
        if bad_roles:
            counts.append(f"{bad_roles} with an unusable modelRoles value")
        print(
            f"Skipped {absent + ambiguous + bad_roles} of {len(scope)} scope entries: {', '.join(counts)}",
            file=sys.stderr,
        )
    return selected, catalog


def reasoning(model: Model, scoped: str | None) -> tuple[str, str]:
    if model.get("reasoning") is False or not model.get("thinking"):
        return "none", "model has no effort control"
    if scoped in UNSET_EFFORTS:
        return DEFAULT, f"scope :{scoped}: no effort sent, as omp bench does for :{scoped}"
    if scoped in EFFORTS:
        return "off" if scoped == "none" else scoped, "configured in scope"
    return "high", "script default: omp models --json discloses no per-model default"
