"""Command-line interface for the local OMP throughput benchmark."""

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any

from .metrics import PROBES, Outcome
from .ompcli import collapse
from .ompcli import version as omp_version
from .probe import MAX_TOKENS, Measurement, Served, measure
from .render import (
    Row,
    format_ctx,
    json_document,
    note,
    run_line,
    served_notes,
    served_table,
    throughput_header,
    throughput_row,
)
from .scope import reasoning, targets

EFFORT_NOTE = (
    "Effort `high` is this script's own default for models without a scoped effort: "
    "`omp models --json` lists only each model's supported effort ladder, not a per-model default."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omp-tps",
        description=(
            "Measure TTFT, throughput, and projected response times through OMP. "
            "Live runs consume provider quota; use --dry-run first."
        ),
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="exact provider/model selectors, each with an optional :effort, instead of enabledModels",
    )
    parser.add_argument("--all", action="store_true", help="ignore enabledModels and use the available chat catalog")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list planned models with context window, reasoning and its source, without probing",
    )
    parser.add_argument(
        "--probes",
        type=int,
        choices=range(1, 21),
        metavar="N",
        help="probes per model, from 1 to 20 (default: 5)",
    )
    parser.add_argument("--quick", action="store_true", help="run 2 probes per model (same as --probes 2)")
    parser.add_argument("--no-served", action="store_true", help="disable endpoint capture and the served comparison")
    parser.add_argument("--json", action="store_true", help="write one JSON document instead of Markdown")
    return parser


def _empty_measurement(effort: str, probes: int, served: bool) -> Measurement:
    return Measurement(effort, Outcome(missing=probes), Served(enabled=served))


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if args.all and args.models:
        parser.error("choose --all or explicit selectors, not both")
    if args.quick and args.probes is not None:
        parser.error("choose --quick or --probes, not both")
    if args.json and args.dry_run:
        parser.error("choose --json or --dry-run, not both")
    probes = 2 if args.quick else args.probes if args.probes is not None else PROBES
    try:
        selected, catalog = targets(args)
    except (OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    if not selected:
        parser.error("no available chat models matched; no probes sent")
    print(
        f"{len(selected)} models × {probes} probes = {len(selected) * probes} requests planned",
        file=sys.stderr,
    )

    metadata: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "ompVersion": "not queried (dry run)",
        "probes": probes,
        "maxTokens": MAX_TOKENS,
    }
    if not args.dry_run:
        try:
            metadata["ompVersion"] = omp_version()
        except (OSError, RuntimeError) as exc:
            parser.error(str(exc))
        if not args.json:
            print(run_line(metadata))
            print(throughput_header(), flush=True)

    rows: list[Row] = []
    global_notes: list[str] = []
    fallback = False
    interrupted = False
    key = ""
    try:
        for index, (key, scoped) in enumerate(selected.items(), 1):
            effort, source = reasoning(catalog[key], scoped)
            if args.dry_run:
                print(f"{key}\t{format_ctx(catalog[key])}\t{effort}\t{source}")
                fallback |= source.startswith("script default")
                continue
            fallback |= source.startswith("script default")
            print(f"[{index}/{len(selected)}] {key} ({effort})", file=sys.stderr, flush=True)
            try:
                measurement = measure(key, effort, probes=probes, served=not args.no_served)
            except (OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
                print(f"{key}: {exc}", file=sys.stderr)
                measurement = _empty_measurement(effort, probes, not args.no_served)
                measurement.outcome.error = collapse(exc)
            row = Row.from_measurement(key, catalog[key], measurement)
            if row_note := note(key, row.outcome, probes):
                row.notes.append(row_note)
            row.notes.extend(served_notes(row))
            rows.append(row)
            if not args.json:
                print(throughput_row(row, probes), flush=True)
    except KeyboardInterrupt:
        interrupted = True
        done = list(selected).index(key)
        print(f"\nInterrupted: {done} of {len(selected)} models measured; {key} abandoned", file=sys.stderr)
        later = len(selected) - done - 1
        global_notes.append(
            f"- `{key}`: interrupted, not measured"
            + (f"; {later} later model{'s' * (later != 1)} not run" if later else "")
        )
    if args.dry_run:
        if fallback:
            print("\n" + EFFORT_NOTE)
        return 0

    if args.json:
        json_notes = ([EFFORT_NOTE] if fallback else []) + global_notes
        print(json.dumps(json_document(metadata, rows, json_notes), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        if not args.no_served:
            print("\nDisclosed versus served:\n")
            print(served_table(rows))
        if fallback:
            print("\n" + EFFORT_NOTE)
        if global_notes or any(row.notes for row in rows):
            print("\nNotes:\n")
            print("\n".join([item for row in rows for item in row.notes] + global_notes))
    incomplete = any(row.outcome.valid != probes for row in rows)
    return 130 if interrupted else int(incomplete)


def cli() -> None:
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
