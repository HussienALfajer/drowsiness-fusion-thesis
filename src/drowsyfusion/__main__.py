"""`python -m drowsyfusion <command>` — the thesis command line."""
from __future__ import annotations

import argparse
import os
import sys

from blinkdetect.console import enable_utf8_output


def _cmd_extract(args: argparse.Namespace) -> int:
    from drowsyfusion.datasets import iter_recordings
    from drowsyfusion.extract import ExtractResult, extract_all

    recordings = list(iter_recordings(args.dataset, args.only))
    if not recordings:
        print(f"no recordings in dataset {args.dataset!r}", file=sys.stderr)
        return 1

    def report(result: ExtractResult) -> None:
        state = "fresh" if result.skipped else f"{result.seconds:6.1f} s"
        print(f"{result.recording:40s} {result.frames:6d} frames  {state}", flush=True)

    jobs = args.jobs if args.jobs > 0 else max(1, (os.cpu_count() or 2) // 2)
    jobs = min(jobs, len(recordings))
    results = extract_all(recordings, jobs=jobs, force=args.force, progress=report)
    done = sum(not r.skipped for r in results)
    print(f"{len(results)} recordings, {done} extracted, {len(results) - done} already fresh")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from pathlib import Path

    from drowsyfusion.runner import run

    summary = run(Path(args.config))
    for key, value in summary.items():
        if key not in ("figures", "tables"):
            print(f"{key}: {value}")
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    parser = argparse.ArgumentParser(prog="python -m drowsyfusion")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="cache per-frame baseline features for a dataset")
    p.add_argument("--dataset", default="baseline")
    p.add_argument("--only", nargs="*", help="recording ids to extract (default: all)")
    p.add_argument("--jobs", type=int, default=0, help="parallel processes (0 = half the CPUs)")
    p.add_argument("--force", action="store_true", help="re-extract even when the cache is fresh")
    p.set_defaults(func=_cmd_extract)

    p = sub.add_parser("run", help="run an experiment config from experiments/")
    p.add_argument("config", help="path to the experiment JSON")
    p.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
