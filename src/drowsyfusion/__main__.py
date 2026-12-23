"""`python -m drowsyfusion <command>` — the thesis command line."""
from __future__ import annotations

import argparse
import os
import sys

from blinkdetect.console import enable_utf8_output


def _cmd_extract(args: argparse.Namespace) -> int:
    from drowsyfusion.datasets import iter_recordings
    from drowsyfusion.external import DatasetError
    from drowsyfusion.extract import ExtractResult, extract_all

    try:
        recordings = list(iter_recordings(args.dataset, args.only))
    except DatasetError as e:
        print(e, file=sys.stderr)
        return 1
    if not recordings:
        print(f"no recordings in dataset {args.dataset!r}; `python -m drowsyfusion datasets` shows what is present",
              file=sys.stderr)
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


def _cmd_datasets(args: argparse.Namespace) -> int:
    """What data is present, and how often the automatic calibration failed."""
    from collections import Counter

    from drowsyfusion.datasets import dataset_names, get_dataset
    from drowsyfusion.external import DatasetError
    from drowsyfusion.extract import cache_path, read_meta

    failed = False
    for name in dataset_names():
        try:
            recordings = get_dataset(name).recordings()
        except DatasetError as e:
            print(f"{name}: {e}", file=sys.stderr)
            failed = True
            continue
        if not recordings:
            print(f"{name}: not present ({'no finished session yet' if name == 'own' else 'no folder in config/datasets.json'})")
            continue
        metas = [meta for r in recordings if (meta := read_meta(cache_path(r))) is not None]
        labels = ", ".join(f"{k} {v}" for k, v in sorted(Counter(r.scenario for r in recordings).items()))
        print(f"{name}: {len(recordings)} recordings, {len({r.subject for r in recordings})} subjects, "
              f"{len(metas)} extracted; {labels}")
        automatic = [m["calibration"] for m in metas if m.get("calibration", {}).get("kind") == "automatic"]
        if automatic:
            eyes = sum(bool(c["eyes_fallback"]) for c in automatic)
            pose = sum(bool(c["pose_fallback"]) for c in automatic)
            print(f"  automatic calibration fell back: eyes {eyes}, head pose {pose} of {len(automatic)}")
    return int(failed)


def _cmd_run(args: argparse.Namespace) -> int:
    from pathlib import Path

    from drowsyfusion.experiments.labelled import MissingData
    from drowsyfusion.runner import run

    try:
        summary = run(Path(args.config))
    except MissingData as e:
        print(e, file=sys.stderr)
        return 1
    for key, value in summary.items():
        if key not in ("figures", "tables"):
            print(f"{key}: {value}")
    return 0


def _cmd_fuse(args: argparse.Namespace) -> int:
    import json

    from drowsyfusion.datasets import DATA_ROOT, iter_recordings
    from drowsyfusion.fusion.compare import fuse_recording, plot_comparison, summary
    from drowsyfusion.fusion.registry import UNSUPERVISED, default_configs

    recording = next(iter_recordings(args.dataset, [args.recording]), None)
    if recording is None:
        print(f"no recording {args.recording!r} in dataset {args.dataset!r}", file=sys.stderr)
        return 1
    if args.fuser.endswith(".json"):
        with open(args.fuser, encoding="utf-8") as f:
            configs = json.load(f)
        configs = configs if isinstance(configs, list) else [configs]
    elif args.fuser == "all":
        configs = default_configs()
    elif args.fuser in UNSUPERVISED:
        configs = [{"type": args.fuser}]
    else:
        print(f"--fuser must be 'all', a JSON file or one of {', '.join(UNSUPERVISED)} "
              "(logistic and tree need labelled data)", file=sys.stderr)
        return 2
    results = fuse_recording(recording, configs)
    print(summary(results).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.fuser == "all":
        print("not run: logistic, tree (supervised; they need drowsiness labels, see PLAN-08)")
    for path in plot_comparison(recording, results, DATA_ROOT / "results" / "fuse"):
        print(path)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from pathlib import Path

    import uvicorn

    from drowsyfusion.api import create_app
    from drowsyfusion.live import LiveSource

    app = create_app()
    if args.source is not None:
        if args.source.isdigit():
            source = LiveSource("camera", index=int(args.source), label=f"camera:{args.source}")
        elif Path(args.source).is_file():
            source = LiveSource("file", path=Path(args.source), label=Path(args.source).stem)
        else:
            print(f"--source {args.source!r} is neither a camera number nor a video file", file=sys.stderr)
            return 1
        app.state.live.start(source)
    print(f"http://localhost:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _cmd_openapi(args: argparse.Namespace) -> int:
    import json

    from drowsyfusion.api import create_app

    print(json.dumps(create_app().openapi(), indent=2, ensure_ascii=False))
    return 0


def _cmd_thesis_assets(args: argparse.Namespace) -> int:
    from drowsyfusion import thesis

    values = thesis.write_assets()
    print(f"{len(values)} numbers and the tables written to {thesis.OUT}")
    problems = thesis.check_text(known=values)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.pdf:
        try:
            print(thesis.build_pdf())
        except (FileNotFoundError, RuntimeError) as e:
            print(e, file=sys.stderr)
            return 1
    return 0


def _cmd_reproduce(args: argparse.Namespace) -> int:
    from drowsyfusion.reproduce import StepFailed, reproduce

    try:
        pdf = reproduce(lambda name, s: print(f"{name:24s} {s:7.1f} s", flush=True), jobs=args.jobs, pdf=not args.no_pdf)
    except (StepFailed, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1
    print(pdf if pdf else "PDF not built" + ("" if args.no_pdf else ": no LaTeX with latexmk and biber found"))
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

    p = sub.add_parser("datasets", help="show which datasets are present, labelled and extracted")
    p.set_defaults(func=_cmd_datasets)

    p = sub.add_parser("run", help="run an experiment config from experiments/")
    p.add_argument("config", help="path to the experiment JSON")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("fuse", help="run fusion approaches on one recording")
    p.add_argument("--dataset", default="baseline")
    p.add_argument("--recording", required=True)
    p.add_argument("--fuser", default="all", help="'all', one approach, or a JSON file with fuser configs")
    p.set_defaults(func=_cmd_fuse)

    p = sub.add_parser("serve", help="start the local web application")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--source", help="start measuring at once: camera number or video file")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("openapi", help="print the API contract (for the generated frontend types)")
    p.set_defaults(func=_cmd_openapi)

    p = sub.add_parser("thesis-assets", help="write the numbers and tables of the thesis and check its text")
    p.add_argument("--pdf", action="store_true", help="also build thesis/main.pdf (needs LaTeX)")
    p.set_defaults(func=_cmd_thesis_assets)

    p = sub.add_parser("reproduce", help="recompute everything: extraction, experiments, thesis assets, PDF")
    p.add_argument("--jobs", type=int, default=4, help="experiments to run at the same time")
    p.add_argument("--no-pdf", action="store_true", help="stop after the thesis assets")
    p.set_defaults(func=_cmd_reproduce)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
