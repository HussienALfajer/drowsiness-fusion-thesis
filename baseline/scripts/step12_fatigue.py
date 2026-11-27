"""Aufgabe 12: display the rule-based fatigue index and print its evidence."""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import cv2

from blinkdetect.camera import frame_clock, open_source, stamp
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.fatigue import FATIGUE_PALETTE, FEATURES, FEATURE_KEYS, weights
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.overlay import render_frame
from blinkdetect.pipeline import BlinkPipeline

WINDOW = "blinkdetect.step12"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aufgabe 12: fatigue index.")
    parser.add_argument("--source", default=None)
    parser.add_argument("--lang", choices=LANGUAGES, default=DEFAULT_LANGUAGE)
    parser.add_argument("--weights", default="")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, t: Translator, settings: Settings) -> int:
    updates = {}
    try:
        for entry in filter(None, args.weights.split(",")):
            name, value = entry.split("=", 1)
            if name not in FEATURES:
                raise ValueError(name)
            updates[name + "_weight"] = float(value)
    except ValueError as exc:
        raise LocalizedError("fatigue.invalid_weights") from exc
    settings = replace(settings, fatigue=replace(settings.fatigue, **updates))
    weights(settings.fatigue)
    spec = str(settings.camera.index) if args.source is None else args.source
    source = open_source(spec, settings.camera)
    clock = frame_clock(source)
    pipeline = BlinkPipeline(settings)
    pipeline.start_calibration()
    changes = []
    maximum = None
    previous = None
    last = None
    try:
        with source, pipeline:
            while (raw := source.read()) is not None:
                frame = stamp(raw, clock)
                last = pipeline.process(frame)
                result = last.fatigue
                state = (result.level, result.override)
                if state != previous:
                    changes.append((last.timestamp, result))
                    previous = state
                if result.index is not None:
                    maximum = max(maximum or 0.0, result.index)
                value = "—" if result.index is None else f"{result.index:.0f}"
                lines = [t("fatigue.title") + ": " + value, t(result.level.message_key)]
                if last.status_key:
                    lines.append(t(last.status_key, **last.status_params))
                if result.override:
                    lines.append(t("fatigue.override"))
                lines.append(t("hud.quit"))
                canvas = render_frame(frame.image, pipeline.last_result, mirror=True, lines=lines)
                color = FATIGUE_PALETTE[result.level.value].lstrip("#")
                rgb = tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))
                cv2.circle(canvas, (canvas.shape[1] - 40, 40), 24, rgb[::-1], -1)
                cv2.imshow(WINDOW, canvas)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            else:
                print(t("camera.source_ended"))
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    for timestamp, result in changes:
        print(t("fatigue.timeline", time=f"{timestamp:.2f}", level=t(result.level.message_key),
                value="—" if result.index is None else f"{result.index:.2f}", override=result.override or "—"))
    print(t("fatigue.maximum", value="—" if maximum is None else f"{maximum:.2f}"))
    print(t("fatigue.components"))
    if last is not None:
        for c in last.fatigue.components:
            print(t("fatigue.component", name=t(FEATURE_KEYS[c.name]),
                    raw="—" if c.raw_value is None else f"{c.raw_value:.3f}",
                    score="—" if c.sub_score is None else f"{c.sub_score:.3f}",
                    weight=c.weight, available=t("bool.yes") if c.available else t("bool.no")))
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    t = Translator(args.lang)
    try:
        return run(args, t, Settings.load())
    except LocalizedError as exc:
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
