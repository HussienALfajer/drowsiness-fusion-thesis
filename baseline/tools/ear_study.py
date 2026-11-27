"""Offline EAR study: the threshold, the camera distance and the head pose.

Developer tool — English output only, outside the i18n layer (see the language
policy in CLAUDE.md). It is not part of the deliverable; it produces the
numbers the threshold decisions in `calibration.py` quote, so that they are
measured rather than argued.

    .venv/Scripts/python.exe tools/ear_study.py recordings/*.mp4 --out data/ear_study.csv
    .venv/Scripts/python.exe tools/ear_study.py recordings/reference_normal.mp4 --bins 40

Per frame it writes both EAR variants, the normalised openness, and the head
pose. Per clip it prints:

* the **distribution** as a histogram, with the valley-to-peak ratio that says
  whether it is really bimodal — every later stage of this project assumes it
  is, so it is worth checking rather than believing;
* the **percentile thresholds** the prototype would derive, cross-checked
  against **Otsu's method**, which finds the split minimising the variance
  inside the two groups. Two independent methods landing in the same place is
  the evidence that the threshold is a property of the signal and not of the
  formula that produced it;
* the **correlation between pitch and EAR**, which is the measured size of the
  problem the pose gate exists to solve: looking down lowers the eyelid, and a
  strong negative correlation is exactly that effect.

Calibration is done per clip, on that clip's own samples, which is what the
live prototype does too.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from blinkdetect.calibration import Thresholds, mode_split
from blinkdetect.camera import VideoFileSource
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.ear import eye_openness
from blinkdetect.errors import CalibrationError, LocalizedError
from blinkdetect.i18n import Translator
from blinkdetect.landmarks import FaceLandmarkDetector
from blinkdetect.pose import estimate_pose

COLUMNS = (
    "clip", "frame", "time_s", "detected", "face_count",
    "ear_classic_left", "ear_classic_right", "ear_classic_mean",
    "ear_robust_left", "ear_robust_right", "ear_robust_mean",
    "asymmetry", "openness", "yaw_deg", "pitch_deg", "roll_deg", "pose_valid",
)

HISTOGRAM_WIDTH = 56


@dataclass
class ClipData:
    """Everything one clip produced, as columns rather than as rows."""

    name: str
    frames: int
    classic: np.ndarray
    robust: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    thresholds: Thresholds | None
    calibration_error: str | None
    rows: list[dict[str, object]]

    @property
    def detected(self) -> int:
        return len(self.classic)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ear_study.py",
        description="Measure the EAR distribution, its threshold and its "
                    "dependence on head pose over recorded clips.")
    parser.add_argument("clips", nargs="+",
                        help="video files; wildcards are expanded here too, "
                             "so the tool behaves the same in PowerShell")
    parser.add_argument("--out", default=None,
                        help="write the per-frame table to this CSV")
    parser.add_argument("--bins", type=int, default=30,
                        help="histogram resolution (default: 30)")
    parser.add_argument("--robust", dest="robust", action="store_true",
                        default=True,
                        help="study the three-pair variant (default)")
    parser.add_argument("--classic", dest="robust", action="store_false",
                        help="study the classic two-pair variant instead")
    return parser.parse_args(argv)


def expand(patterns: Sequence[str]) -> list[Path]:
    """Resolves the arguments, expanding any wildcard the shell left alone."""
    found: list[Path] = []
    for pattern in patterns:
        if any(character in pattern for character in "*?["):
            found.extend(Path(match) for match in sorted(glob.glob(pattern)))
        else:
            found.append(Path(pattern))
    return found


def analyse(path: Path, settings: Settings, robust: bool) -> ClipData:
    """One pass over a clip, collecting every value the study needs."""
    rows: list[dict[str, object]] = []
    classic: list[float] = []
    robust_values: list[float] = []
    yaw: list[float] = []
    pitch: list[float] = []
    frames = 0

    with VideoFileSource.open(path) as source, FaceLandmarkDetector() as detector:
        first: float | None = None
        while (frame := source.read()) is not None:
            frames += 1
            first = frame.timestamp if first is None else first
            result = detector.detect(frame)
            row: dict[str, object] = {
                "clip": path.name,
                "frame": frames,
                "time_s": round(frame.timestamp - first, 4),
                "detected": int(result.detected),
                "face_count": result.face_count,
            }

            if result.detected and result.points is not None:
                points = result.points
                sharp = eye_openness(points, robust=False)
                smooth = eye_openness(points, robust=True)
                pose = estimate_pose(points, (source.width, source.height),
                                     settings.pose)
                classic.append(sharp.mean)
                robust_values.append(smooth.mean)
                row.update({
                    "ear_classic_left": round(sharp.left, 5),
                    "ear_classic_right": round(sharp.right, 5),
                    "ear_classic_mean": round(sharp.mean, 5),
                    "ear_robust_left": round(smooth.left, 5),
                    "ear_robust_right": round(smooth.right, 5),
                    "ear_robust_mean": round(smooth.mean, 5),
                    "asymmetry": round(
                        (smooth if robust else sharp).asymmetry, 5),
                })
                if pose is not None:
                    yaw.append(pose.yaw)
                    pitch.append(pose.pitch)
                    row.update({
                        "yaw_deg": round(pose.yaw, 3),
                        "pitch_deg": round(pose.pitch, 3),
                        "roll_deg": round(pose.roll, 3),
                        "pose_valid": int(pose.valid),
                    })
            rows.append(row)

    values = robust_values if robust else classic
    thresholds: Thresholds | None = None
    error: str | None = None
    try:
        thresholds = Thresholds.from_samples(values, settings.signal)
    except CalibrationError as exc:
        error = exc.localize(Translator("en"))

    # The normalised openness needs the thresholds, which need every sample —
    # so it is filled in on a second pass over the rows we already have,
    # rather than by decoding the clip twice.
    if thresholds is not None:
        key = "ear_robust_mean" if robust else "ear_classic_mean"
        for row in rows:
            if key in row:
                row["openness"] = round(
                    thresholds.openness(float(row[key])), 4)  # type: ignore[arg-type]

    return ClipData(
        name=path.name,
        frames=frames,
        classic=np.asarray(classic, dtype=np.float64),
        robust=np.asarray(robust_values, dtype=np.float64),
        yaw=np.asarray(yaw, dtype=np.float64),
        pitch=np.asarray(pitch, dtype=np.float64),
        thresholds=thresholds,
        calibration_error=error,
        rows=rows,
    )


def save_csv(target: Path, rows: list[dict[str, object]]) -> None:
    """One table for all clips.

    `;` and `utf-8-sig` follow the project's CSV convention so the file opens
    in a German Excel without an import dialogue, but the decimals stay points:
    this is a developer table meant to be read back by NumPy, not the
    deliverable export that `recorder.py` will own.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS),
                                delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """The split between the two modes — the core's own, not a copy.

    `calibration.mode_split` is what the prototype actually calibrates with, so
    the study has to report that split and not a second implementation of it.
    """
    return mode_split(values, bins=bins)


def bimodality(values: np.ndarray, bins: int) -> tuple[float, float]:
    """`(valley / lower peak, valley / higher peak)` around the Otsu split.

    Both ratios well below 1 mean there is a real gap between two modes.
    A single blurred hump pushes them towards 1, which is the signal that the
    whole approach is in trouble on that recording.
    """
    counts, edges = np.histogram(values, bins=bins)
    split = otsu(values, bins=bins)
    index = int(np.searchsorted(edges, split)) - 1
    index = max(1, min(index, len(counts) - 2))
    below, above = counts[:index], counts[index:]
    if not len(below) or not len(above):
        return float("nan"), float("nan")
    valley = float(counts[index])
    low_peak, high_peak = float(below.max()), float(above.max())
    return (
        valley / low_peak if low_peak else float("nan"),
        valley / high_peak if high_peak else float("nan"),
    )


def histogram(values: np.ndarray, bins: int) -> list[str]:
    counts, edges = np.histogram(values, bins=bins)
    peak = max(1, int(counts.max()))
    return [
        f"  {edges[i]:6.3f} .. {edges[i + 1]:6.3f} |"
        f"{'#' * int(round(counts[i] / peak * HISTOGRAM_WIDTH)):<{HISTOGRAM_WIDTH}}"
        f" {counts[i]:5d}"
        for i in range(len(counts))
    ]


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2 or a.std() == 0.0 or b.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def describe(values: np.ndarray, label: str, bins: int) -> list[str]:
    if not len(values):
        return [f"  {label:<10s} no samples"]
    # "Open" is everything above the Otsu split; that is the phase whose
    # steadiness decides whether a threshold can be placed at all.
    split = otsu(values, bins=256)
    open_phase = values[values > split]
    return [
        f"  {label:<10s} mean {values.mean():.4f}  sd {values.std():.4f}  "
        f"min {values.min():.4f}  max {values.max():.4f}",
        f"  {'':<10s} p5 {np.percentile(values, 5):.4f}  "
        f"p85 {np.percentile(values, 85):.4f}  "
        f"separation {np.percentile(values, 85) - np.percentile(values, 5):.4f}",
        f"  {'':<10s} otsu {split:.4f}  "
        f"open phase: n {len(open_phase)}  mean {open_phase.mean():.4f}  "
        f"sd {open_phase.std():.4f}",
    ]


def report(data: ClipData, settings: Settings, robust: bool, bins: int) -> None:
    values = data.robust if robust else data.classic
    variant = "robust (3 pairs)" if robust else "classic (2 pairs)"
    rate = data.detected / data.frames * 100.0 if data.frames else 0.0

    print()
    print("=" * 78)
    print(f"{data.name}  —  {data.frames} frames, face in {data.detected} "
          f"({rate:.1f} %), studied variant: {variant}")
    print("=" * 78)

    print("\ndistribution")
    if len(values):
        print("\n".join(histogram(values, bins)))
        low, high = bimodality(values, bins)
        verdict = "bimodal" if max(low, high) < 0.35 else "NOT clearly bimodal"
        print(f"  valley/low-peak {low:.3f}   valley/high-peak {high:.3f}"
              f"   -> {verdict}")

    print("\nvalues")
    for line in describe(data.classic, "classic", bins):
        print(line)
    for line in describe(data.robust, "robust", bins):
        print(line)
    if len(data.classic) and len(data.robust):
        ratio = data.robust / np.where(data.classic == 0.0, np.nan, data.classic)
        print(f"  {'ratio':<10s} robust/classic {np.nanmean(ratio):.4f} "
              f"(sd {np.nanstd(ratio):.4f})")

    print("\nthresholds derived by the prototype")
    if data.thresholds is None:
        print(f"  calibration failed: {data.calibration_error}")
    else:
        t = data.thresholds
        print(f"  ear_closed {t.ear_closed:.4f} < perclos_closed "
              f"{t.perclos_closed:.4f} < t_close {t.t_close:.4f} "
              f"< t_open {t.t_open:.4f} < ear_open {t.ear_open:.4f}")
        print(f"  separation {t.separation:.4f} "
              f"(minimum {settings.signal.min_separation:.2f})")
        split = otsu(values, bins=256)
        print(f"  otsu {split:.4f} sits "
              f"{'inside' if t.t_close <= split <= t.t_open else 'OUTSIDE'} "
              f"the hysteresis band [{t.t_close:.4f}, {t.t_open:.4f}]")

    print("\nhead pose")
    if not len(data.pitch):
        print("  no pose could be estimated")
        return
    valid = np.mean(
        (np.abs(data.yaw) <= settings.pose.max_yaw_deg)
        & (np.abs(data.pitch) <= settings.pose.max_pitch_deg)) * 100.0
    print(f"  yaw   mean {data.yaw.mean():7.2f}  sd {data.yaw.std():5.2f}  "
          f"min {data.yaw.min():7.2f}  max {data.yaw.max():7.2f}")
    print(f"  pitch mean {data.pitch.mean():7.2f}  sd {data.pitch.std():5.2f}  "
          f"min {data.pitch.min():7.2f}  max {data.pitch.max():7.2f}")
    print(f"  frames inside the gate: {valid:.1f} %")

    # The correlation over all frames is confounded, and saying so is the
    # point of printing both: a closed eye changes the mesh the head model is
    # fitted to, so blinking alone moves the estimated pitch. Restricting to
    # open-eye frames removes the blink and leaves the gaze effect the gate is
    # actually about.
    split = otsu(values, bins=256)
    open_phase = values > split
    print(f"  corr(pitch, EAR)  all frames {correlation(data.pitch, values):+.3f}"
          f"   open-eye frames only "
          f"{correlation(data.pitch[open_phase], values[open_phase]):+.3f}")
    print(f"  corr(yaw,   EAR)  all frames {correlation(data.yaw, values):+.3f}"
          f"   open-eye frames only "
          f"{correlation(data.yaw[open_phase], values[open_phase]):+.3f}")
    print(f"  mean pitch while open {data.pitch[open_phase].mean():+.2f}, "
          f"while closed {data.pitch[~open_phase].mean():+.2f} "
          f"-> closing the eyes alone shifts the estimated pitch by "
          f"{data.pitch[~open_phase].mean() - data.pitch[open_phase].mean():+.2f} deg")

    if open_phase.sum() > 2 and data.pitch[open_phase].std() > 0.0:
        slope = float(np.polyfit(data.pitch[open_phase], values[open_phase], 1)[0])
        separation = (data.thresholds.separation if data.thresholds else float("nan"))
        print(f"  open-eye slope {slope:+.5f} EAR per degree of pitch"
              f"  ({abs(slope) / separation * 100:.1f} % of the separation "
              f"per degree, measured over a "
              f"{data.pitch[open_phase].ptp():.1f} deg range)")


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    settings = Settings.load()

    clips = expand(args.clips)
    missing = [str(clip) for clip in clips if not clip.exists()]
    if missing or not clips:
        print(f"no such clip: {', '.join(missing) or '(nothing matched)'}",
              file=sys.stderr)
        return 1

    rows: list[dict[str, object]] = []
    for clip in clips:
        try:
            data = analyse(clip, settings, args.robust)
        except LocalizedError as exc:
            print(exc.localize(Translator("en")), file=sys.stderr)
            return 1
        report(data, settings, args.robust, args.bins)
        rows.extend(data.rows)

    if args.out:
        target = Path(args.out)
        if not target.is_absolute():
            target = REPO_ROOT / target
        save_csv(target, rows)
        print(f"\nwrote {len(rows)} rows to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
