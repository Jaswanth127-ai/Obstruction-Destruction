"""Evaluate obstruction detector against range labels in labels.csv.

Usage (from project root, with obsenv active):
  python benchmark/evaluate.py
  python benchmark/evaluate.py --labels benchmark/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass

import cv2

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_PROJECT_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from config import CONFIG  # noqa: E402
from dog_detector import DogDetector  # noqa: E402
from obstruction_detector import ObstructionDetector  # noqa: E402

_DATASET_DIR = os.path.join(_PROJECT_ROOT, "Bench_marking dataset", "dataset")
_DEFAULT_LABELS = os.path.join(_PROJECT_ROOT, "benchmark", "labels.csv")


@dataclass
class VideoScore:
    video: str
    frames: int
    tp: int
    fp: int
    tn: int
    fn: int
    event_detected: bool
    has_gt_event: bool
    latency_s: float | None
    clear_latency_s: float | None

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def fpr(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else 0.0


def _load_labeled_rows(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            start = (row.get("obstructed_start_s") or "").strip()
            end = (row.get("obstructed_end_s") or "").strip()
            notes = (row.get("notes") or "").strip()
            # Empty range + "no obstruction" note => fully CLEAR video.
            if not start and not end:
                if "no obstruction" in notes.lower():
                    rows.append({
                        "video": row["video"],
                        "start": None,
                        "end": None,
                        "notes": notes,
                    })
                continue
            if not start or not end:
                continue
            rows.append({
                "video": row["video"],
                "start": float(start),
                "end": float(end),
                "notes": notes,
            })
    return rows


def _evaluate_video(
    video_path: str,
    start_s: float | None,
    end_s: float | None,
) -> VideoScore:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    dog = DogDetector(CONFIG)
    det = ObstructionDetector(CONFIG, dog)

    tp = fp = tn = fn = 0
    preds: list[bool] = []
    gts: list[bool] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != CONFIG.display_width or frame.shape[0] != CONFIG.display_height:
            frame = cv2.resize(
                frame, (CONFIG.display_width, CONFIG.display_height),
                interpolation=cv2.INTER_AREA,
            )
        t = i / fps if fps > 0 else 0.0
        if start_s is None or end_s is None:
            gt = False  # fully CLEAR video
        else:
            gt = start_s <= t <= end_s
        result = det.update(frame)
        pred = bool(result.is_obstructed)
        preds.append(pred)
        gts.append(gt)
        if pred and gt:
            tp += 1
        elif pred and not gt:
            fp += 1
        elif (not pred) and gt:
            fn += 1
        else:
            tn += 1
        i += 1
    cap.release()

    has_gt = (
        start_s is not None
        and end_s is not None
        and end_s > start_s
    )
    event_detected = has_gt and any(
        pred and gt for pred, gt in zip(preds, gts)
    )

    latency_s = None
    if has_gt and start_s is not None:
        for idx, (pred, gt) in enumerate(zip(preds, gts)):
            if gt and pred:
                latency_s = (idx / fps) - start_s
                break

    clear_latency_s = None
    if has_gt and end_s is not None:
        # first CLEAR prediction after ground-truth end
        end_frame = int(round(end_s * fps))
        for idx in range(end_frame, len(preds)):
            if not preds[idx]:
                clear_latency_s = (idx / fps) - end_s
                break

    return VideoScore(
        video=os.path.basename(video_path),
        frames=i,
        tp=tp, fp=fp, tn=tn, fn=fn,
        event_detected=event_detected,
        has_gt_event=has_gt,
        latency_s=latency_s,
        clear_latency_s=clear_latency_s,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate obstruction detector")
    parser.add_argument("--labels", default=_DEFAULT_LABELS)
    parser.add_argument("--dataset", default=_DATASET_DIR)
    args = parser.parse_args()

    labeled = _load_labeled_rows(args.labels)
    if not labeled:
        print(
            f"No labeled ranges in {args.labels}.\n"
            "Run:  python benchmark/annotate_ranges.py\n"
            "Mark [ start and ] end for each video, then re-run evaluate.",
            flush=True,
        )
        return

    print(f"Evaluating {len(labeled)} labeled video(s)...\n", flush=True)
    scores: list[VideoScore] = []
    for row in labeled:
        path = os.path.join(args.dataset, row["video"])
        if not os.path.isfile(path):
            print(f"SKIP missing file: {path}", flush=True)
            continue
        if row["start"] is None:
            print(f"  {row['video']}  GT=CLEAR (no obstruction) ...", flush=True)
        else:
            print(
                f"  {row['video']}  GT=[{row['start']:.2f}s, {row['end']:.2f}s] ...",
                flush=True,
            )
        scores.append(_evaluate_video(path, row["start"], row["end"]))

    if not scores:
        print("Nothing evaluated.", flush=True)
        return

    print("\n=== Per-video ===", flush=True)
    print(
        f"{'video':10} {'event':6} {'F1':>6} {'Prec':>6} {'Rec':>6} "
        f"{'FPR':>6} {'lat_s':>7} {'clr_s':>7}",
        flush=True,
    )
    for s in scores:
        event = "Y" if s.event_detected else ("N" if s.has_gt_event else "-")
        lat = f"{s.latency_s:.2f}" if s.latency_s is not None else "-"
        clr = f"{s.clear_latency_s:.2f}" if s.clear_latency_s is not None else "-"
        print(
            f"{s.video:10} {event:6} {s.f1:6.3f} {s.precision:6.3f} {s.recall:6.3f} "
            f"{s.fpr:6.3f} {lat:>7} {clr:>7}",
            flush=True,
        )

    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    tn = sum(s.tn for s in scores)
    fn = sum(s.fn for s in scores)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    events = [s for s in scores if s.has_gt_event]
    event_recall = (
        sum(1 for s in events if s.event_detected) / len(events) if events else 0.0
    )
    lats = [s.latency_s for s in scores if s.latency_s is not None]
    med_lat = sorted(lats)[len(lats) // 2] if lats else None

    print("\n=== Overall ===", flush=True)
    print(f"Event Recall:          {event_recall:.3f}  ({sum(1 for s in events if s.event_detected)}/{len(events)})", flush=True)
    print(f"Frame F1:              {f1:.3f}", flush=True)
    print(f"Frame Precision:       {prec:.3f}", flush=True)
    print(f"Frame Recall:          {rec:.3f}", flush=True)
    print(f"Frame FPR:             {fpr:.3f}", flush=True)
    print(
        f"Median Detect Latency: {med_lat:.2f}s" if med_lat is not None else "Median Detect Latency: -",
        flush=True,
    )


if __name__ == "__main__":
    main()
