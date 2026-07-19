"""Interactive range annotator for obstruction benchmark videos.

Marks ONE obstructed time range per video (enough for event + frame metrics).

Usage (from project root, with obsenv active):
  python benchmark/annotate_ranges.py
  python benchmark/annotate_ranges.py A5.mp4

Keys while a video plays:
  space  - pause / resume
  [      - mark obstructed START at current time
  ]      - mark obstructed END at current time
  s      - save current marks to labels.csv
  n      - next video (auto-saves)
  p      - previous video (auto-saves)
  q      - quit (auto-saves)
"""

from __future__ import annotations

import csv
import os
import sys

import cv2

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATASET_DIR = os.path.join(_PROJECT_ROOT, "Bench_marking dataset", "dataset")
_LABELS_PATH = os.path.join(_PROJECT_ROOT, "benchmark", "labels.csv")


def _load_labels(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["video"]] = row
    return rows


def _save_labels(path: str, rows: dict[str, dict]) -> None:
    fieldnames = ["video", "obstructed_start_s", "obstructed_end_s", "notes"]
    videos = sorted(rows.keys(), key=lambda v: (len(v), v))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for video in videos:
            r = rows[video]
            writer.writerow({
                "video": video,
                "obstructed_start_s": r.get("obstructed_start_s", "") or "",
                "obstructed_end_s": r.get("obstructed_end_s", "") or "",
                "notes": r.get("notes", "") or "",
            })
    print(f"Saved labels -> {path}", flush=True)


def _list_videos() -> list[str]:
    return sorted(
        [n for n in os.listdir(_DATASET_DIR) if n.lower().endswith(".mp4")],
        key=lambda v: (len(v), v),
    )


def _fmt(t: float | None) -> str:
    return "" if t is None else f"{t:.2f}"


def annotate_one(video_name: str, rows: dict[str, dict]) -> str:
    path = os.path.join(_DATASET_DIR, video_name)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if fps > 0 else 0.0

    row = rows.setdefault(video_name, {
        "video": video_name,
        "obstructed_start_s": "",
        "obstructed_end_s": "",
        "notes": "",
    })
    start = float(row["obstructed_start_s"]) if row.get("obstructed_start_s") else None
    end = float(row["obstructed_end_s"]) if row.get("obstructed_end_s") else None

    paused = False
    frame_idx = 0
    wait_ms = max(1, int(round(1000.0 / fps))) if fps > 1 else 33

    print(
        f"\n=== {video_name} ({duration:.1f}s, {total} frames @ {fps:.1f} fps) ===\n"
        "  space=pause  [=start  ]=end  s=save  n=next  p=prev  q=quit",
        flush=True,
    )

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                continue
            frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                paused = False
                continue
            # stay on same frame while paused
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        t = frame_idx / fps if fps > 0 else 0.0
        vis = frame.copy()
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.putText(
            vis,
            f"{video_name}  t={t:.2f}s / {duration:.1f}s  frame={frame_idx}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        cv2.putText(
            vis,
            f"START={_fmt(start)}s   END={_fmt(end)}s   {'PAUSED' if paused else 'PLAY'}",
            (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
        )
        # timeline bar
        bar_y = h - 20
        cv2.rectangle(vis, (20, bar_y - 8), (w - 20, bar_y + 8), (80, 80, 80), -1)
        if duration > 0:
            x_now = 20 + int((w - 40) * (t / duration))
            if start is not None and end is not None and end > start:
                x0 = 20 + int((w - 40) * (start / duration))
                x1 = 20 + int((w - 40) * (end / duration))
                cv2.rectangle(vis, (x0, bar_y - 8), (x1, bar_y + 8), (0, 0, 220), -1)
            cv2.line(vis, (x_now, bar_y - 14), (x_now, bar_y + 14), (0, 255, 0), 2)

        cv2.imshow("Annotate obstruction ranges", vis)
        key = cv2.waitKey(0 if paused else wait_ms) & 0xFF

        if key == ord(" "):
            paused = not paused
        elif key == ord("["):
            start = round(t, 2)
            print(f"  START = {start:.2f}s", flush=True)
        elif key == ord("]"):
            end = round(t, 2)
            print(f"  END   = {end:.2f}s", flush=True)
        elif key == ord("s"):
            row["obstructed_start_s"] = _fmt(start)
            row["obstructed_end_s"] = _fmt(end)
            _save_labels(_LABELS_PATH, rows)
        elif key == ord("n"):
            row["obstructed_start_s"] = _fmt(start)
            row["obstructed_end_s"] = _fmt(end)
            _save_labels(_LABELS_PATH, rows)
            cap.release()
            return "next"
        elif key == ord("p"):
            row["obstructed_start_s"] = _fmt(start)
            row["obstructed_end_s"] = _fmt(end)
            _save_labels(_LABELS_PATH, rows)
            cap.release()
            return "prev"
        elif key == ord("q"):
            row["obstructed_start_s"] = _fmt(start)
            row["obstructed_end_s"] = _fmt(end)
            _save_labels(_LABELS_PATH, rows)
            cap.release()
            return "quit"

    return "quit"


def main() -> None:
    if not os.path.isdir(_DATASET_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {_DATASET_DIR}")

    videos = _list_videos()
    if not videos:
        raise FileNotFoundError(f"No mp4 files in {_DATASET_DIR}")

    rows = _load_labels(_LABELS_PATH)
    for v in videos:
        rows.setdefault(v, {
            "video": v,
            "obstructed_start_s": "",
            "obstructed_end_s": "",
            "notes": "",
        })

    start_name = sys.argv[1] if len(sys.argv) > 1 else videos[0]
    if start_name not in rows and not start_name.endswith(".mp4"):
        start_name = start_name + ".mp4"
    idx = videos.index(start_name) if start_name in videos else 0

    while 0 <= idx < len(videos):
        action = annotate_one(videos[idx], rows)
        if action == "next":
            idx += 1
        elif action == "prev":
            idx = max(0, idx - 1)
        else:
            break

    cv2.destroyAllWindows()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
