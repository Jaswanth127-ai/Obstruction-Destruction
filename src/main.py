"""Live demo using CamOcclusionDetector.ComplexityDetector.

Usage:
  Webcam:  python -u src/main.py
  Video:   python -u src/main.py path/to/video.mp4

Keys:
  q - quit
  c - reset hysteresis / warmup baseline
  s - save snapshot
"""

from __future__ import annotations

import os
import sys
import time

import cv2

from config import CONFIG
from dog_detector import DogDetector
from obstruction_detector import ObstructionDetector, ObstructionResult
from utils import Box

_DEBUG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "debug_snapshots")


def _scale_box(box: Box, scale_x: float, scale_y: float) -> Box:
    return box.scaled(scale_x, scale_y)


def draw_overlays(frame, result: ObstructionResult, scale_x: float, scale_y: float, fps: float):
    h, w = frame.shape[:2]

    for box in result.dog_boxes:
        b = _scale_box(box, scale_x, scale_y)
        cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), (0, 200, 255), 2)
        cv2.putText(
            frame, "dog (excluded)", (b.x1, max(0, b.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA,
        )

    banner_color = (0, 0, 255) if result.is_obstructed else (0, 200, 0)
    label = "OBSTRUCTED" if result.is_obstructed else "CLEAR"

    cv2.rectangle(frame, (0, 0), (w, 40), banner_color, -1)
    cv2.putText(
        frame, label,
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA,
    )
    return frame


def _open_camera(index: int) -> cv2.VideoCapture:
    backends = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)

    last_cap = None
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        else:
            if cap is not None:
                cap.release()
        last_cap = cap
    return last_cap if last_cap is not None else cv2.VideoCapture(index)


def _open_source(video_path: str | None) -> tuple[cv2.VideoCapture, bool, int]:
    """Returns (capture, is_video, wait_ms)."""
    if video_path:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        print(f"Opening video: {video_path}", flush=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        wait_ms = max(1, int(round(1000.0 / fps))) if fps > 1 else 33
        return cap, True, wait_ms

    print(f"Opening camera index {CONFIG.camera_index}...", flush=True)
    cap = _open_camera(CONFIG.camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {CONFIG.camera_index}. "
            "Check CONFIG.camera_index in src/config.py."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.capture_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.capture_height)
    return cap, False, 1


def main() -> None:
    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    cap, is_video, wait_ms = _open_source(video_path)
    print("Source opened. Loading dog detector...", flush=True)

    dog_detector = DogDetector(CONFIG)
    detector = ObstructionDetector(CONFIG, dog_detector)

    last_fps_time = time.monotonic()
    frame_count = 0
    fps = 0.0
    display_size = (CONFIG.display_width, CONFIG.display_height)

    print(
        "CamOcclusionDetector live demo.\n"
        "  Detects lens obstruction, NOT whether a person is in frame.\n"
        "  Keep a clear (even empty) room view during warmup, or press 'c' to relearn it.\n"
        "  Keys: q=quit  c=reset/relearn baseline  s=save snapshot",
        flush=True,
    )
    if is_video:
        print(f"  Video pacing target wait={wait_ms} ms/frame (adaptive).", flush=True)

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if is_video:
                    print("End of video — looping.", flush=True)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    detector.recalibrate(None)
                    continue
                print("Failed to read frame; stopping.", flush=True)
                break

            # Downscale once for detection + display (source may be 1080p).
            if frame.shape[1] != display_size[0] or frame.shape[0] != display_size[1]:
                frame = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)

            result = detector.update(frame)

            frame_h, frame_w = frame.shape[:2]
            scale_x = frame_w / CONFIG.work_width
            scale_y = frame_h / CONFIG.work_height

            frame_count += 1
            now = time.monotonic()
            if now - last_fps_time >= 0.5:
                fps = frame_count / (now - last_fps_time)
                frame_count = 0
                last_fps_time = now

            display_frame = draw_overlays(frame, result, scale_x, scale_y, fps)
            cv2.imshow("Obstruction Detection", display_frame)

            # Pace video to source FPS; subtract time already spent processing.
            if is_video:
                elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
                delay = max(1, int(wait_ms - elapsed_ms))
            else:
                delay = 1
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                detector.recalibrate(frame)
                print("State reset. Hold a clear view for a moment.", flush=True)
            elif key == ord("s"):
                os.makedirs(_DEBUG_DIR, exist_ok=True)
                path = os.path.join(_DEBUG_DIR, f"snapshot_{int(time.time())}.png")
                cv2.imwrite(path, display_frame)
                print(f"Saved snapshot to {path}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
