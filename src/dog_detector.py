"""Dog localization stage.

`DogDetector` is deliberately a thin, stable interface
(`get_active_dog_boxes()`) around a swappable detection source. The rest of
the pipeline only depends on that interface, never on how the boxes were
produced.

Internals use the custom YOLOv5 weights (`last.pt`) via torch.hub, throttled
to ~5 FPS to match the real system's inference cadence. Sticky decaying
tracks bridge gaps between sparse detections (especially when the dog is
very close to the camera and hardest to recognize).
"""

from __future__ import annotations

import os
import pathlib
import time
from typing import Any, List, Optional

import numpy as np

from config import Config
from utils import Box

# Checkpoints trained on Linux pickle PosixPath; allow load on Windows.
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc, assignment]


class DogTrack:
    def __init__(self, box: Box, now: float):
        self.box = box
        self.confidence = box.confidence
        self.last_update_time = now

    def update_from_detection(self, box: Box, now: float) -> None:
        self.box = box
        self.confidence = max(box.confidence, self.confidence)
        self.last_update_time = now

    def decay(self, now: float, decay_rate: float) -> None:
        # Exponential decay per elapsed second, so it's consistent even if
        # the detector's own cadence varies slightly.
        elapsed = max(0.0, now - self.last_update_time)
        self.confidence *= decay_rate ** max(elapsed, 0.0)

    def is_active(self, now: float, min_confidence: float, grace_seconds: float) -> bool:
        if now - self.last_update_time > grace_seconds:
            return False
        return self.confidence >= min_confidence


class DogDetector:
    def __init__(self, config: Config):
        self._config = config
        self._model: Any = None
        self._dog_class_ids: List[int] = []
        self._tracks: List[DogTrack] = []
        self._last_detect_time: float = -1e9
        self._min_detect_interval = 1.0 / max(config.dog_detector_target_fps, 0.001)
        self._load_model()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def _load_model(self) -> None:
        weights = self._config.dog_weights_path
        if not os.path.isfile(weights):
            print(
                "[DogDetector] YOLOv5 weights not found at "
                f"{weights}. Place last.pt there (or update CONFIG.dog_weights_path). "
                "Falling back to no dog detection for now."
            )
            return
        try:
            import torch
        except ImportError:
            print(
                "[DogDetector] torch is not installed. Run "
                "`pip install -r requirements.txt`. Falling back to no dog detection."
            )
            return

        print(f"[DogDetector] Loading YOLOv5 weights: {weights}", flush=True)
        # torch.hub YOLOv5 also has a top-level `utils` package. Our project
        # ships `src/utils.py`, which shadows it if `src` is on sys.path.
        model = self._load_yolov5_hub(torch, weights)
        model.conf = float(self._config.dog_conf_threshold)
        model.iou = 0.45
        # Prefer CPU/GPU already chosen by torch; keep eval mode.
        model.eval()
        self._model = model

        names = model.names
        if isinstance(names, dict):
            name_map = {int(k): str(v).lower() for k, v in names.items()}
        else:
            name_map = {i: str(n).lower() for i, n in enumerate(names)}

        target = self._config.dog_class_name.lower()
        self._dog_class_ids = [i for i, n in name_map.items() if n == target]
        if not self._dog_class_ids:
            # Custom single-class dog models often use class 0 named "dog";
            # if names don't match, accept all classes from this checkpoint.
            self._dog_class_ids = list(name_map.keys())
            print(
                f"[DogDetector] Class '{target}' not in {name_map}; "
                f"using all classes {self._dog_class_ids}.",
                flush=True,
            )
        else:
            print(f"[DogDetector] Dog class ids: {self._dog_class_ids} names={name_map}", flush=True)

    @staticmethod
    def _load_yolov5_hub(torch_mod: Any, weights: str) -> Any:
        """Load YOLOv5 without letting `src/utils.py` shadow hub `utils`."""
        import sys

        src_dir = os.path.normpath(os.path.dirname(os.path.abspath(__file__)))
        path_saved = sys.path[:]
        sys.path = [
            p for p in sys.path
            if os.path.normpath(os.path.abspath(p)) != src_dir
        ]

        our_utils = {
            name: mod for name, mod in list(sys.modules.items())
            if name == "utils" or name.startswith("utils.")
        }
        for name in our_utils:
            del sys.modules[name]

        try:
            return torch_mod.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=weights,
                trust_repo=True,
                verbose=False,
            )
        finally:
            sys.path[:] = path_saved
            # Drop hub utils entries, then put our project utils back.
            for name in list(sys.modules):
                if name == "utils" or name.startswith("utils."):
                    del sys.modules[name]
            sys.modules.update(our_utils)

    def maybe_detect(self, bgr_frame: np.ndarray, now: Optional[float] = None) -> None:
        """Run detection if enough time has passed since the last run
        (time-based throttling, so the effective rate stays correct
        regardless of the camera's actual FPS), and fold results into the
        sticky tracks. Safe to call every frame.
        """
        now = time.monotonic() if now is None else now
        for track in self._tracks:
            track.decay(now, self._config.dog_track_decay)
        self._tracks = [
            t for t in self._tracks
            if t.is_active(now, self._config.dog_track_min_confidence, self._config.dog_track_grace_seconds)
        ]

        if self._model is None:
            return
        if now - self._last_detect_time < self._min_detect_interval:
            return
        self._last_detect_time = now

        boxes = self._run_inference(bgr_frame)
        for box in boxes:
            matched = self._match_track(box)
            if matched is not None:
                matched.update_from_detection(box, now)
            else:
                self._tracks.append(DogTrack(box, now))

    def _match_track(self, box: Box) -> Optional[DogTrack]:
        best_track, best_iou = None, 0.0
        for track in self._tracks:
            iou = track.box.iou(box)
            if iou > best_iou:
                best_track, best_iou = track, iou
        return best_track if best_iou > 0.1 else None

    def _run_inference(self, bgr_frame: np.ndarray) -> List[Box]:
        h, w = bgr_frame.shape[:2]
        # YOLOv5 hub AutoShape accepts BGR numpy (OpenCV) images.
        results = self._model(bgr_frame, size=self._config.dog_detector_input_size)
        pred = results.xyxy[0]
        if pred is None or len(pred) == 0:
            return []

        # Detach to CPU numpy: [N, 6] => x1,y1,x2,y2,conf,cls
        if hasattr(pred, "cpu"):
            pred = pred.cpu().numpy()
        else:
            pred = np.asarray(pred)

        boxes: List[Box] = []
        for row in pred:
            x1, y1, x2, y2, confidence, class_id = row[:6]
            if int(class_id) not in self._dog_class_ids:
                continue
            if float(confidence) < self._config.dog_conf_threshold:
                continue
            boxes.append(Box(
                x1=int(max(0, x1)),
                y1=int(max(0, y1)),
                x2=int(min(w, x2)),
                y2=int(min(h, y2)),
                confidence=float(confidence),
            ))
        return boxes

    def get_raw_dog_boxes(self, now: Optional[float] = None) -> List[Box]:
        """Un-dilated boxes, for display/debugging purposes."""
        now = time.monotonic() if now is None else now
        return [
            t.box for t in self._tracks
            if t.is_active(now, self._config.dog_track_min_confidence, self._config.dog_track_grace_seconds)
        ]

    def get_active_dog_boxes(self, frame_width: int, frame_height: int, now: Optional[float] = None) -> List[Box]:
        """Dilated boxes to exclude from the obstruction candidate mask."""
        now = time.monotonic() if now is None else now
        pad = self._config.dog_dilation_px
        return [
            t.box.dilated(pad, frame_width, frame_height) for t in self._tracks
            if t.is_active(now, self._config.dog_track_min_confidence, self._config.dog_track_grace_seconds)
        ]
