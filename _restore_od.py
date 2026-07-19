"""Obstruction detection driven by CamOcclusionDetector.ComplexityDetector.

Reference:
  https://github.com/ChenZhouUC/CamOcclusionDetector

Why an empty room can look OBSTRUCTED:
  ComplexityDetector scores HIGH when the image is simple (few edges).
  An empty soft wall/bedding scene is simple — same signal as a covered lens.
  People/objects usually add edges; empty rooms do not.

Fix:
  During warmup, learn the clear-room edge baseline. Only treat a frame as
  cover when edges drop well below that baseline (or are near zero).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from config import Config
from dog_detector import DogDetector
from utils import Box, complexity_metrics

CLEAR = "CLEAR"
OBSTRUCTED = "OBSTRUCTED"


@dataclass
class ObstructionResult:
    is_obstructed: bool
    score: float
    area_ratio: float
    dog_boxes: List[Box]
    timestamp: float
    state: str = CLEAR
    blob_bbox: Optional[Box] = None
    complexity: float = 0.0
    warming_up: bool = False
    warmup_progress: float = 1.0
    debug_mask: Optional[np.ndarray] = None
    texture_confirmed: bool = False
    detail_loss: float = 0.0
    edge_density: float = 0.0
    brightness_delta: float = 0.0
    frame_brightness_delta: float = 0.0
    occlusion_likelihood: float = 0.0
    baseline_edges: float = 0.0
    flat_cell_ratio: float = 0.0


class ObstructionDetector:
    def __init__(self, config: Config, dog_detector: DogDetector):
        self.config = config
        self.dog_detector = dog_detector
        self._state = CLEAR
        self._high_streak = 0
        self._low_streak = 0
        self._frame_index = 0
        self._baseline_edges = 0.0
        self._warmup_edge_samples: List[float] = []

    @property
    def state(self) -> str:
        return self._state

    def recalibrate(self, bgr_frame: np.ndarray) -> None:
        self._state = CLEAR
        self._high_streak = 0
        self._low_streak = 0
        self._frame_index = 0
        self._baseline_edges = 0.0
        self._warmup_edge_samples = []

    def update(self, bgr_frame: np.ndarray, timestamp: Optional[float] = None) -> ObstructionResult:
        now = time.monotonic() if timestamp is None else timestamp
        cfg = self.config
        self._frame_index += 1

        work = cv2.resize(bgr_frame, (cfg.work_width, cfg.work_height))

        self.dog_detector.maybe_detect(work, now)
        dog_boxes = self.dog_detector.get_active_dog_boxes(cfg.work_width, cfg.work_height, now)

        scored_frame = work.copy()
        for box in dog_boxes:
            h = max(0, box.y2 - box.y1)
            w = max(0, box.x2 - box.x1)
            if h == 0 or w == 0:
                continue
            yy, xx = np.mgrid[0:h, 0:w]
            pattern = ((xx // 8 + yy // 8) % 2) * 80 + 90
            scored_frame[box.y1:box.y2, box.x1:box.x2] = np.stack(
                [pattern, pattern, pattern], axis=-1
            ).astype(np.uint8)

        raw_score, mean_edge, flat_cell_ratio = complexity_metrics(
            scored_frame,
            size=cfg.complexity_size,
            super_pixel_set=cfg.complexity_super_pixels,
            flat_cell_threshold=cfg.flat_cell_threshold,
        )

        warming_up = self._frame_index <= cfg.warmup_frames
        warmup_progress = min(1.0, self._frame_index / max(1, cfg.warmup_frames))

        if warming_up:
            self._warmup_edge_samples.append(mean_edge)
            if self._frame_index == cfg.warmup_frames and self._warmup_edge_samples:
                self._baseline_edges = float(np.median(self._warmup_edge_samples))

        # Edges must fall vs clear-room baseline (or be near zero) before we
        # trust ComplexityDetector's high "simple scene" score as a cover.
        edge_floor = max(cfg.absolute_cover_edge, self._baseline_edges * cfg.edge_drop_ratio)
        edges_dropped = mean_edge <= edge_floor

        low_edge_cover = (
            edges_dropped
            and mean_edge <= cfg.max_mean_edge_for_occlusion
        )
        partial_cover = (
            edges_dropped
            and flat_cell_ratio >= cfg.min_flat_cell_ratio
            and raw_score >= cfg.partial_min_raw
        )
        cover_like = low_edge_cover or partial_cover

        if low_edge_cover:
            decision_score = raw_score
        elif partial_cover:
            decision_score = min(1.0, max(raw_score, 0.45 * raw_score + 0.55 * flat_cell_ratio))
        else:
            decision_score = min(raw_score, cfg.occlusion_clear - 0.01)

        if warming_up:
            is_obstructed = False
            state = CLEAR
        else:
            is_obstructed = self._advance_state_machine(decision_score)
            state = self._state

        return ObstructionResult(
            is_obstructed=is_obstructed,
            score=decision_score,
            area_ratio=flat_cell_ratio,
            dog_boxes=dog_boxes,
            timestamp=now,
            state=state,
            complexity=raw_score,
            occlusion_likelihood=decision_score,
            edge_density=mean_edge,
            flat_cell_ratio=flat_cell_ratio,
            baseline_edges=self._baseline_edges,
            warming_up=warming_up,
            warmup_progress=warmup_progress,
            texture_confirmed=cover_like,
        )

    def _advance_state_machine(self, score: float) -> bool:
        cfg = self.config
        if self._state == CLEAR:
            if score >= cfg.occlusion_trigger:
                self._high_streak += 1
                if self._high_streak >= cfg.trigger_frames:
                    self._state = OBSTRUCTED
                    self._low_streak = 0
            else:
                self._high_streak = 0
        else:
            if score <= cfg.occlusion_clear:
                self._low_streak += 1
                if self._low_streak >= cfg.clear_frames:
                    self._state = CLEAR
                    self._high_streak = 0
            else:
                self._low_streak = 0
        return self._state == OBSTRUCTED
