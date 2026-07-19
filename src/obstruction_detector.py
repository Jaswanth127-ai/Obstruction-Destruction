"""Obstruction detection driven by CamOcclusionDetector.ComplexityDetector.

Reference:
  https://github.com/ChenZhouUC/CamOcclusionDetector

Important:
  This does NOT detect "person present". It detects lens obstruction /
  loss of normal scene detail. An empty plain room can look similar to a
  cover unless we compare against a clear-room baseline from warmup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from background_model import BackgroundModel
from config import Config
from dog_detector import DogDetector
from utils import Box, complexity_metrics, draw_filled_box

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
    change_ratio: float = 0.0
    mean_diff: float = 0.0


class ObstructionDetector:
    def __init__(self, config: Config, dog_detector: DogDetector):
        self.config = config
        self.dog_detector = dog_detector
        self._state = CLEAR
        self._high_streak = 0
        self._low_streak = 0
        self._frame_index = 0
        self._baseline_edges = 0.0
        self._baseline_flat = 0.0
        self._edge_sum = 0.0
        self._flat_sum = 0.0
        self._edge_count = 0
        # Fast accumulate during warmup only; frozen afterward.
        self._bg = BackgroundModel(config.work_width, config.work_height, alpha=0.35)

    @property
    def state(self) -> str:
        return self._state

    def recalibrate(self, bgr_frame=None) -> None:
        """Reset state and re-learn the clear-room edge baseline."""
        self._state = CLEAR
        self._high_streak = 0
        self._low_streak = 0
        self._frame_index = 0
        self._baseline_edges = 0.0
        self._baseline_flat = 0.0
        self._edge_sum = 0.0
        self._flat_sum = 0.0
        self._edge_count = 0
        self._bg = BackgroundModel(
            self.config.work_width, self.config.work_height, alpha=0.35
        )

    def update(self, bgr_frame: np.ndarray, timestamp: Optional[float] = None) -> ObstructionResult:
        now = time.monotonic() if timestamp is None else timestamp
        cfg = self.config
        self._frame_index += 1

        work = cv2.resize(bgr_frame, (cfg.work_width, cfg.work_height))
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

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

        # Learn what a normal (possibly empty) clear room looks like.
        change_ratio = 0.0
        mean_diff = 0.0
        if warming_up:
            self._edge_sum += mean_edge
            self._flat_sum += flat_cell_ratio
            self._edge_count += 1
            self._baseline_edges = self._edge_sum / max(1, self._edge_count)
            self._baseline_flat = self._flat_sum / max(1, self._edge_count)
            self._bg.update(gray, paused=False)
        else:
            # Freeze reference after warmup; dog regions ignored in the diff.
            if self._bg.initialized:
                diff = cv2.absdiff(gray, self._bg.background_uint8)
                for box in dog_boxes:
                    draw_filled_box(diff, box, 0)
                mean_diff = float(np.mean(diff))
                change_ratio = float(np.mean(diff > cfg.reference_diff_threshold))

        baseline = self._baseline_edges
        baseline_flat = self._baseline_flat
        edges_dropped = (
            baseline > 1e-6
            and mean_edge <= baseline * cfg.edge_drop_ratio
        )
        mild_edges_dropped = (
            baseline > 1e-6
            and mean_edge <= baseline * cfg.mild_edge_drop_ratio
        )
        absolute_cover = mean_edge <= cfg.absolute_cover_edge

        # Trust ComplexityDetector only when the view got flatter than the
        # learned empty-room baseline (or is almost edge-free = full cover).
        low_edge_cover = absolute_cover or (
            mean_edge <= cfg.max_mean_edge_for_occlusion and edges_dropped
        )
        partial_cover = (
            edges_dropped
            and flat_cell_ratio >= cfg.min_flat_cell_ratio
            and raw_score >= cfg.partial_min_raw
        )
        # Wicker/fabric near-field: weave keeps edges mid-high, but flat cells
        # rise vs warmup while edges still drop moderately (A6 basket).
        flat_rose = flat_cell_ratio >= max(
            cfg.min_flat_for_textured,
            baseline_flat * cfg.flat_rise_ratio,
        )
        textured_cover = (
            mild_edges_dropped
            and flat_rose
            and raw_score >= cfg.textured_min_raw
        )
        # Mop/strings/etc.: textured blockers that do not flatten edges still
        # diverge strongly from the frozen clear-room reference.
        reference_cover = (
            not warming_up
            and change_ratio >= cfg.min_change_ratio
            and mean_diff >= cfg.min_mean_diff
        )
        cover_like = low_edge_cover or partial_cover or textured_cover or reference_cover

        # Gates decide cover; boost score so mid-raw partial covers (e.g. A5
        # cardboard, raw~0.50) still cross occlusion_trigger hysteresis.
        if cover_like:
            blended = min(1.0, 0.45 * raw_score + 0.55 * flat_cell_ratio)
            decision_score = max(raw_score, blended, cfg.occlusion_trigger)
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
            area_ratio=max(flat_cell_ratio, change_ratio),
            dog_boxes=dog_boxes,
            timestamp=now,
            state=state,
            complexity=raw_score,
            occlusion_likelihood=decision_score,
            edge_density=mean_edge,
            flat_cell_ratio=flat_cell_ratio,
            baseline_edges=baseline,
            warming_up=warming_up,
            warmup_progress=warmup_progress,
            texture_confirmed=cover_like,
            change_ratio=change_ratio,
            mean_diff=mean_diff,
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
