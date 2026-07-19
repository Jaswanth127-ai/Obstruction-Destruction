"""Configuration for CamOcclusionDetector-based obstruction detection.

Primary algorithm:
  https://github.com/ChenZhouUC/CamOcclusionDetector

Live webcam measurements:
  clear scene     => raw ~0.56-0.64, edges ~0.12-0.15
  partial cover   => raw ~0.85-0.95, edges ~0.05-0.09  (your screenshot)
  full lens cover => raw ~1.00,      edges ~0.00
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)


@dataclass
class Config:
    # --- Camera / capture ---
    camera_index: int = 0
    capture_width: int = 640
    capture_height: int = 480

    work_width: int = 320
    work_height: int = 240

    # Display window size (video/webcam preview only; detection uses full frame).
    display_width: int = 960
    display_height: int = 540

    # --- CamOcclusionDetector ComplexityDetector defaults ---
    complexity_size: tuple = (160, 120)
    complexity_super_pixels: tuple = (12, 9)

    # Decision thresholds (precision-biased: prefer fewer false occlusions).
    # Manager guidance: underconfident but accurate > overconfident screaming.
    # Hand-over-lens: raw~0.85-0.95, edges~0.05-0.09
    # Near-field cardboard (A5): raw~0.48-0.50, edges~0.22, flat~0.31-0.35
    # Textured wicker/fabric (A6): raw~0.42-0.43, edges~0.25-0.28, flat~0.23-0.25
    # A11-style occlusion (dog behind box) is still a valid positive.
    occlusion_trigger: float = 0.70
    occlusion_clear: float = 0.55
    # Absolute near-full cover (lens fully blocked).
    max_mean_edge_for_occlusion: float = 0.24
    absolute_cover_edge: float = 0.03
    # Compared to the empty-room baseline learned in warmup: edges must drop
    # to this fraction (or below) before we trust a cover.
    edge_drop_ratio: float = 0.58
    # Partial cover gate: enough flat super-pixels (hand/box blocking part
    # of the lens) while residual background still contributes some edges.
    flat_cell_threshold: float = 0.02
    min_flat_cell_ratio: float = 0.30
    partial_min_raw: float = 0.48
    # Textured near-field cover (wicker/fabric): slightly stricter than baseline.
    mild_edge_drop_ratio: float = 0.85
    flat_rise_ratio: float = 1.25
    min_flat_for_textured: float = 0.22
    textured_min_raw: float = 0.42
    # Reference-diff: keep thr=12 (stable change measure); gate with change+mdiff
    # so A2 clear (peak_ch~0.32, mdiff~15) stays out while A11 occlusion
    # (peak_ch~0.37, mdiff~22) still enters.
    reference_diff_threshold: int = 12
    min_change_ratio: float = 0.34
    min_mean_diff: float = 16.5

    warmup_frames: int = 15
    # Slightly slower to enter OBSTRUCTED; faster to leave (less lingering alarms).
    trigger_frames: int = 4
    clear_frames: int = 3

    # --- Dog detector (custom YOLOv5 last.pt) ---
    dog_detector_target_fps: float = 5.0
    dog_conf_threshold: float = 0.35
    dog_dilation_px: int = 24
    dog_track_decay: float = 0.92
    dog_track_min_confidence: float = 0.12
    dog_track_grace_seconds: float = 3.0
    dog_class_name: str = "dog"
    dog_weights_path: str = os.path.join(_PROJECT_ROOT, "last.pt")
    # YOLOv5 inference size (letterboxed). 320 matches the work frame scale.
    dog_detector_input_size: int = 320


CONFIG = Config()
