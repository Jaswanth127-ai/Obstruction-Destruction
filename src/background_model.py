"""Slow-updating background reference model.

The reference represents "what this scene normally looks like" over a
timescale of many seconds (governed by `alpha`), not the previous frame.
That is what lets legitimate slow scene changes (furniture moved, daylight
drifting) get absorbed as normal instead of repeatedly flagged, while still
reacting to a genuinely new, persistent obstruction.

Critically, updates must be paused whenever the system currently believes it
is obstructed (see ObstructionDetector) - otherwise a persistent obstruction
would slowly blend into the background and the diff would shrink to zero,
causing the system to "learn" the obstruction as normal and silently stop
reporting it.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class BackgroundModel:
    def __init__(self, width: int, height: int, alpha: float = 0.02):
        self.width = width
        self.height = height
        self.alpha = alpha
        self._background: Optional[np.ndarray] = None  # float32, single channel

    @property
    def initialized(self) -> bool:
        return self._background is not None

    @property
    def background_uint8(self) -> np.ndarray:
        if self._background is None:
            return np.zeros((self.height, self.width), dtype=np.uint8)
        return cv2.convertScaleAbs(self._background)

    def recalibrate(self, gray_frame: np.ndarray) -> None:
        """Snap the reference to the current frame instantly."""
        self._background = gray_frame.astype(np.float32)

    def update(self, gray_frame: np.ndarray, paused: bool = False) -> None:
        if self._background is None:
            self.recalibrate(gray_frame)
            return
        if paused:
            return
        cv2.accumulateWeighted(gray_frame.astype(np.float32), self._background, self.alpha)

    def diff_mask(self, gray_frame: np.ndarray, threshold: int) -> np.ndarray:
        """Binary (0/255) mask of pixels that differ from the reference by
        more than `threshold` intensity levels.
        """
        if self._background is None:
            return np.zeros_like(gray_frame, dtype=np.uint8)
        diff = cv2.absdiff(gray_frame, self.background_uint8)
        _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        return mask
