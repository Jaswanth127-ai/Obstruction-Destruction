"""Helpers shared by the detection pipeline.

`complexity_score` is a faithful port of CamOcclusionDetector's
ComplexityDetector:
https://github.com/ChenZhouUC/CamOcclusionDetector/blob/master/src/OcclusionDetector.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    """An axis-aligned bounding box in a specific frame's pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def dilated(self, pad_px: int, frame_width: int, frame_height: int) -> "Box":
        return Box(
            x1=max(0, self.x1 - pad_px),
            y1=max(0, self.y1 - pad_px),
            x2=min(frame_width, self.x2 + pad_px),
            y2=min(frame_height, self.y2 + pad_px),
            confidence=self.confidence,
        )

    def scaled(self, scale_x: float, scale_y: float) -> "Box":
        return Box(
            x1=int(round(self.x1 * scale_x)),
            y1=int(round(self.y1 * scale_y)),
            x2=int(round(self.x2 * scale_x)),
            y2=int(round(self.y2 * scale_y)),
            confidence=self.confidence,
        )

    def iou(self, other: "Box") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter_w, inter_h = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        union_area = self.area + other.area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0


def draw_filled_box(mask: np.ndarray, box: Box, value: int = 0) -> None:
    cv2.rectangle(mask, (box.x1, box.y1), (box.x2, box.y2), value, thickness=-1)


@dataclass(frozen=True)
class LargestBlob:
    area_px: int
    bbox: Optional[Box]


def largest_connected_component(binary_mask: np.ndarray) -> LargestBlob:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return LargestBlob(area_px=0, bbox=None)

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = int(np.argmax(areas)) + 1
    area_px = int(stats[largest_idx, cv2.CC_STAT_AREA])
    x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
    y = int(stats[largest_idx, cv2.CC_STAT_TOP])
    w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
    h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
    return LargestBlob(area_px=area_px, bbox=Box(x, y, x + w, y + h))


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def complexity_metrics(
    bgr_frame: np.ndarray,
    size: tuple[int, int] = (160, 120),
    super_pixel_set: tuple[int, int] = (12, 9),
    flat_cell_threshold: float = 0.02,
) -> tuple[float, float, float]:
    """Faithful port of CamOcclusionDetector.ComplexityDetector.

    Source:
      https://github.com/ChenZhouUC/CamOcclusionDetector/blob/master/src/OcclusionDetector.py

    Returns:
      score: upstream ComplexityDetector score in [0, 1]
             HIGH => occluded, LOW => exposed
      mean_edge: fraction of Sobel-edge pixels after threshold (0..1)
      flat_cell_ratio: fraction of super-pixels with almost no edges.
                       Useful for *partial* near-field covers (hand covering
                       only part of the lens) where global mean_edge is not
                       near zero yet.
    """
    if bgr_frame is None or bgr_frame.size == 0:
        return 1.0, 0.0, 1.0

    # resize
    frame = cv2.resize(bgr_frame, size)

    # channel extraction (HSV Value)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _ch1, _ch2, ch3 = cv2.split(frame)
    frame = cv2.GaussianBlur(ch3, (5, 5), 0)

    # edge detection
    sobel_x = cv2.Sobel(frame, cv2.CV_16S, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(frame, cv2.CV_16S, 0, 1, ksize=3)
    abs_x = cv2.convertScaleAbs(sobel_x)
    abs_y = cv2.convertScaleAbs(sobel_y)
    dst = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)

    # thresholding
    _ret, thresh = cv2.threshold(dst, 50, 1, cv2.THRESH_BINARY)
    mean_edge = float(np.mean(thresh))

    # super pixel setting
    w_num_pixel = size[0] / super_pixel_set[0]
    h_num_pixel = size[1] / super_pixel_set[1]
    score_mat = np.zeros(super_pixel_set[::-1], dtype=np.float64)
    for w in range(super_pixel_set[0]):
        for h in range(super_pixel_set[1]):
            cell = thresh[
                round(h_num_pixel * h): round(h_num_pixel * (h + 1)),
                round(w_num_pixel * w): round(w_num_pixel * (w + 1)),
            ]
            score_mat[h, w] = float(np.mean(cell)) if cell.size else 0.0

    flat_cell_ratio = float(np.mean(score_mat <= flat_cell_threshold))

    divider = float(np.mean(score_mat)) * 2.0
    if divider > 0:
        score = float(np.std(score_mat)) / divider
    else:
        score = 1.0
    return min(1.0, score), mean_edge, flat_cell_ratio


def complexity_score(
    bgr_frame: np.ndarray,
    size: tuple[int, int] = (160, 120),
    super_pixel_set: tuple[int, int] = (12, 9),
) -> float:
    """Upstream ComplexityDetector score only."""
    score, _, _ = complexity_metrics(bgr_frame, size=size, super_pixel_set=super_pixel_set)
    return score
