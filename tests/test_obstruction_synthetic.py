"""Tests for CamOcclusionDetector scoring with partial-cover support."""

import dataclasses
from typing import List, Optional

import cv2
import numpy as np
import pytest

from config import Config
from obstruction_detector import ObstructionDetector
from utils import Box, complexity_metrics

WORK_W, WORK_H = 320, 240


class FakeDogDetector:
    def __init__(self, boxes: Optional[List[Box]] = None):
        self._boxes = boxes or []

    def maybe_detect(self, bgr_frame, now=None) -> None:
        pass

    def get_active_dog_boxes(self, frame_width: int, frame_height: int, now=None) -> List[Box]:
        return list(self._boxes)


def make_test_config(**overrides) -> Config:
    base = Config(
        work_width=WORK_W,
        work_height=WORK_H,
        trigger_frames=3,
        clear_frames=4,
        dog_dilation_px=2,
        warmup_frames=5,
        occlusion_trigger=0.70,
        occlusion_clear=0.52,
        max_mean_edge_for_occlusion=0.25,
        absolute_cover_edge=0.03,
        edge_drop_ratio=0.60,
        min_flat_cell_ratio=0.28,
        flat_cell_threshold=0.02,
        partial_min_raw=0.45,
        mild_edge_drop_ratio=0.88,
        flat_rise_ratio=1.20,
        min_flat_for_textured=0.20,
        textured_min_raw=0.40,
        reference_diff_threshold=12,
        min_change_ratio=0.30,
        min_mean_diff=14.0,
        complexity_size=(160, 120),
        complexity_super_pixels=(12, 9),
    )
    return dataclasses.replace(base, **overrides)


def make_clear_room(seed: int = 0) -> np.ndarray:
    """Indoor-ish scene with enough edges to stay CLEAR (like a live webcam)."""
    rng = np.random.RandomState(seed)
    room = np.zeros((WORK_H, WORK_W, 3), dtype=np.uint8)
    for y in range(WORK_H):
        room[y, :] = (200 - y // 4, 195 - y // 4, 190 - y // 4)
    for x in range(0, WORK_W, 16):
        room[:, x : x + 1] = (40, 40, 40)
    for y in range(0, WORK_H, 20):
        room[y : y + 1, :] = (50, 50, 50)
    cv2.rectangle(room, (40, 30), (140, 160), (220, 220, 230), 2)
    cv2.rectangle(room, (200, 50), (280, 200), (80, 85, 90), -1)
    cv2.ellipse(room, (160, 150), (35, 70), 0, 0, 360, (110, 140, 170), -1)
    cv2.circle(room, (160, 70), 25, (100, 130, 160), -1)
    noise = rng.randn(WORK_H, WORK_W, 3) * 12
    return np.clip(room.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_flat_cover(value: int = 40) -> np.ndarray:
    return np.full((WORK_H, WORK_W, 3), value, dtype=np.uint8)


def make_partial_hand_cover(seed: int = 0) -> np.ndarray:
    """Soft hand covering ~1/3 FOV — matches live screenshot regime (high raw, edges~0.07)."""
    rng = np.random.RandomState(seed)
    room = np.zeros((WORK_H, WORK_W, 3), dtype=np.uint8)
    for y in range(WORK_H):
        room[y, :] = (200 - y // 4, 195 - y // 4, 190 - y // 4)
    cv2.rectangle(room, (40, 30), (140, 160), (220, 220, 230), 2)
    cv2.rectangle(room, (200, 50), (280, 200), (80, 85, 90), -1)
    cv2.ellipse(room, (160, 150), (35, 70), 0, 0, 360, (110, 140, 170), -1)
    cv2.circle(room, (160, 70), 25, (100, 130, 160), -1)
    room = cv2.GaussianBlur(room, (3, 3), 0)
    noise = rng.randn(WORK_H, WORK_W, 3) * 10
    room = np.clip(room.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    partial = room.copy()
    hand_w = 110
    hand = np.full((WORK_H, hand_w, 3), (42, 55, 75), dtype=np.uint8)
    hand = cv2.GaussianBlur(hand, (21, 21), 0)
    partial[:, :hand_w] = hand
    return partial


def warm_up(detector: ObstructionDetector, frame: np.ndarray, frames: int = 10) -> None:
    for _ in range(frames):
        detector.update(frame)


def test_complexity_detector_high_on_flat_low_on_textured():
    cx_tex, e_tex, f_tex = complexity_metrics(make_clear_room(0))
    cx_flat, e_flat, f_flat = complexity_metrics(make_flat_cover(30))
    assert cx_flat > 0.85
    assert e_flat < 0.02
    assert e_tex > e_flat
    assert f_flat > f_tex


def test_flat_cover_triggers_obstruction():
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    warm_up(detector, make_clear_room(0))

    cover = make_flat_cover(25)
    results = [detector.update(cover) for _ in range(config.trigger_frames + 2)]
    assert results[-1].is_obstructed


def test_partial_hand_cover_triggers_obstruction():
    """Matches the user's screenshot failure mode (raw~0.85+, edges~0.07)."""
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    warm_up(detector, make_clear_room(0))

    partial = make_partial_hand_cover()
    raw, edges, flat = complexity_metrics(partial)
    assert raw >= 0.70, f"fixture raw too low: {raw:.2f}"
    assert edges <= 0.10, f"fixture edges too high: {edges:.3f}"

    results = [detector.update(partial) for _ in range(config.trigger_frames + 3)]
    assert results[-1].is_obstructed, (
        f"partial cover should trigger, raw={raw:.2f} edges={edges:.3f} flat={flat:.2f} "
        f"score={results[-1].score:.2f}"
    )


def make_partial_box_cover(seed: int = 0) -> np.ndarray:
    """Near-field cardboard-like cover — A5 regime (raw~0.5, edges~0.22, flat~0.3)."""
    rng = np.random.RandomState(seed)
    room = make_clear_room(seed)
    # Keep feeder-like textured strip at bottom + hallway strip at top.
    box = room.copy()
    y1, y2 = 40, 190
    cardboard = np.full((y2 - y1, WORK_W, 3), (55, 95, 130), dtype=np.uint8)
    cardboard = cv2.GaussianBlur(cardboard, (51, 51), 0)
    noise = rng.randn(y2 - y1, WORK_W, 3) * 2
    cardboard = np.clip(cardboard.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    box[y1:y2, :] = cardboard
    return box


def test_partial_box_cover_triggers_obstruction():
    """A5-style mid-FOV cardboard with residual edges must still trigger."""
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    # Richer warmup baseline (more edges), like the A5 hallway scene.
    clear = make_clear_room(0)
    warm_up(detector, clear)

    partial = make_partial_box_cover()
    raw, edges, flat = complexity_metrics(partial)
    clear_edges = complexity_metrics(clear)[1]
    # Require a real edge drop vs clear scene, in the mid (not near-zero) band.
    assert edges < clear_edges * 0.75, (
        f"fixture must drop edges vs clear: edges={edges:.3f} clear={clear_edges:.3f}"
    )
    assert edges >= 0.05, f"fixture too much like full cover: edges={edges:.3f}"
    assert flat >= 0.25, f"fixture flat too low: {flat:.2f}"

    results = [detector.update(partial) for _ in range(config.trigger_frames + 3)]
    assert results[-1].is_obstructed, (
        f"box cover should trigger, raw={raw:.2f} edges={edges:.3f} flat={flat:.2f} "
        f"score={results[-1].score:.2f} cover={results[-1].texture_confirmed} "
        f"base={results[-1].baseline_edges:.3f}"
    )


def make_textured_wicker_cover(seed: int = 0) -> np.ndarray:
    """Near-field woven basket — A6 regime (weave edges, flat rise vs clear room)."""
    rng = np.random.RandomState(seed)
    room = make_clear_room(seed)
    cover = room.copy()
    y1, y2 = 50, 180
    band_h = y2 - y1
    basket = np.full((band_h, WORK_W, 3), (95, 145, 180), dtype=np.uint8)
    for x in range(0, WORK_W, 4):
        basket[:, x] = (45, 85, 115)
    for y in range(0, band_h, 5):
        basket[y, :] = (50, 90, 120)
    noise = rng.randn(band_h, WORK_W, 3) * 8
    basket = np.clip(basket.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cover[y1:y2, :] = basket
    return cover


def test_textured_wicker_cover_triggers_obstruction():
    """A6-style textured basket must trigger (mild-drop + flat-rise / cover gates)."""
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    clear = make_clear_room(0)
    warm_up(detector, clear)

    partial = make_textured_wicker_cover()
    raw, edges, flat = complexity_metrics(partial)
    _clear_raw, clear_edges, clear_flat = complexity_metrics(clear)
    assert edges < clear_edges, (
        f"fixture should drop edges: edges={edges:.3f} clear={clear_edges:.3f}"
    )
    assert flat >= clear_flat, f"fixture flat should rise: flat={flat:.2f} clear={clear_flat:.2f}"
    assert raw >= 0.40, f"fixture raw too low: {raw:.2f}"

    results = [detector.update(partial) for _ in range(config.trigger_frames + 3)]
    assert results[-1].is_obstructed, (
        f"wicker cover should trigger, raw={raw:.2f} edges={edges:.3f} flat={flat:.2f} "
        f"score={results[-1].score:.2f} cover={results[-1].texture_confirmed} "
        f"base_e={results[-1].baseline_edges:.3f}"
    )


def make_textured_mop_cover(seed: int = 0) -> np.ndarray:
    """Stringy near-field mop — A10 regime (adds edges; needs reference-diff)."""
    rng = np.random.RandomState(seed)
    room = make_clear_room(seed)
    cover = room.copy()
    # Dense high-contrast strings across mid FOV (keeps/raises edge density).
    for i in range(0, WORK_W, 3):
        x0 = i
        y0 = 30 + (i % 17)
        x1 = min(WORK_W - 1, i + 40)
        y1 = min(WORK_H - 1, 200 - (i % 13))
        color = (40 + (i % 50), 60 + (i % 40), 80 + (i % 30))
        cv2.line(cover, (x0, y0), (x1, y1), color, 2)
    noise = rng.randn(WORK_H, WORK_W, 3) * 10
    return np.clip(cover.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def test_textured_mop_cover_triggers_obstruction():
    """A10-style stringy mop must trigger via reference-diff even if edges rise."""
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    clear = make_clear_room(0)
    warm_up(detector, clear)

    partial = make_textured_mop_cover()
    clear_edges = complexity_metrics(clear)[1]
    mop_edges = complexity_metrics(partial)[1]
    # Fixture should not rely on edge-drop (mop strings keep edges high).
    assert mop_edges >= clear_edges * 0.85, (
        f"mop fixture should keep edges high: mop={mop_edges:.3f} clear={clear_edges:.3f}"
    )

    results = [detector.update(partial) for _ in range(config.trigger_frames + 3)]
    assert results[-1].is_obstructed, (
        f"mop cover should trigger, change={results[-1].change_ratio:.2f} "
        f"mean_diff={results[-1].mean_diff:.1f} edges={results[-1].edge_density:.3f} "
        f"cover={results[-1].texture_confirmed}"
    )


def test_textured_scene_stays_clear():
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    bg = make_clear_room(0)
    warm_up(detector, bg)

    results = [detector.update(make_clear_room(1)) for _ in range(20)]
    assert not any(r.is_obstructed for r in results)


def test_empty_room_same_as_baseline_stays_clear():
    """No person in frame is still CLEAR if the room matches warmup baseline."""
    config = make_test_config()
    detector = ObstructionDetector(config, FakeDogDetector())
    empty = make_clear_room(0)
    warm_up(detector, empty)
    results = [detector.update(make_clear_room(0)) for _ in range(20)]
    assert not any(r.is_obstructed for r in results)


def test_dog_region_excluded():
    config = make_test_config()
    dog_box = Box(x1=10, y1=10, x2=310, y2=230)
    detector = ObstructionDetector(config, FakeDogDetector(boxes=[dog_box]))
    warm_up(detector, make_clear_room(0))

    results = [detector.update(make_flat_cover(20)) for _ in range(20)]
    assert not any(r.is_obstructed for r in results)


def test_hysteresis_debounce():
    config = make_test_config(trigger_frames=3, clear_frames=4)
    detector = ObstructionDetector(config, FakeDogDetector())
    bg = make_clear_room(0)
    warm_up(detector, bg)

    cover = make_flat_cover(20)
    for _ in range(config.trigger_frames - 1):
        assert not detector.update(cover).is_obstructed

    assert detector.update(cover).is_obstructed
    assert detector.update(bg).is_obstructed

    for _ in range(config.clear_frames - 1):
        detector.update(bg)
    assert not detector.update(bg).is_obstructed


def test_warmup_no_false_trigger():
    config = make_test_config(warmup_frames=10)
    detector = ObstructionDetector(config, FakeDogDetector())
    result = detector.update(make_flat_cover(20))
    assert result.warming_up
    assert not result.is_obstructed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
