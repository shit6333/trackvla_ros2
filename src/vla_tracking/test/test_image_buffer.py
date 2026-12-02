"""Unit tests for the frame holders (LatestFrame, SharpestFrame)."""

import numpy as np

from vla_tracking.image_buffer import LatestFrame, SharpestFrame, sharpness


def _frame(blur: int, seed: int = 0) -> np.ndarray:
    """Return a textured RGB frame, box-blurred horizontally over `blur` pixels."""
    rng = np.random.default_rng(seed)
    img = (rng.random((240, 320)) * 255).astype(np.float32)
    if blur > 1:
        k = np.ones(blur, np.float32) / blur
        img = np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), 1, img)
    return np.repeat(img[..., None], 3, axis=2).astype(np.uint8)


def test_sharpness_drops_with_blur():
    assert sharpness(_frame(1)) > sharpness(_frame(5)) > sharpness(_frame(15))


def test_sharpest_frame_picks_sharpest_within_window():
    buf = SharpestFrame(window_s=0.25)
    ms = 1_000_000
    buf.put(_frame(15), 0)
    buf.put(_frame(1), 33 * ms)
    buf.put(_frame(9), 66 * ms)
    rgb, stamp = buf.take()
    assert stamp == 33 * ms
    assert buf.last_choice == (1, 3)
    assert buf.take() is None


def test_sharpest_frame_forgets_frames_outside_window():
    buf = SharpestFrame(window_s=0.1)
    ms = 1_000_000
    buf.put(_frame(1), 0)                # sharp but 300 ms older than the newest
    buf.put(_frame(15), 300 * ms)
    _, stamp = buf.take()
    assert stamp == 300 * ms


def test_sharpest_frame_counts_and_clear():
    buf = SharpestFrame(window_s=1.0)
    for i in range(3):
        buf.put(_frame(1, i), i)
    buf.clear()
    assert buf.take() is None
    assert buf.counters[0] == 3


def test_latest_frame_unchanged():
    buf = LatestFrame()
    buf.put(_frame(1), 1)
    buf.put(_frame(15), 2)
    assert buf.take()[1] == 2
