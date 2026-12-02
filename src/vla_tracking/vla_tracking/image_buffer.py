"""
Thread-safe holder for the most recent camera frame.

The node keeps one frame, not a queue. Inference is slower than a camera, so a
queue would only accumulate lag and eventually drive the base from imagery that
no longer describes the world. Dropping intermediate frames is the correct
behaviour here, and the temporal history that the model needs lives in the
backend instead (see D012).
"""

import threading
from typing import Optional, Tuple

import numpy as np


class LatestFrame:
    """Holds the newest frame, discarding any earlier one that was unused."""

    def __init__(self):
        """Create an empty holder."""
        self._lock = threading.Lock()
        self._rgb: Optional[np.ndarray] = None
        self._stamp_ns: int = 0
        self._dropped = 0
        self._received = 0

    def put(self, rgb: np.ndarray, stamp_ns: int) -> None:
        """Store a frame, counting the previous one as dropped if unused."""
        with self._lock:
            if self._rgb is not None:
                self._dropped += 1
            self._rgb = rgb
            self._stamp_ns = stamp_ns
            self._received += 1

    def take(self) -> Optional[Tuple[np.ndarray, int]]:
        """
        Remove and return the newest frame, or None when there is none.

        Taking rather than peeking is deliberate: it prevents a stalled camera
        from being silently re-inferred as though it were live.
        """
        with self._lock:
            if self._rgb is None:
                return None
            frame = (self._rgb, self._stamp_ns)
            self._rgb = None
            return frame

    def clear(self) -> None:
        """Discard any held frame, for example when a task is replaced."""
        with self._lock:
            self._rgb = None

    @property
    def counters(self) -> Tuple[int, int]:
        """Return the number of frames received and dropped unused."""
        with self._lock:
            return self._received, self._dropped


def sharpness(rgb: np.ndarray, width: int = 320) -> float:
    """
    Variance of the Laplacian of a downscaled grey image: higher = sharper.

    Motion blur removes high frequencies, which lowers this score. The image is
    downscaled first so the cost stays around a millisecond per frame and
    sensor noise does not dominate. Scores compare frames of one camera only.
    """
    import cv2

    h, w = rgb.shape[:2]
    if w > width:
        rgb = cv2.resize(rgb, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_32F).var())


class SharpestFrame(LatestFrame):
    """
    Holds the frames of the last `window_s` seconds and hands out the sharpest.

    A drop-in for LatestFrame against motion blur: the node takes one frame per
    inference step, and among the frames that arrived since the previous take
    (no older than window_s before the newest) it returns the one with the
    highest sharpness(). The returned stamp is that frame's own, so the age
    check still sees how old the chosen image is. window_s bounds the extra
    latency; window_s <= 0 behaves like LatestFrame.
    """

    def __init__(self, window_s: float, max_frames: int = 16):
        """Create an empty holder keeping at most max_frames candidates."""
        super().__init__()
        self._window_ns = int(window_s * 1e9)
        self._max_frames = max_frames
        self._frames: list = []        # (score, stamp_ns, rgb)
        self.last_choice: Tuple[int, int] = (0, 0)   # (index from newest, candidates)

    def put(self, rgb: np.ndarray, stamp_ns: int) -> None:
        """Score and store a frame, dropping candidates outside the window."""
        score = sharpness(rgb) if self._window_ns > 0 else 0.0
        with self._lock:
            self._received += 1
            self._frames.append((score, stamp_ns, rgb))
            limit = stamp_ns - self._window_ns
            keep = [f for f in self._frames if f[1] >= limit][-self._max_frames:]
            self._dropped += len(self._frames) - len(keep)
            self._frames = keep

    def take(self) -> Optional[Tuple[np.ndarray, int]]:
        """Remove all candidates and return the sharpest, or None when there is none."""
        with self._lock:
            if not self._frames:
                return None
            best = max(range(len(self._frames)), key=lambda i: self._frames[i][0])
            self.last_choice = (len(self._frames) - 1 - best, len(self._frames))
            self._dropped += len(self._frames) - 1
            _, stamp_ns, rgb = self._frames[best]
            self._frames = []
            return rgb, stamp_ns

    def clear(self) -> None:
        """Discard all held frames."""
        with self._lock:
            self._frames = []
