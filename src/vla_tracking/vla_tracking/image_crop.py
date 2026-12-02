"""
Centre crop to a target aspect ratio, shared by the backend and the viz node.

The groupnav checkpoint was trained on 4:3 frames (640x480) that the model
squeezes to 448x256 without keeping the aspect ratio, so people appear 1.31x
wider than they are. A 16:9 camera squeezed the same way shows them at their
true width, i.e. thinner than in training. Cropping the centre to 4:3 first
restores the training geometry, at the cost of horizontal field of view
[our choice; ProjectDocs/proposals/camera_gap_groupfpv_vs_evt_20261130.md].
"""

from typing import Tuple


def crop_box(width: int, height: int, aspect: float) -> Tuple[int, int, int, int]:
    """
    Return (x0, y0, crop_width, crop_height) of the centred crop.

    aspect is width / height; 0 or less returns the whole frame. A frame
    wider than the aspect loses its sides, a taller one its top and bottom.
    """
    if aspect <= 0.0 or width <= 0 or height <= 0:
        return 0, 0, width, height
    if width / height > aspect:
        crop_w = int(round(height * aspect))
        return (width - crop_w) // 2, 0, crop_w, height
    crop_h = int(round(width / aspect))
    return 0, (height - crop_h) // 2, width, crop_h
