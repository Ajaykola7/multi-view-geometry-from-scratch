"""Matched points between two real pictures. This is the one part left to OpenCV: finding and describing corners."""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")


def corners(image, count=2000):
    """ORB corners and their descriptors."""
    import cv2

    found, described = cv2.ORB_create(nfeatures=count).detectAndCompute(image, None)
    return np.array([point.pt for point in found], dtype=float).reshape(-1, 2), described


def matches(first, second, ratio=0.8):
    """Pairs of corners whose descriptors are each other's nearest, with the nearest clearly better than the next.

    `first` and `second` are what `corners` returns. Returns two arrays of pixels, row for row.
    """
    import cv2

    (x1, d1), (x2, d2) = first, second
    if d1 is None or d2 is None or len(x1) < 2 or len(x2) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = [pair[0] for pair in matcher.knnMatch(d1, d2, k=2) if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    back = {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(d2, d1, k=1) if pair}
    kept = [m for m in forward if back.get(m.trainIdx) == m.queryIdx]
    return x1[[m.queryIdx for m in kept]].reshape(-1, 2), x2[[m.trainIdx for m in kept]].reshape(-1, 2)
