"""Made-up scenes with the answer known: points, two cameras, and what each camera sees."""

from __future__ import annotations

import numpy as np

from . import geometry

K = np.array([[707.0, 0.0, 602.0], [0.0, 707.0, 183.0], [0.0, 0.0, 1.0]])     # close to KITTI's grey camera
WIDTH, HEIGHT = 1226, 370


def project(K, R, t, points):
    seen = points @ R.T + t
    return (seen[:, :2] / seen[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], seen[:, 2]


def make(rng, count=200, motion="sideways", baseline=1.0, turn=3.0, noise=0.5, outliers=0.0, shape="volume", thickness=0.0):
    """Matches between two views of `count` points.

    motion: "sideways", "forward" or "none" (the camera only turns). baseline in metres, turn in degrees.
    shape: "volume" (5 to 50 m deep) or "plane" (a tilted wall 15 m off, with points up to `thickness` m off it).
    noise: pixels, on both pictures. outliers: the share of matches replaced by random pairs of pixels.
    Returns a dict: x1, x2 (pixels), R, t (the true motion, t in metres), good (which matches are real).
    """
    R = geometry.exp(np.radians(turn) * rng.normal(size=3) / np.sqrt(3))
    way = {"sideways": np.array([1.0, 0.0, 0.0]), "forward": np.array([0.0, 0.0, -1.0]), "none": np.zeros(3)}[motion]
    t = baseline * way                                    # X2 = R X1 + t: moving forward brings points nearer, so t.z < 0
    x1, x2 = np.zeros((0, 2)), np.zeros((0, 2))
    while len(x1) < count:
        depth = rng.uniform(5, 50, 4 * count)
        pixel = np.column_stack([rng.uniform(0, WIDTH, 4 * count), rng.uniform(0, HEIGHT, 4 * count)])
        ray = geometry.calibrated(K, pixel)
        if shape == "plane":
            normal, offset = np.array([0.3, 0.1, 1.0]) / np.linalg.norm([0.3, 0.1, 1.0]), 15.0
            depth = offset / (ray @ normal) + rng.uniform(-thickness, thickness, len(ray))
        points = ray * depth[:, None]
        first, z1 = project(K, np.eye(3), np.zeros(3), points)
        second, z2 = project(K, R, t, points)
        inside = (z1 > 1) & (z2 > 1) & (second[:, 0] > 0) & (second[:, 0] < WIDTH) & (second[:, 1] > 0) & (second[:, 1] < HEIGHT)
        x1, x2 = np.vstack([x1, first[inside]]), np.vstack([x2, second[inside]])
    x1, x2 = x1[:count] + rng.normal(0, noise, (count, 2)), x2[:count] + rng.normal(0, noise, (count, 2))
    good = np.ones(count, dtype=bool)
    wrong = rng.choice(count, int(round(outliers * count)), replace=False)
    x2[wrong] = np.column_stack([rng.uniform(0, WIDTH, len(wrong)), rng.uniform(0, HEIGHT, len(wrong))])
    good[wrong] = False
    return {"x1": x1, "x2": x2, "R": R, "t": t, "good": good}


def errors(R, t, truth):
    """Rotation error and direction-of-travel error, both in degrees. The second is None if the camera did not move."""
    turn = geometry.rotation_angle(R @ truth["R"].T)
    if np.linalg.norm(truth["t"]) < 1e-9:
        return turn, None
    return turn, geometry.direction_angle(t, truth["t"])
