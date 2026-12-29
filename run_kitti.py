"""The same code on a real drive: the motion between frames of KITTI sequence 07, against the recorded truth.

    python3 run_kitti.py --images <drive>/image_00/data --calib <calib.txt> --poses <07.txt>

Needs the KITTI raw drive 2011_09_30_drive_0027 (synced and rectified), and the odometry benchmark's calibration
and poses for sequence 07. Writes results/kitti.json: for pairs of frames 1, 2 and 5 apart, the rotation and
direction-of-travel errors of this repository's pipeline and of OpenCV's on the same matches, and how much of each
pair a single homography explains. About 8 minutes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from mvg import features
from mvg import geometry as g

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets"
METHODS = ("eight-point RANSAC, polished", "five-point RANSAC", "five-point RANSAC, polished", "OpenCV five-point RANSAC")


def read_camera(path):
    """The grey camera's matrix from an odometry calib.txt."""
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("P0:"):
            return np.array(line.split()[1:], dtype=float).reshape(3, 4)[:, :3]
    raise ValueError(f"{path} has no P0 line")


def read_poses(path):
    rows = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3] = rows.reshape(-1, 3, 4)
    return poses


def true_motion(poses, first, second):
    """R and t (metres) taking points from the first camera's frame to the second's."""
    between = np.linalg.inv(poses[second]) @ poses[first]
    return between[:3, :3], between[:3, 3]


def summary(rows, moved=0.2):
    """Medians and 90th percentiles over the pairs where the car moved at least `moved` metres."""
    moving = [row for row in rows if row["moved_m"] >= moved]
    out = {"pairs": len(rows), "moving": len(moving)}
    for name in METHODS:
        turn = np.array([row[name][0] for row in moving])
        way = np.array([row[name][1] for row in moving])
        out[name] = {"rotation_deg": float(np.median(turn)), "rotation_deg_90": float(np.percentile(turn, 90)),
                     "direction_deg": float(np.median(way)), "direction_deg_90": float(np.percentile(way, 90)),
                     "direction_within_5_deg": float(np.mean(way < 5.0))}
    return out


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=pathlib.Path, default=DATA / "kitti-raw/2011_09_30/2011_09_30_drive_0027_sync/image_00/data")
    parser.add_argument("--calib", type=pathlib.Path, default=DATA / "kitti-calib/dataset/sequences/07/calib.txt")
    parser.add_argument("--poses", type=pathlib.Path, default=DATA / "kitti-poses/dataset/poses/07.txt")
    parser.add_argument("--every", type=int, default=2, help="use every n-th frame as a first frame")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/kitti.json")
    arguments = parser.parse_args()
    for needed, what in ((arguments.calib, "the calibration file"), (arguments.poses, "the ground-truth poses"), (arguments.images, "the folder of images")):
        if not needed.exists():
            raise SystemExit(f"{what} is not at {needed}: see Run it in the README for what to download and the three options to pass")
    K, poses = read_camera(arguments.calib), read_poses(arguments.poses)
    files = sorted(arguments.images.glob("*.png"))[:len(poses)]
    if len(files) < len(poses):
        raise SystemExit(f"{arguments.images} holds {len(files)} images but the poses cover {len(poses)} frames")
    begin = time.time()
    found = {}

    def corners(index):
        if index not in found:
            image = cv2.imread(str(files[index]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise SystemExit(f"cannot read {files[index]}")
            found[index] = features.corners(image)
        return found[index]

    results = {"frames": len(poses), "by_gap": {}, "pairs": {}}
    for gap in (1, 2, 5):
        rows = []
        for first in range(0, len(poses) - gap, arguments.every):
            x1, x2 = features.matches(corners(first), corners(first + gap))
            R_true, t_true = true_motion(poses, first, first + gap)
            row = {"frame": first, "moved_m": float(np.linalg.norm(t_true)), "turned_deg": g.rotation_angle(R_true), "matches": len(x1)}
            if len(x1) < 30:
                continue
            eight = g.estimate(K, x1, x2, np.random.default_rng(first), sample=8)
            rough = g.estimate(K, x1, x2, np.random.default_rng(first), polish=False)
            fine = g.estimate(K, x1, x2, np.random.default_rng(first))
            E, agree = cv2.findEssentialMat(x1, x2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            _, R_cv, t_cv, _ = cv2.recoverPose(E[:3], x1, x2, K, mask=agree)
            for name, R, t in zip(METHODS, (eight["R"], rough["R"], fine["R"], R_cv), (eight["t"], rough["t"], fine["t"], t_cv.ravel())):
                row[name] = [g.rotation_angle(R @ R_true.T), g.direction_angle(t, t_true) if row["moved_m"] > 1e-6 else 0.0]
            row["agree"] = float(fine["agree"].mean())
            row["plane_share"] = g.plane_share(x1[fine["agree"]], x2[fine["agree"]], 2.0, np.random.default_rng(first)) if fine["agree"].sum() >= 8 else 1.0
            rows.append(row)
        results["pairs"][str(gap)] = rows
        results["by_gap"][str(gap)] = summary(rows)
        print(f"{gap} apart:", json.dumps(results["by_gap"][str(gap)])[:700], flush=True)
    # Does the homography share tell a standing car from a moving one? Frames one apart.
    rows = results["pairs"]["1"]
    still = [row["plane_share"] for row in rows if row["moved_m"] < 0.02]
    going = [row["plane_share"] for row in rows if row["moved_m"] >= 0.2]
    results["standing_still"] = {"pairs_standing": len(still), "pairs_moving": len(going),
                                 "share_standing_median": float(np.median(still)) if still else None, "share_moving_median": float(np.median(going)),
                                 "standing_flagged": float(np.mean(np.array(still) > 0.7)) if still else None,
                                 "moving_flagged": float(np.mean(np.array(going) > 0.7)),
                                 "standing_above_0.95": float(np.mean(np.array(still) > 0.95)) if still else None,
                                 "moving_above_0.95": float(np.mean(np.array(going) > 0.95))}
    print("standing still:", results["standing_still"], flush=True)
    results["minutes"] = (time.time() - begin) / 60
    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results) + "\n")
    print(f"done in {results['minutes']:.1f} minutes")


if __name__ == "__main__":
    main()
