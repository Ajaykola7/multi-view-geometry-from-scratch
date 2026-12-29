"""The experiments on made-up scenes, where the true motion is known. About 6 minutes.

    python3 run_study.py               # writes results/study.json
    python3 run_study.py --quick       # 20 scenes per setting in place of 100

Errors are medians over the scenes: degrees of rotation, and degrees between the true and the estimated direction
of travel.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

from mvg import geometry as g
from mvg import scenes

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
ROOT = pathlib.Path(__file__).resolve().parent
K = scenes.K


def from_pixels(x1, x2, normalised=True, polish=False):
    """Motion from clean matches by the eight-point algorithm on pixels, through the fundamental matrix."""
    y1, y2 = g.calibrated(K, x1), g.calibrated(K, x2)
    E = g.nearest_essential(K.T @ g.fundamental(x1, x2, normalised) @ K)
    R, t, _ = g.relative_pose(E, y1, y2)
    return g.refine(R, t, y1, y2) if polish else (R, t)


def opencv(x1, x2):
    """OpenCV's five-point RANSAC and its choice among the four motions."""
    import cv2

    E, agree = cv2.findEssentialMat(x1, x2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return np.eye(3), np.array([0.0, 0.0, 1.0])
    _, R, t, _ = cv2.recoverPose(E, x1, x2, K, mask=agree)
    return R, t.ravel()


def medians(rows):
    turn = [row[0] for row in rows]
    way = [row[1] for row in rows if row[1] is not None]
    return {"rotation_deg": float(np.median(turn)), "direction_deg": float(np.median(way)) if way else None,
            "direction_within_5_deg": float(np.mean(np.array(way) < 5.0)) if way else None}


def study(trials):
    out = {"scenes_per_setting": trials}

    def over(seed, method, **setting):
        rows = []
        for k in range(trials):
            made = scenes.make(np.random.default_rng(seed + k), **setting)
            rows.append(scenes.errors(*method(made, np.random.default_rng(10_000 + seed + k)), made))
        return medians(rows)

    def plain(made, _):
        return from_pixels(made["x1"], made["x2"])

    def raw(made, _):
        return from_pixels(made["x1"], made["x2"], normalised=False)

    def polished(made, _):
        return from_pixels(made["x1"], made["x2"], polish=True)

    def robust(made, rng):
        found = g.estimate(K, made["x1"], made["x2"], rng)
        return found["R"], found["t"]

    out["normalising"] = {str(noise): {"normalised": over(100, plain, count=100, noise=noise), "pixels as they are": over(100, raw, count=100, noise=noise)}
                          for noise in (0.0, 0.1, 0.5, 1.0, 2.0)}
    print("normalising:", {k: (round(v["normalised"]["direction_deg"], 2), round(v["pixels as they are"]["direction_deg"], 2)) for k, v in out["normalising"].items()}, flush=True)

    out["matches"] = {str(count): {"eight-point": over(200, plain, count=count), "then polished": over(200, polished, count=count)} for count in (8, 12, 20, 50, 200, 1000)}
    print("matches:", {k: (round(v["eight-point"]["direction_deg"], 2), round(v["then polished"]["direction_deg"], 2)) for k, v in out["matches"].items()}, flush=True)

    out["baseline"] = {motion: {str(baseline): over(300, polished, motion=motion, baseline=baseline) for baseline in (0.03, 0.1, 0.3, 1.0, 3.0)}
                       for motion in ("sideways", "forward")}
    print("baseline:", {m: {k: (round(v["rotation_deg"], 3), round(v["direction_deg"], 2)) for k, v in rows.items()} for m, rows in out["baseline"].items()}, flush=True)

    def flat_share(seed, **setting):
        shares = [g.plane_share(*(lambda made: (made["x1"], made["x2"]))(scenes.make(np.random.default_rng(seed + k), **setting)), 2.0, np.random.default_rng(seed + k))
                  for k in range(trials)]
        return {"median_share": float(np.median(shares)), "flagged": float(np.mean(np.array(shares) > 0.7))}

    cases = {"a scene with depth, moving sideways": {}, "a scene with depth, moving forward": {"motion": "forward"},
             "a flat wall": {"shape": "plane"}, "a wall 0.5 m rough": {"shape": "plane", "thickness": 0.5},
             "a wall 2 m rough": {"shape": "plane", "thickness": 2.0}, "a wall 5 m rough": {"shape": "plane", "thickness": 5.0},
             "turning on the spot": {"motion": "none"}}
    out["degenerate"] = {name: {"eight-point": over(400, plain, **setting), "then polished": over(400, polished, **setting),
                                "five-point RANSAC, polished": over(400, robust, **setting), **flat_share(400, **setting)}
                         for name, setting in cases.items()}
    print("degenerate:", {k: (v["eight-point"]["direction_deg"] and round(v["eight-point"]["direction_deg"], 1),
                              v["then polished"]["direction_deg"] and round(v["then polished"]["direction_deg"], 1),
                              v["five-point RANSAC, polished"]["direction_deg"] and round(v["five-point RANSAC, polished"]["direction_deg"], 1),
                              round(v["median_share"], 2), v["flagged"])
                          for k, v in out["degenerate"].items()}, flush=True)

    out["outliers"] = {}
    for share in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7):
        row = {"eight-point RANSAC": [], "five-point RANSAC": [], "OpenCV five-point RANSAC": []}
        drawn = {"eight-point RANSAC": [], "five-point RANSAC": []}
        for k in range(max(trials // 2, 10)):
            made = scenes.make(np.random.default_rng(500 + k), count=400, outliers=share)
            y1, y2 = g.calibrated(K, made["x1"]), g.calibrated(K, made["x2"])
            for name, sample in (("eight-point RANSAC", 8), ("five-point RANSAC", 5)):                # each allowed 20,000 samples
                E, agree, count = g.ransac(y1, y2, 1.0 / K[0, 0], np.random.default_rng(600 + k), most=20_000, sample=sample)
                R, t, _ = g.relative_pose(E, y1[agree], y2[agree]) if agree.sum() >= 8 else (np.eye(3), np.array([0.0, 0.0, 1.0]), None)
                row[name].append(scenes.errors(R, t, made))
                drawn[name].append(count)
            row["OpenCV five-point RANSAC"].append(scenes.errors(*opencv(made["x1"], made["x2"]), made))
        out["outliers"][str(share)] = {name: {**medians(rows), **({"samples": float(np.median(drawn[name]))} if name in drawn else {})} for name, rows in row.items()}
        print(f"outliers {share}:", {name[:22]: (v["direction_within_5_deg"], v.get("samples")) for name, v in out["outliers"][str(share)].items()}, flush=True)

    out["against_opencv"] = {}
    for motion in ("sideways", "forward"):
        setting = {"count": 300, "motion": motion, "outliers": 0.2}

        def with_options(**options):
            def method(made, rng):
                found = g.estimate(K, made["x1"], made["x2"], rng, **options)
                return found["R"], found["t"]
            return method

        out["against_opencv"][motion] = {"eight-point RANSAC, polished": over(700, with_options(sample=8), **setting),
                                         "five-point RANSAC": over(700, with_options(polish=False), **setting),
                                         "five-point RANSAC, polished": over(700, robust, **setting),
                                         "OpenCV five-point RANSAC": over(700, lambda made, _: opencv(made["x1"], made["x2"]), **setting)}
    print("against OpenCV:", {m: {k: (round(v["rotation_deg"], 3), round(v["direction_deg"], 2)) for k, v in rows.items()} for m, rows in out["against_opencv"].items()}, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="20 scenes per setting")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/study.json")
    arguments = parser.parse_args()
    begin = time.time()
    results = study(20 if arguments.quick else 100)
    results["minutes"] = (time.time() - begin) / 60
    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['minutes']:.1f} minutes")


if __name__ == "__main__":
    main()
