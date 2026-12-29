"""The figure in the README, from results/study.json and results/kitti.json.

    python3 scripts/plot.py        (after run_study.py and run_kitti.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900"
REAL = (("eight-point RANSAC, polished", "eight-point, polished", ORANGE), ("five-point RANSAC, polished", "five-point, polished", BLUE),
        ("OpenCV five-point RANSAC", "OpenCV, five-point", GREEN))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=pathlib.Path, default=ROOT / "results/study.json")
    parser.add_argument("--kitti", type=pathlib.Path, default=ROOT / "results/kitti.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    for needed, command in ((arguments.study, "python3 run_study.py"), (arguments.kitti, "python3 run_kitti.py")):
        if not needed.exists():
            raise SystemExit(f"{needed} is missing: run `{command}` first (see Run it in the README)")
    study = json.loads(arguments.study.read_text())
    kitti = json.loads(arguments.kitti.read_text())
    figure, ((scaling, parallax), (dirty, real)) = plt.subplots(2, 2, figsize=(13, 9))

    rows = study["normalising"]
    noise = [float(key) for key in rows]
    scaling.plot(noise, [row["normalised"]["direction_deg"] for row in rows.values()], "o-", color=BLUE, label="pixels centred and scaled first")
    scaling.plot(noise, [row["pixels as they are"]["direction_deg"] for row in rows.values()], "s-", color=RED, label="pixels as they are")
    scaling.set_xlabel("noise on each corner (pixels)")
    scaling.set_ylabel("error in the direction of travel (degrees)")
    scaling.set_title("The eight-point algorithm needs its inputs rescaled")
    scaling.legend(frameon=False, fontsize=9)

    for motion, colour in (("sideways", BLUE), ("forward", ORANGE)):
        rows = study["baseline"][motion]
        moved = [float(key) for key in rows]
        parallax.plot(moved, [row["direction_deg"] for row in rows.values()], "o-", color=colour, label=f"direction of travel, moving {motion}")
        parallax.plot(moved, [row["rotation_deg"] for row in rows.values()], "o:", color=colour, label=f"rotation, moving {motion}")
    parallax.set_xscale("log")
    parallax.set_yscale("log")
    parallax.set_xlabel("how far the camera moved (m), scene 5 to 50 m away")
    parallax.set_ylabel("error (degrees)")
    parallax.set_title("Rotation is always known; direction needs the camera to move")
    parallax.legend(frameon=False, fontsize=9)

    rows = study["outliers"]
    share = [100 * float(key) for key in rows]
    for name, colour, style in (("eight-point RANSAC", ORANGE, "o-"), ("five-point RANSAC", BLUE, "o-"), ("OpenCV five-point RANSAC", GREEN, "s--")):
        dirty.plot(share, [100 * row[name]["direction_within_5_deg"] for row in rows.values()], style, color=colour, label=name)
    dirty.set_xlabel("matches that are wrong (%)")
    dirty.set_ylabel("scenes with the direction right to 5 degrees (%)")
    dirty.set_ylim(0, 105)
    dirty.set_title("Samples of eight are hard to keep clean")
    dirty.legend(frameon=False, fontsize=9, loc="lower left")

    gaps = list(kitti["pairs"])
    width = 0.27
    for place, (name, label, colour) in enumerate(REAL):
        for k, gap in enumerate(gaps):
            errors = np.array([row[name][1] for row in kitti["pairs"][gap] if row["moved_m"] >= 0.2])
            low, middle, high = np.percentile(errors, [25, 50, 75])
            real.bar(k + (place - 1) * width, middle, width, color=colour, label=label if k == 0 else None)
            real.plot([k + (place - 1) * width] * 2, [low, high], color="black", lw=1)
    real.set_xticks(range(len(gaps)))
    real.set_xticklabels([f"{gap} frame{'s' if gap != '1' else ''} apart" for gap in gaps])
    real.set_ylabel("error in the direction of travel (degrees)\nmedian, with the middle half of the pairs")
    real.set_title("A real drive (KITTI 07), against the recorded truth")
    real.legend(frameon=False, fontsize=9)

    for axis in (scaling, parallax, dirty, real):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
