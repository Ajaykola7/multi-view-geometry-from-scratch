# multi-view-geometry-from-scratch

How a camera moved between two pictures, worked out from matched points alone: the fundamental and essential
matrices, the eight-point and five-point solvers, RANSAC, the choice among the four motions an essential matrix
allows, triangulation and a final polish, all written from scratch in NumPy. OpenCV is used only to find and match
corners in real pictures, and as the reference to compare against.

Between frames half a second apart on a real drive (KITTI sequence 07), the pipeline recovers the car's turn to
0.10 degrees and its direction of travel to 0.84 degrees, against 0.23 and 1.46 degrees for OpenCV's
`findEssentialMat` and `recoverPose` on the same matches. The experiments on made-up scenes show where each part
of the pipeline earns its place, and three situations in which no method can give the direction of travel at all.

## Results

![The eight-point algorithm with and without rescaled inputs; rotation and direction error against how far the
camera moved; scenes solved against the share of wrong matches; and direction error on a real
drive](docs/overview.png)

**A real drive** (KITTI 07, pairs in which the car moved at least 0.2 m; median error, with the error that one
pair in ten exceeds in brackets)

| Frames apart | | Rotation | Direction of travel | Direction right to 5° |
|---|---|---|---|---|
| 1 | Eight-point RANSAC, polished | 0.061° (0.22°) | 1.84° (10.0°) | 77.0% |
| | Five-point RANSAC | 0.155° (0.78°) | 3.90° (45.4°) | 60.5% |
| | **Five-point RANSAC, polished** | 0.058° (0.58°) | 1.59° (28.6°) | 78.7% |
| | OpenCV, five-point RANSAC | 0.140° (0.39°) | 3.41° (11.8°) | 65.2% |
| 2 | Five-point RANSAC, polished | 0.071° (0.20°) | 0.99° (4.5°) | 90.3% |
| | OpenCV, five-point RANSAC | 0.178° (0.44°) | 2.30° (7.3°) | 81.2% |
| 5 | Five-point RANSAC, polished | 0.104° (0.32°) | 0.84° (2.8°) | 95.5% |
| | OpenCV, five-point RANSAC | 0.234° (0.65°) | 1.46° (5.6°) | 87.9% |

**Made-up scenes** (median error in the direction of travel, 100 scenes a setting, corners noisy by 0.5 pixels
unless stated)

| Corner noise (pixels) | 0.1 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Eight-point, pixels centred and scaled first | 0.19° | 0.97° | 1.93° | 3.77° |
| Eight-point, pixels as they are | 0.21° | 2.40° | 9.64° | 36.24° |

| How far the camera moved | 3 cm | 10 cm | 30 cm | 1 m | 3 m |
|---|---|---|---|---|---|
| Direction error, moving sideways | 21.99° | 3.13° | 1.04° | 0.30° | 0.13° |
| Direction error, moving forward | 62.21° | 60.95° | 0.81° | 0.22° | 0.09° |
| Rotation error, moving sideways | 0.050° | 0.044° | 0.040° | 0.045° | 0.042° |

| Wrong matches | 0% | 20% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|
| Eight-point RANSAC: scenes right to 5° | 80% | 72% | 72% | 44% | 30% | 4% |
| ... samples it drew | 192 | 864 | 5,440 | 20,032 | 20,032 | 20,032 |
| Five-point RANSAC: scenes right to 5° | 92% | 88% | 94% | 92% | 94% | 90% |
| ... samples it drew | 64 | 64 | 192 | 448 | 1,280 | 4,864 |
| OpenCV, five-point RANSAC | 80% | 92% | 90% | 90% | 82% | 44% |

| The scene | Eight-point | Eight-point, polished | Five-point RANSAC, polished | One homography explains |
|---|---|---|---|---|
| Has depth | 0.5° | 0.3° | 0.4° | 17% of matches |
| A wall 2 m rough | 4.4° | 0.8° | 0.8° | 38% |
| A wall 0.5 m rough | 12.8° | 1.9° | 2.1° | 86% |
| A flat wall | 43.8° | 2.7° | 2.9° | 97% |

- **Rotation is easy and direction is hard.** A camera that moved 3 cm still gives its rotation to 0.05 degrees,
  and its direction of travel to no better than 22. Direction comes from parallax, how much nearby points shift
  against far ones, and a small move makes little. Moving forward needs more than moving sideways: at 10 cm the
  direction is still a guess.
- **The eight-point algorithm must have its pixels rescaled.** With pixel coordinates in the hundreds, the
  numbers in its equations span six orders of magnitude and noise is amplified. Centring and scaling first
  (Hartley, 1997) costs three lines and takes the error at one pixel of noise from 9.64 degrees to 1.93.
- **Five matches to a sample beat eight, twice over.** A sample is only useful if every match in it is real, and
  with half the matches wrong that is one sample of five in 32 against one of eight in 256. At 60% wrong the
  eight-point RANSAC is still drawing its 20,000th sample; the five-point is done in 1,280 and right 94% of the
  time. The second reason is planes.
- **A flat scene breaks the eight-point algorithm and not the five-point.** The eight-point's equations leave
  three free numbers on a plane where they should leave one, and on a flat wall its direction is off by 44
  degrees. The five-point solver uses the fact that the camera is calibrated and is left with two candidate
  motions. Both fit every match; only the true one puts the whole wall in front of both cameras, and RANSAC here
  breaks near-ties that way. The polish, which also works in the five numbers a motion really has, rescues the
  eight-point's answer too.
- **Polishing is worth more than the choice of solver.** Minimising the Sampson distance over every agreeing
  match takes this five-point RANSAC from 1.59 to 0.45 degrees on made-up scenes with a fifth of the matches
  wrong, where OpenCV's unpolished answer is at 2.08. On the drive it cuts the direction error by 1.7 to 2.5
  times, depending on the gap.
- **On the drive, this pipeline wins on the typical pair and loses on the worst.** At one frame apart its median
  direction error is half OpenCV's and more of its pairs are right to 5 degrees, but one pair in ten is worse
  than 28.6 degrees where OpenCV's tenth-worst is 11.8. Those are stretches where the car is slow or turning and
  most of the picture is road. From two frames apart it is ahead on both counts.
- **A test that worked on made-up scenes did not survive real ones as tuned.** If one homography explains most of
  the matches, the scene is flat or the camera did not move, and the direction should not be trusted. On made-up
  scenes a threshold of 70% separated the cases cleanly. On the drive a homography explains 74% of the matches
  of a typical moving pair, so that threshold flags two moving pairs in three. At 95% it flags 81% of the 31
  pairs where the car stood still and 0.4% of the 488 where it moved.

Not in the tables: when the camera turns on the spot and does not move at all, its rotation is still found to
0.016 degrees. With 8 matches and no more, the eight-point's direction is off by 33 degrees; with 50 it is 1.6
and with 1,000 it is 0.22.

## How it works

Everything is in [`mvg/geometry.py`](mvg/geometry.py).

1. **The constraint.** A point seen at y1 in the first picture and y2 in the second satisfies y2ᵀ E y1 = 0, where
   E = [t]× R holds the rotation R and the direction of travel t. With pixels in place of calibrated points the
   matrix is called F.
2. **Eight points** (`fundamental`, `essential`). Each match gives one linear equation in the nine entries of
   the matrix; eight or more give it by a singular value decomposition, and the result is then forced to be a
   valid matrix of its kind.
3. **Five points** (`five_point`; Nistér, 2004, solved as in Stewénius et al., 2006). Five matches leave four free
   numbers. A valid E must also satisfy ten cubic equations, which are built here by multiplying polynomials
   through a small table, and whose solutions are the eigenvectors of a 10 by 10 matrix: at most ten candidates.
   The solver runs on stacks of samples at once.
4. **RANSAC** (`ransac`). Fit to random samples, score every candidate by how many matches lie within a pixel of
   their epipolar lines (the Sampson distance), stop when another all-real sample is unlikely to have been missed.
5. **Which motion** (`decompose`, `relative_pose`). An essential matrix allows two rotations and two signs of t.
   The right combination is the one for which the matched points lie in front of both cameras.
6. **Polish** (`refine`, `direction_given_rotation`). Levenberg-Marquardt on the Sampson distance over the five
   numbers a motion has when its scale is unknown. It is started twice: from RANSAC's answer, and from the same
   rotation with the direction solved afresh, which with the rotation fixed is a single eigenvector.
7. **Also here:** linear triangulation, and homographies for the flat and no-motion cases.

## Limits

- **Two pictures only.** No third view, no bundle adjustment over a sequence, and so no scale: the length of the
  move cannot be known from two pictures by any method.
- **Corners are found and matched by OpenCV's ORB.** Everything after the matches is this repository's.
- **One drive.** A city loop in good light with a calibrated, rectified camera. No lens distortion is handled.
- **The worst pairs at one frame apart are worse than OpenCV's,** as the table shows, and are not fixed here.
- **The flat and no-motion cases are detected, not solved.** Recovering motion from the homography itself, which
  works when the scene is truly flat, is not implemented.
- **The five-point solver is accurate to about five digits on its hardest samples,** not to rounding, because it
  eliminates ten monomials by a plain linear solve. The polish removes that.
- **Not written for speed.** The whole drive takes minutes in NumPy; no timings are claimed.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 run_study.py               # the made-up scenes: about 6 minutes; --quick for 20 scenes a setting
```

The tests and `run_study.py` need no data. For the real drive, download the
[KITTI](https://www.cvlibs.net/datasets/kitti/) raw drive `2011_09_30_drive_0027` (synced and rectified) and the
odometry benchmark's calibration and ground-truth poses, then:

```bash
python3 run_kitti.py --images 2011_09_30_drive_0027_sync/image_00/data \
    --calib sequences/07/calib.txt --poses poses/07.txt        # about 8 minutes
python3 scripts/plot.py            # needs both results files
```

```python
import numpy as np
from mvg import geometry

found = geometry.estimate(K, pixels_in_first, pixels_in_second, np.random.default_rng(0))
found["R"], found["t"], found["agree"]      # rotation, unit direction of travel, which matches were kept
```

## Tests

28 tests. Basics: normalising; calibrated points; rotations; a made-up scene obeying the constraint. Epipolar
geometry: the fundamental matrix exact on exact matches, of rank two, and matching OpenCV's; the essential
matrix's singular values; too few matches refused; the Sampson distance. Motion: the four motions of one matrix;
triangulation, against OpenCV's too; depths along the rays; the true motion picked on a flat wall; the scene in
front; polishing leaving the truth alone and improving a noisy fit; normalising mattering. Five-point: the truth
among the solutions; every real solution a valid matrix through the five matches; stacks of samples; the
polynomial table. Robust fitting: real matches found among made-up ones; samples drawn growing with wrong
matches, and fewer for five than eight; the whole pipeline. Planes: a homography carrying a wall and a pure turn
exactly; the share separating the cases. The drive: reading the camera and poses; the summary. The study: medians.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). KITTI is by Geiger, Lenz and Urtasun (2012) and is not included. Methods: Hartley, "In
defense of the eight-point algorithm" (1997); Nistér, "An efficient solution to the five-point relative pose
problem" (2004); Stewénius, Engels and Nistér, "Recent developments on direct relative orientation" (2006);
Hartley and Zisserman, "Multiple View Geometry in Computer Vision" (2004).
