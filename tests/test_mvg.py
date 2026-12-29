import os
import pathlib
import tempfile
import unittest

import numpy as np

import run_kitti
import run_study
from mvg import geometry as g
from mvg import scenes

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
K = scenes.K


def exact(seed=0, **setting):
    made = scenes.make(np.random.default_rng(seed), noise=0.0, **setting)
    return made, g.calibrated(K, made["x1"]), g.calibrated(K, made["x2"])


def true_essential(made):
    return g.skew(made["t"] / np.linalg.norm(made["t"])) @ made["R"]


class Basics(unittest.TestCase):
    def test_normalising_centres_and_scales(self):
        points = np.random.default_rng(0).uniform(0, 1000, (50, 2))
        T, after = g.normalise(points)
        np.testing.assert_allclose(after[:, :2].mean(0), 0.0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(after[:, :2], axis=1).mean(), np.sqrt(2))
        np.testing.assert_allclose(g.homogeneous(points) @ T.T, after)

    def test_calibrated_points_undo_the_camera(self):
        pixels = np.array([[602.0, 183.0], [1309.0, 183.0], [602.0, -524.0]])
        np.testing.assert_allclose(g.calibrated(K, pixels), [[0, 0, 1], [1, 0, 1], [0, -1, 1]], atol=1e-12)

    def test_rotations(self):
        R = g.exp([0.0, 0.0, np.pi / 2])
        np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(g.rotation_angle(g.exp([0.1, -0.2, 0.3])), np.degrees(np.linalg.norm([0.1, -0.2, 0.3])))
        self.assertAlmostEqual(g.rotation_angle(np.eye(3)), 0.0)
        self.assertAlmostEqual(g.direction_angle(np.array([1.0, 0, 0]), np.array([0.0, 2, 0])), 90.0)
        self.assertAlmostEqual(g.direction_angle(np.array([1.0, 0, 0]), np.array([-3.0, 0, 0])), 180.0)
        np.testing.assert_allclose(g.skew([1.0, 2, 3]) @ [4.0, 5, 6], np.cross([1.0, 2, 3], [4.0, 5, 6]))

    def test_a_made_up_scene_is_consistent(self):
        made, y1, y2 = exact(outliers=0.25, count=200)
        self.assertEqual((made["x1"].shape, made["x2"].shape, int(made["good"].sum())), ((200, 2), (200, 2), 150))
        residual = np.abs(np.einsum("ni,ij,nj->n", y2, true_essential(made), y1))
        self.assertLess(residual[made["good"]].max(), 1e-12)                          # real matches obey the constraint
        self.assertGreater(np.median(residual[~made["good"]]), 1e-3)                  # made-up ones do not
        self.assertTrue((made["x1"] >= 0).all() and (made["x1"][:, 0] <= scenes.WIDTH).all())
        still = scenes.make(np.random.default_rng(1), motion="none")
        np.testing.assert_array_equal(still["t"], 0.0)
        self.assertIsNone(scenes.errors(still["R"], np.array([1.0, 0, 0]), still)[1])


class Epipolar(unittest.TestCase):
    def test_the_fundamental_matrix_is_exact_on_exact_matches_and_has_rank_two(self):
        made, _, _ = exact()
        F = g.fundamental(made["x1"], made["x2"])
        a, b = g.homogeneous(made["x1"]), g.homogeneous(made["x2"])
        self.assertLess(np.abs(np.einsum("ni,ij,nj->n", b, F, a)).max(), 1e-9)
        self.assertLess(np.linalg.svd(F, compute_uv=False)[2], 1e-12)
        self.assertAlmostEqual(np.linalg.norm(F), 1.0)
        truth = np.linalg.inv(K).T @ true_essential(made) @ np.linalg.inv(K)
        truth /= np.linalg.norm(truth)
        self.assertLess(min(np.abs(F - truth).max(), np.abs(F + truth).max()), 1e-8)

    def test_it_matches_opencv(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        made = scenes.make(np.random.default_rng(3), noise=0.5)
        mine = g.fundamental(made["x1"], made["x2"])
        theirs = cv2.findFundamentalMat(made["x1"], made["x2"], cv2.FM_8POINT)[0]
        theirs /= np.linalg.norm(theirs)
        self.assertLess(min(np.abs(mine - theirs).max(), np.abs(mine + theirs).max()), 1e-6)

    def test_the_essential_matrix_has_two_equal_singular_values_and_a_zero(self):
        made, y1, y2 = exact(1)
        E = g.essential(y1, y2)
        np.testing.assert_allclose(np.linalg.svd(E, compute_uv=False), [1.0, 1.0, 0.0], atol=1e-12)
        truth = true_essential(made)
        self.assertLess(min(np.abs(E - truth).max(), np.abs(E + truth).max()), 1e-9)
        np.testing.assert_allclose(np.linalg.svd(g.nearest_essential(np.diag([5.0, 3.0, 1.0])), compute_uv=False), [1.0, 1.0, 0.0], atol=1e-12)

    def test_too_few_matches_are_refused(self):
        made, y1, y2 = exact()
        self.assertRaises(ValueError, g.fundamental, made["x1"][:7], made["x2"][:7])
        self.assertRaises(ValueError, g.essential, y1[:7], y2[:7])
        self.assertRaises(ValueError, g.ransac, y1[:7], y2[:7], 1e-3, np.random.default_rng(0))
        self.assertRaises(ValueError, g.homography, made["x1"][:3], made["x2"][:3])

    def test_sampson_distance_is_about_how_far_a_point_was_moved(self):
        made, y1, y2 = exact(2)
        E = true_essential(made)
        self.assertLess(g.sampson(E, y1, y2).max(), 1e-24)
        normal = (y1 @ E.T)[:, :2]                                                    # across the epipolar line in the second picture
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        shifted = y2.copy()
        shifted[:, :2] += 1e-3 * normal
        np.testing.assert_allclose(np.sqrt(g.sampson(E, y1, shifted)), 1e-3 * np.sqrt(0.5), rtol=0.5)   # between half and all of it
        along = shifted = y2.copy()
        along[:, :2] += 1e-3 * np.column_stack([-normal[:, 1], normal[:, 0]])         # along the line: still on it
        self.assertLess(g.sampson(E, y1, along).max(), 1e-12)
        self.assertEqual(g.sampson(np.stack([E, E]), y1, y2).shape, (2, len(y1)))     # several matrices at once


class Motion(unittest.TestCase):
    def test_the_four_motions_all_give_the_same_essential_matrix(self):
        made, _, _ = exact(4)
        E = true_essential(made)
        found = g.decompose(E)
        self.assertEqual(len(found), 4)
        for R, t in found:
            self.assertAlmostEqual(np.linalg.det(R), 1.0)
            back = g.skew(t) @ R
            self.assertLess(min(np.abs(back - E).max(), np.abs(back + E).max()), 1e-9)
        self.assertEqual(sum(g.rotation_angle(R @ made["R"].T) < 1e-5 and g.direction_angle(t, made["t"]) < 1e-5 for R, t in found), 1)

    def test_triangulation_puts_the_points_back(self):
        rng = np.random.default_rng(5)
        points = np.column_stack([rng.uniform(-5, 5, 100), rng.uniform(-2, 2, 100), rng.uniform(5, 30, 100)])
        R, t = g.exp([0.02, -0.05, 0.01]), np.array([0.8, 0.1, -0.3])
        second = points @ R.T + t
        found = g.triangulate(np.eye(3, 4), np.column_stack([R, t]), points / points[:, 2:3], second / second[:, 2:3])
        np.testing.assert_allclose(found, points, atol=1e-8)
        try:
            import cv2
        except ImportError:
            return
        theirs = cv2.triangulatePoints(np.eye(3, 4), np.column_stack([R, t]), (points[:, :2] / points[:, 2:3]).T, (second[:, :2] / second[:, 2:3]).T)
        np.testing.assert_allclose((theirs[:3] / theirs[3]).T, points, atol=1e-6)

    def test_depths_along_the_rays(self):
        rng = np.random.default_rng(12)
        points = np.column_stack([rng.uniform(-5, 5, 50), rng.uniform(-2, 2, 50), rng.uniform(5, 30, 50)])
        R, t = g.exp([0.02, -0.05, 0.01]), np.array([0.8, 0.1, -0.3])
        second = points @ R.T + t
        first_depth, second_depth = g.depths(R, t, points / points[:, 2:3], second / second[:, 2:3])
        np.testing.assert_allclose(first_depth, points[:, 2], rtol=1e-9)
        np.testing.assert_allclose(second_depth, second[:, 2], rtol=1e-9)
        behind = g.depths(R, -t, points / points[:, 2:3], second / second[:, 2:3])       # the translation the wrong way round
        self.assertTrue((behind[0] < 0).all())

    def test_a_flat_wall_has_two_motions_and_the_true_one_is_picked(self):
        right = 0
        for seed in range(20):
            made = scenes.make(np.random.default_rng(seed), shape="plane", noise=0.2)
            y1, y2 = g.calibrated(K, made["x1"]), g.calibrated(K, made["x2"])
            E, agree, _ = g.ransac(y1, y2, 1.0 / K[0, 0], np.random.default_rng(seed))
            R, t, front = g.relative_pose(E, y1[agree], y2[agree])
            right += g.rotation_angle(R @ made["R"].T) < 1.5                           # the other motion is 3.6 degrees away
            self.assertGreater(front.mean(), 0.9)
        self.assertGreaterEqual(right, 18)

    def test_the_right_motion_is_the_one_with_the_scene_in_front(self):
        for motion in ("sideways", "forward"):
            for seed in range(5):
                made, y1, y2 = exact(seed, motion=motion)
                R, t, front = g.relative_pose(g.essential(y1, y2), y1, y2)
                self.assertTrue(front.all())
                turn, way = scenes.errors(R, t, made)
                self.assertLess(turn, 1e-5)
                self.assertLess(way, 1e-4)
                self.assertAlmostEqual(np.linalg.norm(t), 1.0)

    def test_polishing_leaves_the_truth_alone_and_improves_a_noisy_fit(self):
        made, y1, y2 = exact(6)
        R, t = g.refine(made["R"], made["t"], y1, y2)
        self.assertLess(g.rotation_angle(R @ made["R"].T), 1e-6)
        self.assertLess(g.direction_angle(t, made["t"]), 1e-6)
        nudged = g.refine(g.exp([0.01, -0.01, 0.02]) @ made["R"], made["t"] + np.array([0.0, 0.1, 0.1]), y1, y2)
        self.assertLess(g.rotation_angle(nudged[0] @ made["R"].T), 1e-4)              # found again from a bad start
        for seed in range(5):                                                         # with the rotation known, the direction comes out at once
            other, a, b = exact(seed, motion=("sideways", "forward")[seed % 2])
            self.assertLess(g.direction_angle(g.direction_given_rotation(other["R"], a, b), other["t"]), 1e-5)
        better = 0
        for seed in range(20):
            noisy = scenes.make(np.random.default_rng(seed), count=60, noise=1.0)
            a, b = g.calibrated(K, noisy["x1"]), g.calibrated(K, noisy["x2"])
            R, t, _ = g.relative_pose(g.essential(a, b), a, b)
            before = scenes.errors(R, t, noisy)[1]
            better += scenes.errors(*g.refine(R, t, a, b), noisy)[1] < before
        self.assertGreaterEqual(better, 13)

    def test_normalising_the_pixels_matters(self):
        plain, raw = [], []
        for seed in range(30):
            made = scenes.make(np.random.default_rng(seed), count=100, noise=1.0)
            plain.append(scenes.errors(*run_study.from_pixels(made["x1"], made["x2"]), made)[1])
            raw.append(scenes.errors(*run_study.from_pixels(made["x1"], made["x2"], normalised=False), made)[1])
        self.assertLess(np.median(plain), 0.5 * np.median(raw))


class FivePoint(unittest.TestCase):
    def test_the_true_motion_is_among_the_solutions(self):
        for seed in range(30):
            made, y1, y2 = exact(seed, count=5, motion=("sideways", "forward")[seed % 2])
            E, real = g.five_point(y1, y2)
            self.assertEqual((E.shape, real.shape), ((10, 3, 3), (10,)))
            self.assertGreaterEqual(real.sum(), 1)
            truth = true_essential(made) / np.linalg.norm(true_essential(made))
            gap = np.minimum(np.abs(E - truth).reshape(10, -1).max(1), np.abs(E + truth).reshape(10, -1).max(1))
            self.assertLess(gap[real].min(), 1e-5)

    def test_every_real_solution_is_an_essential_matrix_through_the_five_matches(self):
        for seed in range(30):
            _, y1, y2 = exact(100 + seed, count=5)
            E, real = g.five_point(y1, y2)
            for one in E[real]:
                values = np.linalg.svd(one, compute_uv=False)
                self.assertLess(abs(values[0] - values[1]), 1e-3 * values[0])
                self.assertLess(values[2], 1e-3 * values[0])
                self.assertLess(np.abs(np.einsum("ni,ij,nj->n", y2, one, y1)).max(), 1e-9)
                self.assertAlmostEqual(np.linalg.norm(one), 1.0)

    def test_many_samples_at_once_give_what_they_give_one_at_a_time(self):
        sets = [exact(200 + seed, count=5) for seed in range(6)]
        a, b = np.stack([s[1] for s in sets]), np.stack([s[2] for s in sets])
        together, real = g.five_point(a, b)
        self.assertEqual((together.shape, real.shape), ((6, 10, 3, 3), (6, 10)))
        for k in range(6):
            alone, alone_real = g.five_point(a[k], b[k])
            self.assertEqual(alone_real.sum(), real[k].sum())
            truth = true_essential(sets[k][0]) / np.linalg.norm(true_essential(sets[k][0]))
            for found, which in ((alone, alone_real), (together[k], real[k])):
                gap = np.minimum(np.abs(found - truth).reshape(10, -1).max(1), np.abs(found + truth).reshape(10, -1).max(1))
                self.assertLess(gap[which].min(), 1e-5)

    def test_the_monomial_table_multiplies_polynomials(self):
        a, b, c = np.array([1.0, 2, 3, 4]), np.array([0.0, 1, 0, -1]), np.array([2.0, 0, 0, 1])      # in x, y, z, 1
        product = np.einsum("mpqr,p,q,r->m", g.CUBIC, a, b, c)
        x, y, z = 0.3, -0.7, 1.1
        at = sum(coefficient * x ** i * y ** j * z ** k for coefficient, (i, j, k) in zip(product, g.MONOMIALS))
        self.assertAlmostEqual(at, (x + 2 * y + 3 * z + 4) * (y - 1) * (2 * x + 1))
        self.assertEqual(len(set(g.MONOMIALS)), 20)


class Robust(unittest.TestCase):
    def test_ransac_finds_the_real_matches_among_made_up_ones(self):
        made = scenes.make(np.random.default_rng(7), count=300, noise=0.3, outliers=0.3)
        y1, y2 = g.calibrated(K, made["x1"]), g.calibrated(K, made["x2"])
        for sample in (5, 8):
            E, agree, drawn = g.ransac(y1, y2, 1.0 / K[0, 0], np.random.default_rng(0), sample=sample)
            self.assertGreater(agree[made["good"]].mean(), 0.6)
            self.assertLess(agree[~made["good"]].mean(), 0.1)
            np.testing.assert_allclose(np.linalg.svd(E, compute_uv=False) / np.linalg.svd(E, compute_uv=False)[0], [1.0, 1.0, 0.0], atol=1e-4)
        self.assertRaises(ValueError, g.ransac, y1, y2, 1e-3, np.random.default_rng(0), sample=7)
        polished = g.estimate(K, made["x1"], made["x2"], np.random.default_rng(0))    # a polished fit agrees with nearly all of them
        self.assertGreater(polished["agree"][made["good"]].mean(), 0.93)
        self.assertLess(polished["agree"][~made["good"]].mean(), 0.1)
        self.assertGreaterEqual(drawn, 64)
        R, t, _ = g.relative_pose(E, y1[agree], y2[agree])
        self.assertLess(scenes.errors(R, t, made)[0], 0.5)
        plain = g.relative_pose(g.essential(y1, y2), y1, y2)                          # without it the outliers wreck the fit
        self.assertGreater(scenes.errors(plain[0], plain[1], made)[0], 2.0)

    def test_clean_matches_need_few_samples_and_dirty_ones_many(self):
        def drawn(outliers, sample):
            made = scenes.make(np.random.default_rng(8), count=300, noise=0.2, outliers=outliers)
            return g.ransac(g.calibrated(K, made["x1"]), g.calibrated(K, made["x2"]), 1.0 / K[0, 0], np.random.default_rng(0), sample=sample)[2]
        for sample in (5, 8):
            self.assertLessEqual(drawn(0.0, sample), 128)
        self.assertGreater(drawn(0.4, 8), 4 * drawn(0.0, 8))
        self.assertGreater(drawn(0.6, 5), 4 * drawn(0.0, 5))
        self.assertLess(drawn(0.4, 5), drawn(0.4, 8))                                 # smaller samples are easier to keep clean

    def test_the_whole_pipeline(self):
        made = scenes.make(np.random.default_rng(9), count=300, motion="forward", noise=0.5, outliers=0.2)
        found = g.estimate(K, made["x1"], made["x2"], np.random.default_rng(0))
        turn, way = scenes.errors(found["R"], found["t"], made)
        self.assertLess(turn, 0.3)
        self.assertLess(way, 3.0)
        self.assertGreater(found["in_front"], 0.95)
        self.assertEqual(found["agree"].shape, (300,))


class Planes(unittest.TestCase):
    def test_a_homography_carries_a_plane_and_a_turn_exactly(self):
        for setting in ({"shape": "plane"}, {"motion": "none"}):
            made, _, _ = exact(10, **setting)
            H = g.homography(made["x1"], made["x2"])
            self.assertLess(g.transfer_error(H, made["x1"], made["x2"]).max(), 1e-6)
        turned, _, _ = exact(10, motion="none")
        expected = K @ turned["R"] @ np.linalg.inv(K)                                  # a pure turn: H = K R K^-1
        H = g.homography(turned["x1"], turned["x2"])
        self.assertLess(np.abs(H / H[2, 2] - expected / expected[2, 2]).max(), 1e-6)
        depth, _, _ = exact(10)
        self.assertGreater(np.median(g.transfer_error(g.homography(depth["x1"], depth["x2"]), depth["x1"], depth["x2"])), 2.0)

    def test_the_plane_share_tells_the_cases_apart(self):
        def share(**setting):
            made = scenes.make(np.random.default_rng(11), **setting)
            return g.plane_share(made["x1"], made["x2"], 2.0, np.random.default_rng(0))
        self.assertLess(share(), 0.5)
        self.assertLess(share(motion="forward"), 0.6)
        self.assertGreater(share(shape="plane"), 0.85)
        self.assertGreater(share(motion="none"), 0.85)


class Kitti(unittest.TestCase):
    def test_reading_the_camera_and_the_poses(self):
        with tempfile.TemporaryDirectory() as folder:
            calib, poses = pathlib.Path(folder) / "calib.txt", pathlib.Path(folder) / "poses.txt"
            calib.write_text("P0: 700 0 600 0 0 700 180 0 0 0 1 0\nP1: 700 0 600 -380 0 700 180 0 0 0 1 0\n")
            np.testing.assert_allclose(run_kitti.read_camera(calib), [[700, 0, 600], [0, 700, 180], [0, 0, 1]])
            poses.write_text("1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 0 0 1 0 0 0 0 1 2\n")           # two metres forward
            read = run_kitti.read_poses(poses)
            self.assertEqual(read.shape, (2, 4, 4))
            R, t = run_kitti.true_motion(read, 0, 1)
            np.testing.assert_allclose(R, np.eye(3))
            np.testing.assert_allclose(t, [0, 0, -2])                                 # the scene comes two metres nearer
            calib.write_text("nothing here\n")
            self.assertRaises(ValueError, run_kitti.read_camera, calib)

    def test_the_summary_leaves_out_pairs_where_the_car_stood_still(self):
        moving = {name: [0.1, 1.0] for name in run_kitti.METHODS}
        moving.update({"moved_m": 1.0, "five-point RANSAC, polished": [0.05, 0.5], "OpenCV five-point RANSAC": [0.2, 8.0]})
        still = {name: [0.1, 90.0] for name in run_kitti.METHODS}
        still["moved_m"] = 0.0
        out = run_kitti.summary([moving, still])
        self.assertEqual((out["pairs"], out["moving"]), (2, 1))
        self.assertEqual(out["five-point RANSAC, polished"]["direction_deg"], 0.5)
        self.assertEqual(out["OpenCV five-point RANSAC"]["direction_within_5_deg"], 0.0)
        self.assertEqual(len(run_kitti.METHODS), 4)


class Study(unittest.TestCase):
    def test_medians(self):
        out = run_study.medians([(0.1, 1.0), (0.3, 9.0), (0.2, 2.0)])
        self.assertEqual((out["rotation_deg"], out["direction_deg"]), (0.2, 2.0))
        self.assertAlmostEqual(out["direction_within_5_deg"], 2 / 3)
        self.assertIsNone(run_study.medians([(0.1, None)])["direction_deg"])


if __name__ == "__main__":
    unittest.main()
