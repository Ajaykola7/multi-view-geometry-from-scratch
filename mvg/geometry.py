"""From matched points in two pictures to the motion between the cameras.

Conventions. A point X in the first camera's frame is R X + t in the second's. Pixels are (x, y) rows. With
calibrated points y = K^-1 (x, y, 1), the essential matrix E = [t]x R satisfies y2' E y1 = 0 for every match; with
raw pixels the fundamental matrix F = K^-T E K^-1 does the same. The translation is only ever known up to scale.
"""

from __future__ import annotations

import numpy as np


def homogeneous(points):
    return np.column_stack([points, np.ones(len(points))])


def calibrated(K, pixels):
    """Pixels as directions in the camera's frame, with z = 1."""
    return homogeneous(pixels) @ np.linalg.inv(K).T


def normalise(points):
    """Hartley's normalisation: shift the points' centre to the origin and scale them to an average distance of
    sqrt(2) from it. Returns the 3 by 3 matrix that does it and the points after."""
    centre = points.mean(0)
    scale = np.sqrt(2) / max(np.linalg.norm(points - centre, axis=1).mean(), 1e-12)
    T = np.array([[scale, 0.0, -scale * centre[0]], [0.0, scale, -scale * centre[1]], [0.0, 0.0, 1.0]])
    return T, homogeneous(points) @ T.T


def epipolar_rows(a, b):
    """One row per match of the linear system  b' M a = 0  in the nine entries of M (in row order)."""
    return np.concatenate([b[..., 0:1] * a, b[..., 1:2] * a, b[..., 2:3] * a], axis=-1)


def fundamental(x1, x2, normalised=True):
    """The eight-point algorithm on eight or more pixel matches: x2' F x1 = 0, with F of rank 2.

    Without `normalised` the pixels go in as they are, which is the algorithm as first written and is here to
    show why nobody uses it that way.
    """
    if len(x1) < 8:
        raise ValueError("the eight-point algorithm needs at least eight matches")
    if normalised:
        (T1, a), (T2, b) = normalise(np.asarray(x1, float)), normalise(np.asarray(x2, float))
    else:
        T1 = T2 = np.eye(3)
        a, b = homogeneous(x1), homogeneous(x2)
    F = np.linalg.svd(epipolar_rows(a, b))[2][-1].reshape(3, 3)
    u, s, vt = np.linalg.svd(F)
    F = T2.T @ (u * [s[0], s[1], 0.0]) @ vt @ T1             # the nearest matrix of rank 2, back in pixels
    return F / np.linalg.norm(F)


def nearest_essential(M):
    """The nearest matrix with two equal singular values and one zero: what an essential matrix must be."""
    u, _, vt = np.linalg.svd(M)
    return (u * [1.0, 1.0, 0.0]) @ vt


def essential(y1, y2):
    """The eight-point algorithm on calibrated points, then the nearest essential matrix."""
    if len(y1) < 8:
        raise ValueError("the eight-point algorithm needs at least eight matches")
    (T1, a), (T2, b) = normalise(y1[:, :2] / y1[:, 2:3]), normalise(y2[:, :2] / y2[:, 2:3])
    M = np.linalg.svd(epipolar_rows(a, b))[2][-1].reshape(3, 3)
    return nearest_essential(T2.T @ M @ T1)


# The twenty monomials of degree three or less in x, y, z, as exponents. The first ten are the cubes, which the
# five-point solver eliminates; the last ten are what is left to work in.
MONOMIALS = [(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2), (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3),
             (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]


def _cubic_table():
    """table[m, p, q, r] is 1 when the product of variables p, q and r (0, 1, 2 for x, y, z and 3 for the number
    one) is monomial m. With it, the product of three linear polynomials is one einsum."""
    table = np.zeros((20, 4, 4, 4))
    for p in range(4):
        for q in range(4):
            for r in range(4):
                powers = tuple(sum(1 for v in (p, q, r) if v == axis) for axis in range(3))
                table[MONOMIALS.index(powers), p, q, r] = 1.0
    return table


CUBIC = _cubic_table()
LEVI_CIVITA = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    LEVI_CIVITA[_i, _j, _k], LEVI_CIVITA[_i, _k, _j] = 1.0, -1.0


def five_point(y1, y2):
    """Every essential matrix consistent with five calibrated matches (Nister, 2004, solved as in Stewenius et
    al., 2006). `y1` and `y2` hold five matches each, or a stack of such sets: shape (..., 5, 3).

    Five matches leave four free numbers in E, written E = x E1 + y E2 + z E3 + E4. An essential matrix must also
    satisfy det E = 0 and 2 E E' E - trace(E E') E = 0: ten cubic equations in x, y, z. Eliminating the ten cubic
    monomials leaves a 10 by 10 matrix whose eigenvectors are the solutions, at most ten of them.

    Returns (E, real): E of shape (..., 10, 3, 3), each scaled to unit size, and which of them are real solutions.
    """
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    basis = np.linalg.svd(epipolar_rows(y1, y2))[2][..., 5:, :]                 # the four free directions
    linear = np.moveaxis(basis.reshape(basis.shape[:-2] + (4, 3, 3)), -3, -1)    # E's entries as [x, y, z, 1] coefficients
    # Products of linear polynomials, two at a time: [.., p, q] holds the coefficient of (variable p)(variable q).
    gram = np.einsum("...acp,...dcq->...adpq", linear, linear)                                    # E E'
    minors = np.einsum("ijk,...jq,...kr->...iqr", LEVI_CIVITA, linear[..., 1, :, :], linear[..., 2, :, :])
    det = np.einsum("...ip,...iqr->...pqr", linear[..., 0, :, :], minors).reshape(linear.shape[:-3] + (64,)) @ CUBIC.reshape(20, 64).T
    cube = np.einsum("...adpq,...der->...aepqr", gram, linear)                                    # E E' E
    trace = np.einsum("...pq,...aer->...aepqr", np.einsum("...ccpq->...pq", gram), linear)        # trace(E E') E
    rest = (2 * cube - trace).reshape(linear.shape[:-3] + (9, 64)) @ CUBIC.reshape(20, 64).T
    rows = np.concatenate([det[..., None, :], rest], axis=-2)
    try:
        lower = np.linalg.solve(rows[..., :10], rows[..., 10:])                 # each cube in terms of the lower monomials
    except np.linalg.LinAlgError:
        lower = np.linalg.pinv(rows[..., :10]) @ rows[..., 10:]
    action = np.zeros(lower.shape)                                              # multiplying [x2, xy, xz, y2, yz, z2, x, y, z, 1] by x
    action[..., :6, :] = -lower[..., :6, :]
    action[..., 6, 0] = action[..., 7, 1] = action[..., 8, 2] = action[..., 9, 6] = 1.0
    action = np.where(np.isfinite(action), action, 0.0)
    values, vectors = np.linalg.eig(action)
    scale = np.where(np.abs(vectors[..., 9, :]) > 1e-300, vectors[..., 9, :], 1e-300)
    xyz = np.real(vectors[..., 6:9, :] / scale[..., None, :])                   # (..., 3, 10): x, y, z of each solution
    real = np.abs(np.imag(values)) <= 1e-8 * (1.0 + np.abs(values))
    weights = np.concatenate([xyz, np.ones(xyz.shape[:-2] + (1, 10))], axis=-2)  # (..., 4, 10)
    E = np.einsum("...rcp,...ps->...src", linear, weights)
    size = np.linalg.norm(E, axis=(-2, -1), keepdims=True)
    return E / np.where(size > 1e-300, size, 1.0), real & np.isfinite(E).all(axis=(-2, -1))


def sampson(M, a, b):
    """The squared Sampson distance of each match from the epipolar constraint b' M a = 0: to first order, how far
    the two points would have to move, in total, to satisfy it. `a` and `b` are homogeneous with last entry 1."""
    Ma, Mtb = a @ np.swapaxes(M, -1, -2), b @ M
    top = (b * Ma).sum(-1) ** 2
    return top / np.maximum(Ma[..., 0] ** 2 + Ma[..., 1] ** 2 + Mtb[..., 0] ** 2 + Mtb[..., 1] ** 2, 1e-300)


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def exp(vector):
    """The rotation by |vector| radians about vector."""
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3) + skew(vector)
    k = skew(np.asarray(vector) / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rotation_angle(R):
    """The angle of a rotation, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def direction_angle(a, b):
    """The angle between two directions, in degrees."""
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def decompose(E):
    """The four motions an essential matrix allows: two rotations, each with the translation either way."""
    u, _, vt = np.linalg.svd(E)
    if np.linalg.det(u) < 0:
        u = -u
    if np.linalg.det(vt) < 0:
        vt = -vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = u[:, 2]
    return [(u @ W @ vt, t), (u @ W @ vt, -t), (u @ W.T @ vt, t), (u @ W.T @ vt, -t)]


def triangulate(P1, P2, a, b):
    """The 3D point for each match, by the linear method: the point whose two projections are nearest the two
    measurements in an algebraic sense. `a` and `b` are homogeneous image points; P1 and P2 are 3 by 4."""
    rows = np.stack([a[:, 0:1] * P1[2] - a[:, 2:3] * P1[0], a[:, 1:2] * P1[2] - a[:, 2:3] * P1[1],
                     b[:, 0:1] * P2[2] - b[:, 2:3] * P2[0], b[:, 1:2] * P2[2] - b[:, 2:3] * P2[1]], axis=1)
    X = np.linalg.svd(rows)[2][:, -1]
    return X[:, :3] / np.where(np.abs(X[:, 3:4]) > 1e-300, X[:, 3:4], 1e-300)


def depths(R, t, a, b):
    """How far along its ray each matched point lies, in the first camera and in the second, for the motion R, t:
    the least-squares answer to  depth2 * b = depth1 * R a + t.  Quick, and enough to tell front from behind."""
    turned = a @ R.T
    across = np.cross(b, turned)
    first = -(np.cross(b, t) * across).sum(1) / np.maximum((across * across).sum(1), 1e-300)
    second = ((first[:, None] * turned + t) * b).sum(1) / (b * b).sum(1)
    return first, second


def relative_pose(E, y1, y2):
    """Of the four motions E allows, the one that puts the points in front of both cameras.

    Returns R, t (a unit vector) and which matches ended up in front of both.
    """
    best = None
    for R, t in decompose(E):
        first, second = depths(R, t, y1, y2)
        front = (first > 0) & (second > 0)
        if best is None or front.sum() > best[2].sum():
            best = (R, t, front)
    return best


def ransac(y1, y2, threshold, rng, confidence=0.999, most=2000, batch=64, sample=5):
    """Random sample consensus for the essential matrix: fit to a few matches at a time, keep the fit that the
    most matches agree with, and stop when another all-good sample is unlikely to have been missed.

    `sample` is 5 (the five-point solver, up to ten candidate matrices a sample) or 8 (the eight-point algorithm,
    one). `threshold` is a distance in the units of the calibrated points (pixels divided by the focal length).
    Candidates that nearly as many matches agree with are separated by how many of those matches they put in
    front of both cameras. That is what tells apart the two motions that explain a flat scene equally well: only
    the true one has the whole scene in front.

    Returns the best E, which matches agree with it, and how many samples were drawn.
    """
    count = len(y1)
    if count < 8:
        raise ValueError("at least eight matches are needed")
    if sample not in (5, 8):
        raise ValueError("samples are of five or of eight matches")
    a, b = y1 / y1[:, 2:3], y2 / y2[:, 2:3]
    (T1, na), (T2, nb) = normalise(a[:, :2]), normalise(b[:, :2])
    best, best_E, best_front, drawn, needed = np.zeros(count, dtype=bool), None, -1, 0, most
    while drawn < needed:
        picks = np.argpartition(rng.random((batch, count)), sample - 1, axis=1)[:, :sample]   # different matches in each sample
        if sample == 8:
            M = np.linalg.svd(epipolar_rows(na[picks], nb[picks]))[2][:, -1].reshape(-1, 3, 3)
            u, _, vt = np.linalg.svd(T2.T @ M @ T1)
            E = (u * [1.0, 1.0, 0.0]) @ vt
            agree = sampson(E, a, b) < threshold ** 2    # one row per candidate, one column per match
        else:
            E, real = five_point(a[picks], b[picks])
            E = E.reshape(-1, 3, 3)
            agree = (sampson(E, a, b) < threshold ** 2) & real.reshape(-1, 1)
        counts = agree.sum(1)
        drawn += batch
        for top in np.argsort(-counts)[:20]:
            if counts[top] < 8 or counts[top] < 0.9 * max(best.sum(), counts.max()):
                break
            front = int(relative_pose(E[top], a[agree[top]], b[agree[top]])[2].sum())
            if front > best_front:
                best, best_E, best_front = agree[top], E[top], front
                share = best.mean()
                needed = min(most, np.log(1 - confidence) / np.log(max(1 - share ** sample, 1e-12))) if share < 1 else 0
    if best_E is None:
        return essential(y1, y2), best, drawn
    if sample == 8:
        for _ in range(5):                               # refit to everything that agrees, while that set grows
            E = essential(y1[best], y2[best])
            agree = sampson(E, a, b) < threshold ** 2
            if agree.sum() <= best.sum():
                break
            best, best_E = agree, E
    return best_E, best, drawn


def refine(R, t, y1, y2, steps=15):
    """Polish a motion by least squares on the Sampson distance, over the five numbers a motion has when its
    scale is unknown: three for the rotation and two for the direction of travel."""
    a, b = y1 / y1[:, 2:3], y2 / y2[:, 2:3]
    t = t / np.linalg.norm(t)

    def moved(change):
        basis = np.linalg.svd(t[None])[2][1:]            # two directions at right angles to t
        new_t = t + change[3] * basis[0] + change[4] * basis[1]
        return exp(change[:3]) @ R, new_t / np.linalg.norm(new_t)

    def errors(change):
        new_R, new_t = moved(change)
        E = skew(new_t) @ new_R
        Ea, Etb = a @ E.T, b @ E
        return (b * Ea).sum(1) / np.sqrt(np.maximum(Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2, 1e-300))

    damping = 1e-3
    for _ in range(steps):
        zero = np.zeros(5)
        now = errors(zero)
        J = np.column_stack([(errors(np.eye(5)[k] * 1e-6) - now) / 1e-6 for k in range(5)])
        change = np.linalg.solve(J.T @ J + damping * np.eye(5), -J.T @ now)
        if (errors(change) ** 2).sum() < (now ** 2).sum():
            R, t = moved(change)
            damping = max(damping / 10, 1e-9)
            if np.abs(change).max() < 1e-10:
                break
        else:
            damping *= 10
    return R, t


def direction_given_rotation(R, y1, y2, rounds=3):
    """The direction of travel that best fits the matches once the rotation is known.

    With R fixed the epipolar constraint is linear in t: each match says t is at right angles to (R y1) x y2. The
    best t is then one eigenvector, with no starting guess to get wrong. A few rounds reweight the matches so
    that what is minimised is the Sampson distance. The sign is the one that puts the scene in front.
    """
    a, b = y1 / y1[:, 2:3], y2 / y2[:, 2:3]
    across = np.cross(a @ R.T, b)
    weight = np.ones(len(a))
    t = np.array([0.0, 0.0, 1.0])
    for _ in range(rounds):
        t = np.linalg.eigh((across * weight[:, None]).T @ across)[1][:, 0]
        E = skew(t) @ R
        Ea, Etb = a @ E.T, b @ E
        weight = 1.0 / np.maximum(Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2, 1e-300)
    front = [((X[:, 2] > 0) & ((X @ R.T + way)[:, 2] > 0)).sum()
             for way in (t, -t) for X in [triangulate(np.eye(3, 4), np.column_stack([R, way]), a, b)]]
    return t if front[0] >= front[1] else -t


def homography(x1, x2):
    """The 3 by 3 matrix H with x2 ~ H x1, from four or more matches: what relates two pictures of a plane, or
    two pictures from one spot."""
    if len(x1) < 4:
        raise ValueError("a homography needs at least four matches")
    (T1, a), (T2, b) = normalise(np.asarray(x1, float)), normalise(np.asarray(x2, float))
    zero = np.zeros_like(a)
    rows = np.concatenate([np.column_stack([zero, -b[:, 2:3] * a, b[:, 1:2] * a]), np.column_stack([b[:, 2:3] * a, zero, -b[:, 0:1] * a])])
    H = np.linalg.inv(T2) @ np.linalg.svd(rows)[2][-1].reshape(3, 3) @ T1
    return H / np.linalg.norm(H)


def transfer_error(H, x1, x2):
    """How far each point lands from its match when carried across by H, and back by its inverse: the larger."""
    there = homogeneous(x1) @ H.T
    back = homogeneous(x2) @ np.linalg.inv(H).T
    return np.maximum(np.linalg.norm(there[:, :2] / there[:, 2:3] - x2, axis=1), np.linalg.norm(back[:, :2] / back[:, 2:3] - x1, axis=1))


def plane_share(x1, x2, threshold, rng, rounds=200):
    """The largest share of the matches that one homography explains to within `threshold`, found by random
    sampling. Near 1 means the matches look like a plane, or like a camera that turned without moving: either way
    the direction of travel cannot be trusted."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    best = 0.0
    for _ in range(rounds):
        pick = rng.choice(len(x1), 4, replace=False)
        try:
            H = homography(x1[pick], x2[pick])
            if abs(np.linalg.det(H)) < 1e-12:
                continue
            agree = transfer_error(H, x1, x2) < threshold
        except np.linalg.LinAlgError:
            continue
        if agree.mean() > best:
            best = float(agree.mean())
            if agree.sum() >= 8:                             # refit to everything that agrees
                best = max(best, float((transfer_error(homography(x1[agree], x2[agree]), x1, x2) < threshold).mean()))
    return best


def estimate(K, x1, x2, rng, pixels=1.0, polish=True, sample=5):
    """The whole pipeline on pixel matches: robust essential matrix, the motion it implies, and a polish.

    Returns a dict with R, t (unit), the matches that agree, and how many samples RANSAC drew.
    """
    y1, y2 = calibrated(K, x1), calibrated(K, x2)
    E, agree, drawn = ransac(y1, y2, pixels / K[0, 0], rng, sample=sample)
    R, t, front = relative_pose(E, y1[agree], y2[agree])
    limit = (pixels / K[0, 0]) ** 2

    def cost(R, t):
        """Every match counts for its Sampson distance, up to the limit: lower is a better explanation of them all."""
        return float(np.minimum(sampson(skew(t) @ R, y1, y2), limit).sum())

    if polish and agree.sum() >= 8:
        for _ in range(3):                                # a better fit agrees with more matches: polish, widen, repeat
            R, t = refine(R, t, y1[agree], y2[agree])
            # The rotation is the easy half. Holding it, the best direction is found outright and tried as a
            # second start: the eight-point fit's direction can be far off when the scene is mostly one plane.
            again = refine(R, direction_given_rotation(R, y1[agree], y2[agree]), y1[agree], y2[agree])
            if cost(*again) < cost(R, t):
                R, t = again
            wider = sampson(skew(t) @ R, y1, y2) < limit
            if wider.sum() <= agree.sum():
                break
            agree = wider
    return {"R": R, "t": t, "agree": agree, "drawn": drawn, "in_front": float(front.mean())}
