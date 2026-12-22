"""Property tests for the pose maths (#39): mirroring, the distance matrices, diverse sampling and the histogram
divergence. Example tests pin the cases someone thought of; these generate the rest.

Where a second implementation is cheap (a per-joint loop for the distance, a brute-force greedy pick for the
sampler), the property is agreement with it. Elsewhere it is what must hold for any input: a mirror undoes itself,
a matrix is symmetric, a divergence stays in [0, 1].

A float result is compared exactly where the code promises it (a permutation, a negation, a copied triangle) and
within rounding where it only can be close (a sum taken in another order, a float32 kernel).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from argus_puppet import embedding
from argus_puppet.compare import js_divergence
from argus_puppet.embedding import (
    BODY_FLIP,
    JOINT_WEIGHTS,
    LIMB_JOINTS,
    NUM_JOINTS,
    PoseVector,
    canonicalize,
    cross_distances,
    embed_or_reason,
    handedness,
    mirror,
    mirror_vector,
    pairwise_distances,
    pose_distance,
)
from argus_puppet.sampling import farthest_point_sample
from argus_puppet.skeleton import FLIP_PERMUTATION, NUM_KEYPOINTS, flip_horizontal

# ── strategies ───────────────────────────────────────────────────────────────────────────────────────────────────

# Coordinates in torso units. The short list makes exact ties and exact mirror images likely.
ROUND = st.sampled_from([0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0])
COORD = st.one_of(ROUND, st.floats(-8.0, 8.0, allow_nan=False, width=64))
coords_17 = hnp.arrays(np.float64, (NUM_JOINTS, 2), elements=COORD)
masks_17 = st.one_of(
    hnp.arrays(np.bool_, (NUM_JOINTS,)),
    st.just(np.ones(NUM_JOINTS, dtype=bool)),
    hnp.arrays(np.bool_, (NUM_JOINTS,), elements=st.booleans(), fill=st.just(True)),
)


@st.composite
def near_ties(draw) -> tuple[np.ndarray, np.ndarray]:
    """A pose whose weighted mean x sits within a few ulps of the tie threshold, where a mirror image summed in
    another order could land on the other side of it."""
    c = draw(coords_17).copy()
    m = draw(masks_17).copy()
    j = draw(st.integers(0, NUM_JOINTS - 1))
    m[j] = True
    w = JOINT_WEIGHTS * m
    c[j, 0] = 0.0
    rest = float((w * c[:, 0]).sum())
    target = 0.0
    c[j, 0] = (target * float(w.sum()) - rest) / float(w[j])
    for _ in range(draw(st.integers(0, 6))):
        c[j, 0] = np.nextafter(c[j, 0], draw(st.sampled_from([-np.inf, np.inf])))
    return c, m


poses = st.one_of(st.tuples(coords_17, masks_17), near_ties())


def self_mirrored(c: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pose made its own mirror image: left joints copied to the right with x negated, the nose on the midline."""
    c, m = c.copy(), m.copy()
    for j in range(NUM_JOINTS):
        k = int(BODY_FLIP[j])
        if j < k:
            c[k] = (-c[j, 0], c[j, 1])
            m[k] = m[j]
        elif j == k:
            c[j, 0] = 0.0
    return c, m


def vector(c: np.ndarray, m: np.ndarray) -> PoseVector:
    return PoseVector(coords=c, mask=m, scale_px=100.0)


@st.composite
def pose_sets(draw, min_size: int = 0, max_size: int = 9) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(min_size, max_size))
    c = draw(hnp.arrays(np.float64, (n, NUM_JOINTS, 2), elements=COORD))
    m = draw(
        st.one_of(
            hnp.arrays(np.bool_, (n, NUM_JOINTS)),
            hnp.arrays(np.bool_, (n, NUM_JOINTS), elements=st.booleans(), fill=st.just(True)),
        )
    )
    return c, m


class small_chunks:
    """Distance chunks of *rows* rows for a set of *cols* poses (so a small set crosses several chunk boundaries)."""

    def __init__(self, rows: int, cols: int) -> None:
        self.elements = rows * max(1, cols) * NUM_JOINTS * 2
        self.patch = pytest.MonkeyPatch()

    def __enter__(self) -> None:
        self.patch.setattr(embedding, "_CHUNK_ELEMENTS", self.elements)

    def __exit__(self, *exc: object) -> None:
        self.patch.undo()


# ── mirroring ────────────────────────────────────────────────────────────────────────────────────────────────────


@given(poses)
def test_mirror_twice_is_the_pose_itself(pose) -> None:
    c, m = pose
    c2, m2 = mirror(*mirror(c, m))
    assert np.array_equal(c2, c)
    assert np.array_equal(m2, m)
    mc, mm = mirror(c, m)
    assert np.array_equal(mc[:, 0], -c[BODY_FLIP, 0])
    assert np.array_equal(mc[:, 1], c[BODY_FLIP, 1])
    assert np.array_equal(mm, m[BODY_FLIP])


@given(
    kp=hnp.arrays(
        np.float64,
        st.sampled_from([(NUM_KEYPOINTS, 3), (2, NUM_KEYPOINTS, 3), (NUM_KEYPOINTS, 2)]),
        elements=st.one_of(st.floats(-1e6, 1e6, allow_nan=False), st.just(float("nan"))),
        fill=st.floats(0.0, 2000.0),
    ),
    width=st.one_of(st.integers(1, 8192), st.floats(1.0, 8192.0)),
)
def test_flip_horizontal_twice_is_the_input(kp: np.ndarray, width: float) -> None:
    once = flip_horizontal(kp, width)
    twice = flip_horizontal(once, width)
    # The points come back to their own rows, and every column but x comes back bit for bit (NaN included).
    assert np.array_equal(once[..., 1:], kp[..., FLIP_PERMUTATION, 1:], equal_nan=True)
    assert np.array_equal(twice[..., 1:], kp[..., 1:], equal_nan=True)
    # x is (width - 1) - x taken twice: two subtractions, so equal within their rounding, never bit for bit.
    x = kp[..., 0]
    slack = 4 * np.finfo(np.float64).eps * (abs(width - 1) + np.abs(np.nan_to_num(x)))
    assert np.array_equal(np.isnan(twice[..., 0]), np.isnan(x))
    assert np.all(np.isnan(x) | (np.abs(twice[..., 0] - x) <= slack))


@given(poses)
def test_handedness_of_a_mirrored_pose_is_the_negative(pose) -> None:
    c, m = pose
    h = handedness(c, m)
    assert np.isfinite(h)
    assert handedness(*mirror(c, m)) == -h  # exactly: the tie threshold must fall the same way for both
    # In a batch too, and to the same number as alone: a pose must not tie in a set and not on its own.
    mc, mm = mirror(c, m)
    for batch in (
        handedness(np.stack([c, mc]), np.stack([m, mm])),
        handedness(np.stack([c, mc, c, mc, c]), np.stack([m, mm, m, mm, m]))[-2:][::-1],
        handedness(np.stack([[c, mc]] * 3), np.stack([[m, mm]] * 3))[2],
    ):
        assert batch[0] == h
        assert batch[1] == -h


def test_handedness_ignores_non_finite_masked_joints() -> None:
    c = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    m = np.zeros(NUM_JOINTS, dtype=bool)
    m[5] = True
    c[5] = (1.5, 2.0)
    c[0] = (np.nan, 0.0)
    c[1] = (np.inf, -np.inf)
    h = handedness(c, m)
    assert np.isfinite(h) and h == pytest.approx(1.5)


def _same_pose(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    """Equal masks and equal coordinates at every confident joint (a masked joint's coordinates carry no meaning)."""
    return np.array_equal(a[1], b[1]) and np.array_equal(a[0][a[1]], b[0][b[1]])


# Found by this test: a pose whose weighted mean x rounds to one side of the tie threshold and its mirror image's to
# the other, so the two were canonicalised by different rules. Shrunk; every run checks it.
@example(pose=(np.array([[1.2000000000000002e-09, 0.0]] + [[0.0, 0.0]] * 16), np.arange(NUM_JOINTS) < 3))
@given(st.one_of(poses, poses.map(lambda p: self_mirrored(*p))))
def test_canonicalize_is_the_same_for_a_pose_and_its_mirror_image(pose) -> None:
    c, m = pose
    kept = canonicalize(c, m)
    assert _same_pose(kept, canonicalize(*mirror(c, m)))
    assert _same_pose(kept, (c, m)) or _same_pose(kept, mirror(c, m))  # one of the two, never a blend
    assert _same_pose(canonicalize(*kept), kept)
    # In a batch the pose and its mirror image still come out as one pose: the one each gives alone.
    both = canonicalize(np.stack([c, mirror(c, m)[0]]), np.stack([m, mirror(c, m)[1]]))
    assert _same_pose((both[0][0], both[1][0]), kept)
    assert _same_pose((both[0][1], both[1][1]), kept)


KEYPOINT_SCORE = st.sampled_from([0.0, 0.05, 0.1, 0.2, 0.3, 0.9, 1.0])


@given(
    xy=hnp.arrays(np.float64, (NUM_KEYPOINTS, 2), elements=st.floats(0.0, 1024.0, width=32)),
    scores=hnp.arrays(np.float64, (NUM_KEYPOINTS,), elements=KEYPOINT_SCORE, fill=st.just(0.9)),
    width=st.integers(1, 2048),
)
def test_a_flipped_image_embeds_as_the_mirror_vector(xy: np.ndarray, scores: np.ndarray, width: int) -> None:
    kp = np.concatenate([xy, scores[:, None]], axis=1)
    v = embed_or_reason(kp)
    f = embed_or_reason(flip_horizontal(kp, width))
    if isinstance(v, str) or isinstance(f, str):
        assert v == f  # unusable either way round, and for the same reason
        return
    want = mirror_vector(v)
    assert np.array_equal(f.mask, want.mask)
    assert f.scale_px == pytest.approx(v.scale_px, rel=1e-9)
    np.testing.assert_allclose(f.coords, want.coords, atol=1e-6 * (1 + 2048 / v.scale_px))
    self_d = pose_distance(v, v)
    flip_d = pose_distance(v, f)
    if math.isnan(self_d):
        assert math.isnan(flip_d)
    else:
        assert flip_d == pytest.approx(0.0, abs=1e-3)


# ── distances ────────────────────────────────────────────────────────────────────────────────────────────────────

# The kernels work in float32 on coordinates up to 8 torso units: a distance is right to about 1e-5.
TOL = 2e-4


def reference_distance(a, ma, b, mb, min_shared: int, min_limb: int) -> float:
    """The mirror-invariant distance as its definition reads, one joint at a time in float64."""

    def one_way(b: np.ndarray, mb: np.ndarray) -> float:
        shared = [j for j in range(NUM_JOINTS) if ma[j] and mb[j]]
        if len(shared) < min_shared or sum(j in LIMB_JOINTS for j in shared) < min_limb:
            return math.nan
        total = sum(float(JOINT_WEIGHTS[j]) for j in shared)
        if total == 0:
            return 0.0
        return sum(float(JOINT_WEIGHTS[j]) * math.dist(a[j], b[j]) for j in shared) / total

    posed, mirrored = one_way(b, mb), one_way(*mirror(b, mb))
    if math.isnan(posed):
        return mirrored
    return posed if math.isnan(mirrored) else min(posed, mirrored)


thresholds = st.tuples(st.integers(0, 8), st.integers(0, 4))


@given(a=poses, b=poses, mins=st.one_of(st.just((6, 2)), thresholds))
def test_pose_distance_is_symmetric_mirror_invariant_and_nan_only_without_shared_joints(a, b, mins) -> None:
    va, vb = vector(*a), vector(*b)
    kw = {"min_shared_joints": mins[0], "min_shared_limb_joints": mins[1]}
    d = pose_distance(va, vb, **kw)
    want = reference_distance(*a, *b, *mins)
    # NaN exactly when neither orientation shares enough joints; otherwise a finite distance, never negative.
    assert math.isnan(d) == math.isnan(want)
    back = pose_distance(vb, va, **kw)
    against_mirror = pose_distance(va, mirror_vector(vb), **kw)
    mirrored_both = pose_distance(mirror_vector(va), mirror_vector(vb), **kw)
    for other in (back, against_mirror, mirrored_both):
        assert math.isnan(other) == math.isnan(d)
    if math.isnan(d):
        return
    assert d >= 0.0 and math.isfinite(d)
    assert d == pytest.approx(want, abs=TOL)
    assert against_mirror == d  # the same two orientations, the other way round: the smaller is the same number
    assert back == pytest.approx(d, abs=TOL)  # the joints are summed in another order
    assert mirrored_both == pytest.approx(d, abs=TOL)


@given(pose=poses, mins=thresholds)
def test_a_pose_is_at_distance_zero_from_itself_and_its_mirror_or_not_comparable(pose, mins) -> None:
    v = vector(*pose)
    kw = {"min_shared_joints": mins[0], "min_shared_limb_joints": mins[1]}
    m = pose[1]
    self_comparable = int(m.sum()) >= mins[0] and int(m[list(LIMB_JOINTS)].sum()) >= mins[1]
    d_self = pose_distance(v, v, **kw)
    if self_comparable:
        assert d_self == 0.0
    else:
        assert math.isnan(d_self)
    mv = mirror_vector(v)
    d_mirror = pose_distance(v, mv, **kw)
    if self_comparable:
        # pose_distance is mirror-invariant, so comparing v with mirror(v) matches v against v under the flip.
        assert d_mirror == 0.0
    else:
        # With the unflipped mask, mirror(v) can only be compared if shared joints meet the threshold.
        assert math.isnan(d_mirror) or d_mirror >= 0.0


@given(st.data())
def test_the_pairwise_matrix_is_symmetric_zero_on_the_diagonal_and_agrees_with_cross(data) -> None:
    c, m = data.draw(pose_sets())
    n = len(c)
    mins = data.draw(st.one_of(st.just((6, 2)), thresholds))
    kw = {"min_shared_joints": mins[0], "min_shared_limb_joints": mins[1]}
    rows = data.draw(st.integers(1, max(1, n + 2)))  # rows per chunk: under, at and over the set's size
    whole = pairwise_distances(c, m, dtype=np.float64, **kw)
    with small_chunks(rows, n):
        assert n == 0 or embedding._rows_per_chunk(n) == rows
        chunked = pairwise_distances(c, m, dtype=np.float64, **kw)
        cross = cross_distances(c, m, c, m, **kw)
    assert whole.shape == chunked.shape == cross.shape == (n, n)
    for matrix in (whole, chunked):
        assert np.array_equal(matrix, matrix.T, equal_nan=True)  # exactly: one triangle is a copy of the other
        assert not np.diagonal(matrix).any()  # 0 even for a pose too sparse to compare with anything
    off = ~np.eye(n, dtype=bool)
    assert np.array_equal(np.isnan(whole), np.isnan(chunked))
    assert np.array_equal(np.isnan(whole)[off], np.isnan(cross)[off])
    np.testing.assert_allclose(chunked, whole, atol=TOL, equal_nan=True)
    np.testing.assert_allclose(cross[off], whole[off], atol=TOL, equal_nan=True)
    assert np.all(np.isnan(whole) | (whole >= 0))
    for i in range(n):
        for j in range(n):
            if i != j:
                want = reference_distance(c[i], m[i], c[j], m[j], *mins)
                assert math.isnan(whole[i, j]) == math.isnan(want)
                if not math.isnan(want):
                    assert whole[i, j] == pytest.approx(want, abs=TOL)


@given(st.data())
def test_cross_distances_do_not_depend_on_the_chunking(data) -> None:
    a, ma = data.draw(pose_sets(max_size=6))
    b, mb = data.draw(pose_sets(max_size=6))
    whole = cross_distances(a, ma, b, mb)
    with small_chunks(data.draw(st.integers(1, 7)), len(b)):
        chunked = cross_distances(a, ma, b, mb)
    assert whole.shape == chunked.shape == (len(a), len(b))
    assert np.array_equal(np.isnan(whole), np.isnan(chunked))
    np.testing.assert_allclose(chunked, whole, atol=TOL, equal_nan=True)
    for i in range(len(a)):
        for j in range(len(b)):
            want = reference_distance(a[i], ma[i], b[j], mb[j], 6, 2)
            assert math.isnan(whole[i, j]) == math.isnan(want)
            if not math.isnan(want):
                assert whole[i, j] == pytest.approx(want, abs=TOL)


# ── sampling ─────────────────────────────────────────────────────────────────────────────────────────────────────

DISTANCE = st.one_of(
    st.sampled_from([0.0, 1.0, 2.0, float("nan"), float("inf")]),  # ties, and pairs that cannot be compared
    st.floats(0.0, 10.0),
)


@st.composite
def sampling_cases(draw) -> dict:
    n = draw(st.integers(1, 9))
    upper = draw(st.lists(DISTANCE, min_size=n * n, max_size=n * n))
    d = np.array(upper, dtype=np.float64).reshape(n, n)
    d = np.triu(d, 1)
    d = d + d.T  # symmetric; the diagonal is ignored
    candidates = draw(st.none() | st.lists(st.integers(0, n - 1), min_size=1, max_size=n + 2))
    pool = sorted(set(range(n) if candidates is None else candidates))
    clusters = draw(st.none() | st.lists(st.none() | st.integers(0, 3), min_size=n, max_size=n))
    start = draw(st.none() | st.sampled_from(pool))
    k = draw(st.integers(-1, n + 2))
    return {"d": d, "k": k, "candidates": candidates, "pool": pool, "clusters": clusters, "start": start}


def _groups(case: dict) -> dict[int, object]:
    """Each candidate's cluster: its id, or one shared group for every ``None``."""
    clusters = case["clusters"]
    return {i: ("none" if clusters[i] is None else clusters[i]) for i in case["pool"]}


def reference_sample(case: dict, first: int) -> list[int]:
    """Greedy max-min by brute force: the candidate farthest from its nearest comparable pick, among the clusters
    picked least so far; a candidate comparable with no pick ranks after every comparable one; ties to the index."""
    d, pool = case["d"], case["pool"]
    group = _groups(case) if case["clusters"] is not None else dict.fromkeys(pool, 0)
    picked = [first]
    while len(picked) < min(case["k"], len(pool)):
        left = [i for i in pool if i not in picked]
        counts = {g: sum(group[p] == g for p in picked) for g in {group[i] for i in left}}
        least = min(counts.values())
        best, best_key = -1, (-1, -1.0)
        for i in (i for i in left if counts[group[i]] == least):
            usable = [float(d[i, p]) for p in picked if math.isfinite(d[i, p])]
            key = (1, min(usable)) if usable else (0, 0.0)
            if key > best_key:
                best, best_key = i, key
        picked.append(best)
    return picked


@given(sampling_cases())
def test_farthest_point_sample_picks_distinct_candidates_of_the_expected_length(case: dict) -> None:
    kw = {"start": case["start"], "clusters": case["clusters"], "candidates": case["candidates"]}
    got = farthest_point_sample(case["d"], case["k"], **kw)
    pool = case["pool"]
    assert len(got) == max(0, min(case["k"], len(pool)))
    assert len(set(got)) == len(got)
    assert set(got) <= set(pool)
    assert all(type(i) is int for i in got)
    if got and case["start"] is not None:
        assert got[0] == case["start"]
    if case["k"] >= len(pool):
        assert sorted(got) == pool
    # Without a seed the result is a pure function of the distances: again, and through a callable.
    assert farthest_point_sample(case["d"], case["k"], **kw) == got
    assert farthest_point_sample(lambda i, j: float(case["d"][i, j]), case["k"], n=len(case["d"]), **kw) == got
    if got:
        assert got == reference_sample(case, got[0])


@given(case=sampling_cases(), seed=st.integers(0, 2**32 - 1))
def test_a_seeded_sample_is_repeatable_and_keeps_the_same_guarantees(case: dict, seed: int) -> None:
    kw = {"start": case["start"], "clusters": case["clusters"], "candidates": case["candidates"], "seed": seed}
    got = farthest_point_sample(case["d"], case["k"], **kw)
    assert farthest_point_sample(case["d"], case["k"], **kw) == got
    assert len(got) == max(0, min(case["k"], len(case["pool"])))
    assert len(set(got)) == len(got) and set(got) <= set(case["pool"])
    if got and case["start"] is not None:
        assert got[0] == case["start"]
    _assert_balanced(case, got)


def _assert_balanced(case: dict, got: list[int]) -> None:
    """No cluster is two picks ahead of another that still had an item to give. (Counts within one of each other
    holds only until a small cluster runs out; after that the larger ones go on alone.)"""
    if case["clusters"] is None or not got:
        return
    group = _groups(case)
    size = {g: sum(group[i] == g for i in case["pool"]) for g in set(group.values())}
    count = {g: sum(group[i] == g for i in got) for g in size}
    for g in size:
        for h in size:
            assert count[g] >= min(size[g], count[h] - 1), (count, size)
    # ... at every step, not only at the end.
    for stop in range(1, len(got)):
        prefix = {g: sum(group[i] == g for i in got[:stop]) for g in size}
        assert all(prefix[g] >= min(size[g], prefix[h] - 1) for g in size for h in size), (got, stop)


@given(sampling_cases())
def test_a_stratified_sample_keeps_the_cluster_counts_level(case: dict) -> None:
    assume(case["clusters"] is not None)
    kw = {"start": case["start"], "clusters": case["clusters"], "candidates": case["candidates"]}
    _assert_balanced(case, farthest_point_sample(case["d"], case["k"], **kw))


# ── divergence ───────────────────────────────────────────────────────────────────────────────────────────────────

# Counts, or weights within a range a sum cannot overflow or lose (the callers pass label counts).
WEIGHT = st.one_of(st.integers(0, 10**6), st.just(0.0), st.floats(1e-6, 1e9))
KEYS = st.sampled_from(["standing", "sitting", "lying", "kneeling", "other"])
histogram_pairs = st.one_of(
    st.integers(0, 8).flatmap(
        lambda n: st.tuples(st.lists(WEIGHT, min_size=n, max_size=n), st.lists(WEIGHT, min_size=n, max_size=n))
    ),
    st.tuples(st.dictionaries(KEYS, WEIGHT), st.dictionaries(KEYS, WEIGHT)),
)


def _scaled(h, factor: float):
    return {k: v * factor for k, v in h.items()} if isinstance(h, dict) else [v * factor for v in h]


def _values(h) -> list[float]:
    return list(h.values()) if isinstance(h, dict) else list(h)


@given(pair=histogram_pairs, factor=st.one_of(st.sampled_from([2.0, 0.5, 3.0, 1000.0]), st.floats(1e-3, 1e3)))
def test_js_divergence_is_bounded_symmetric_zero_on_itself_and_scale_free(pair, factor: float) -> None:
    p, q = pair
    d = js_divergence(p, q)
    assert -1e-12 <= d <= 1.0 + 1e-12
    assert js_divergence(q, p) == pytest.approx(d, abs=1e-12)
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert js_divergence(q, q) == pytest.approx(0.0, abs=1e-12)
    assert js_divergence(p, _scaled(p, factor)) == pytest.approx(0.0, abs=1e-9)
    assert js_divergence(_scaled(p, factor), q) == pytest.approx(d, abs=1e-9)
    assert js_divergence(p, _scaled(q, factor)) == pytest.approx(d, abs=1e-9)
    # Nothing in common is 1; an empty histogram has nothing in common with a non-empty one.
    if isinstance(p, dict):
        support_p, support_q = {k for k, v in p.items() if v > 0}, {k for k, v in q.items() if v > 0}
    else:
        support_p, support_q = {i for i, v in enumerate(p) if v > 0}, {i for i, v in enumerate(q) if v > 0}
    if not support_p and not support_q:
        assert d == 0.0
    elif not (support_p & support_q):
        assert d == pytest.approx(1.0, abs=1e-9)
    elif support_p == support_q and len(support_p) == 1:
        assert d == pytest.approx(0.0, abs=1e-9)


@given(p=st.lists(st.integers(0, 50), min_size=1, max_size=6), data=st.data())
def test_js_divergence_does_not_depend_on_the_order_of_the_bins_or_on_empty_ones(p: list[int], data) -> None:
    q = data.draw(st.lists(st.integers(0, 50), min_size=len(p), max_size=len(p)))
    order = data.draw(st.permutations(range(len(p))))
    d = js_divergence(p, q)
    assert js_divergence([p[i] for i in order], [q[i] for i in order]) == pytest.approx(d, abs=1e-9)
    assert js_divergence([*p, 0], [*q, 0]) == pytest.approx(d, abs=1e-12)
    keys = [f"k{i}" for i in range(len(p))]
    assert js_divergence(dict(zip(keys, p, strict=True)), dict(zip(keys, q, strict=True))) == pytest.approx(d, abs=1e-9)
