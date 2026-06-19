"""Clustering behavior on synthetic L2-normalized embeddings (deterministic)."""
from pathlib import Path

import numpy as np

from modules.profiler import (
    FaceObservation,
    _Identity,
    cluster_observations,
)

_DIM = 512
FRONT = ("front view", "pitch_neutral")
LEFT = ("left profile", "pitch_neutral")
RIGHT = ("right profile", "pitch_neutral")


def _unit(vec: np.ndarray) -> np.ndarray:
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _basis(i: int) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _cos_vec(cos_to_e0: float, off_axis: int) -> np.ndarray:
    """Unit vector with a given cosine to e0, tilted along `off_axis`."""
    s = float(np.sqrt(max(0.0, 1.0 - cos_to_e0 * cos_to_e0)))
    v = cos_to_e0 * _basis(0) + s * _basis(off_axis)
    return _unit(v)


def _obs(name: str, emb: np.ndarray, pose_bin) -> FaceObservation:
    return FaceObservation(
        photo_path=Path(name),
        bbox_xyxy=(0, 0, 10, 10),
        embedding=emb,
        pose_bin=pose_bin,
    )


def test_two_people_merge_across_pose_bins():
    # Person A (≈ e0) seen front + left; person B (≈ e1) seen front + left.
    # A and its near-variant are ~0.1 apart (merge); A vs B are ~sqrt(2)≈1.414
    # apart (stay separate) at the default 1.10 threshold.
    a = _basis(0)
    a_var = _cos_vec(0.995, 2)  # ~0.1 from a, different pose bin
    b = _basis(1)
    b_var = _unit(_basis(1) + 0.01 * _basis(3))

    people = cluster_observations(
        [
            _obs("a_front.jpg", a, FRONT),
            _obs("a_left.jpg", a_var, LEFT),
            _obs("b_front.jpg", b, FRONT),
            _obs("b_left.jpg", b_var, LEFT),
        ],
        match_threshold=1.10,
    )

    assert len(people) == 2
    assert all(p.n_faces == 2 for p in people)
    assert all(len(p.photo_paths) == 2 for p in people)
    # Most-photographed-first naming; tie broken by first-seen (A before B).
    assert people[0].person_id == "person_001"
    assert people[1].person_id == "person_002"


def test_strict_threshold_splits_cross_pose_variant():
    # The same A / A-variant pair (~0.1 apart) splits when the threshold is far
    # below that gap; exact-duplicate B observations still merge.
    a = _basis(0)
    a_var = _cos_vec(0.995, 2)
    b = _basis(1)

    people = cluster_observations(
        [
            _obs("a_front.jpg", a, FRONT),
            _obs("a_left.jpg", a_var, LEFT),
            _obs("b1.jpg", b, FRONT),
            _obs("b2.jpg", b, LEFT),
        ],
        match_threshold=0.05,
    )

    # {a}, {a_var}, {b1, b2}
    assert len(people) == 3


def _vec3(c0: float, c1: float, c2: float) -> np.ndarray:
    """Unit vector with the given coefficients on e0, e1, e2."""
    return _unit(c0 * _basis(0) + c1 * _basis(1) + c2 * _basis(2))


def test_post_pass_merges_pose_fragmented_identity():
    # Reproduces the real failure: one person split across poses by the greedy
    # pass, then rejoined by the agglomerative merge.
    #   aA  = front-view embedding (e0)
    #   aF  = another front-view embedding ~0.86 from aA (same person, <1.10)
    #   p   = a profile embedding 1.18 from aA (>1.10 → spawns a 2nd identity),
    #         but only 0.73 from aF (so the aF face mis-routes to that 2nd id)
    a_a = _basis(0)
    a_f = _cos_vec(0.63, 1)            # ||a_f - a_a|| ≈ 0.86  (≤ 1.10)
    p = _vec3(0.30, 0.70, 0.648)      # ||p - a_a|| ≈ 1.18 (> 1.10); ||p-a_f|| ≈ 0.73
    assert np.linalg.norm(p - a_a) > 1.10
    assert np.linalg.norm(p - a_f) < np.linalg.norm(a_f - a_a)  # a_f routes to p's id

    # Order forces the greedy split: front, then profile (spawns id 2), then the
    # front-variant lands on id 2 (nearer via cross-pose), then more front frames.
    people = cluster_observations(
        [
            _obs("f1.jpg", a_a, FRONT),
            _obs("prof.jpg", p, LEFT),
            _obs("f2.jpg", a_f, FRONT),
            _obs("f3.jpg", a_f, FRONT),
        ],
        match_threshold=1.10,
    )

    # Greedy alone would leave 2 identities sharing a FRONT bin 0.86 apart; the
    # merge pass collapses them into one person holding every photo.
    assert len(people) == 1
    assert people[0].n_faces == 4
    assert len(people[0].photo_paths) == 4


def test_co_occurrence_veto_keeps_same_frame_faces_apart():
    # Two faces in ONE photo with near-identical embeddings would merge on
    # distance alone — but they share a frame, so they are different people and
    # must land in two identities.
    a = _basis(0)
    a_twin = _cos_vec(0.999, 2)  # ~0.045 apart → well within threshold
    people = cluster_observations(
        [
            _obs("frame.jpg", a, FRONT),
            _obs("frame.jpg", a_twin, FRONT),
        ],
        match_threshold=1.10,
    )
    assert len(people) == 2


def test_co_occurrence_veto_blocks_merge_of_co_occurring_clusters():
    # Same fragmentation as test_post_pass_merges_* (id-1 = {front:a_a},
    # id-2 = {left:p, front:a_f}, sharing a FRONT bin 0.86 apart → would merge).
    # Here a shared frame puts a face in each, so the merge is vetoed → 2 people.
    a_a = _basis(0)
    a_f = _cos_vec(0.63, 1)            # ~0.86 from a_a
    p = _vec3(0.30, 0.70, 0.648)      # 1.18 from a_a, 0.73 from a_f

    people = cluster_observations(
        [
            _obs("f1.jpg", a_a, FRONT),      # id-1 seed
            _obs("prof.jpg", p, LEFT),       # id-2 seed (profile)
            _obs("f2.jpg", a_f, FRONT),      # routes to id-2 (nearer cross-pose)
            _obs("f3.jpg", a_f, FRONT),      # grows id-2's FRONT centroid
            _obs("shared.jpg", a_a, FRONT),  # nearest id-1 → id-1 gets shared.jpg
            _obs("shared.jpg", a_f, FRONT),  # id-1 vetoed (same frame) → id-2
        ],
        match_threshold=1.10,
    )
    # Both identities now contain shared.jpg → co-occurrence vetoes the merge
    # that test_post_pass_merges_pose_fragmented_identity relies on.
    assert len(people) == 2


def test_distance_prefers_same_pose_bin():
    # Identity has a FRONT centroid F (cos 0.95 → ~0.316 from the query) and a
    # LEFT centroid L (cos 0.999 → ~0.045 from the query). A query in the FRONT
    # bin must use F (0.316), NOT the globally-closer cross-bin L (0.045).
    q = _basis(0)
    f = _cos_vec(0.95, 1)
    ell = _cos_vec(0.999, 2)

    ident = _Identity(first_index=0)
    ident.add(_obs("f.jpg", f, FRONT))
    ident.add(_obs("l.jpg", ell, LEFT))

    d = ident.distance(_obs("q.jpg", q, FRONT))

    same_bin = float(np.linalg.norm(q - f))
    cross_bin = float(np.linalg.norm(q - ell))
    assert abs(d - same_bin) < 1e-5
    assert d > cross_bin  # confirms it did not take the closer cross-bin


def test_empty_input_returns_no_people():
    assert cluster_observations([], match_threshold=1.10) == []


def test_group_photo_links_into_every_person():
    # One photo contains both A and B → it must appear in both people's paths.
    a = _basis(0)
    b = _basis(1)
    people = cluster_observations(
        [
            _obs("group.jpg", a, FRONT),
            _obs("group.jpg", b, RIGHT),
        ],
        match_threshold=1.10,
    )
    assert len(people) == 2
    for p in people:
        assert Path("group.jpg") in p.photo_paths
