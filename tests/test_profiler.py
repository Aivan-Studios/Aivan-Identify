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
