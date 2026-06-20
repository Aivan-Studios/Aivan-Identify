"""Identity-profile emit: byte-parity with the ADP golden fixture, builder
correctness, and write-time validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from modules.identity_profile import (
    PersonProfile,
    _format_pose_key,
    build_person_profiles,
    write_profiles,
)
from modules.profiler import FaceObservation, Person, cluster_observations

_DIM = 512
FRONT = ("front view", "pitch_neutral")
LEFT = ("left profile", "pitch_neutral")
RIGHT = ("right profile", "pitch_neutral")

_FIXTURE = Path(__file__).parent / "fixtures" / "identity_profile_v1.json"
_FIXTURE_MD5 = "1bb7a2ce74a0e230f995ab19d4429505"


def _basis(i: int) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _obs(name: str, emb: np.ndarray, pose_bin) -> FaceObservation:
    return FaceObservation(
        photo_path=Path(name), bbox_xyxy=(0, 0, 10, 10),
        embedding=emb, pose_bin=pose_bin,
    )


def test_golden_fixture_byte_parity(tmp_path):
    # Reconstruct the canonical "sarah" profile and assert our serializer
    # reproduces the committed fixture byte-for-byte — this pins our JSON shape
    # to ADP's so the cross-repo round-trip stays valid.
    sarah = PersonProfile(
        name="sarah",
        n_faces=3,
        pose_bin_centroids={FRONT: _basis(0)},
        pose_bin_raw=None,
        source="aivan-identify",
    )
    out = tmp_path / "out.json"
    write_profiles(out, people=[sarah], match_threshold_hint=1.10, include_raw=False)

    assert out.read_bytes() == _FIXTURE.read_bytes()
    assert hashlib.md5(out.read_bytes()).hexdigest() == _FIXTURE_MD5


def test_build_centroid_is_normalized_mean():
    # One person across two pose bins → a unit centroid per bin equal to the
    # normalized mean of that bin's embeddings.
    a0 = _basis(0)
    a1 = (_basis(0) + _basis(1)) / np.sqrt(2.0)  # a second FRONT sample
    left = _basis(2)
    obs = [_obs("p1.jpg", a0, FRONT), _obs("p2.jpg", a1, FRONT),
           _obs("p3.jpg", left, LEFT)]
    person = Person(
        person_id="person_001", photo_paths=[Path("p1.jpg")], n_faces=3,
        member_indices=[0, 1, 2],
    )
    [profile] = build_person_profiles(
        [person], obs, names={"person_001": "sarah"},
    )
    assert set(profile.pose_bin_centroids) == {FRONT, LEFT}
    expected_front = (a0 + a1) / np.linalg.norm(a0 + a1)
    np.testing.assert_allclose(
        profile.pose_bin_centroids[FRONT], expected_front, atol=1e-6,
    )
    for c in profile.pose_bin_centroids.values():
        assert abs(float(np.linalg.norm(c)) - 1.0) < 1e-5


def test_group_photo_faces_split_by_member_indices():
    # Two different people share one photo → member_indices must route each
    # face to its own profile (not blend them).
    a, b = _basis(0), _basis(1)
    people = cluster_observations(
        [_obs("group.jpg", a, FRONT), _obs("group.jpg", b, RIGHT)],
        match_threshold=1.10,
    )
    obs = [_obs("group.jpg", a, FRONT), _obs("group.jpg", b, RIGHT)]
    names = {p.person_id: p.person_id for p in people}
    profiles = build_person_profiles(people, obs, names=names)
    assert len(profiles) == 2
    centroids = [next(iter(p.pose_bin_centroids.values())) for p in profiles]
    # one profile ≈ a, the other ≈ b; never a blend of the two
    assert any(np.allclose(c, a, atol=1e-6) for c in centroids)
    assert any(np.allclose(c, b, atol=1e-6) for c in centroids)


def test_include_raw_round_trips(tmp_path):
    a0, a1 = _basis(0), _basis(3)
    obs = [_obs("p1.jpg", a0, FRONT), _obs("p2.jpg", a1, FRONT)]
    person = Person("person_001", [Path("p1.jpg")], 2, member_indices=[0, 1])
    profiles = build_person_profiles(
        [person], obs, names={"person_001": "x"}, include_raw=True,
    )
    out = tmp_path / "raw.json"
    write_profiles(out, people=profiles, include_raw=True)
    data = json.loads(out.read_text())
    bin_entry = data["people"][0]["pose_bins"]["front view|pitch_neutral"]
    assert bin_entry["n"] == 2
    assert len(bin_entry["embeddings"]) == 2


def test_format_pose_key_rejects_separator():
    with pytest.raises(ValueError):
        _format_pose_key(("front|view", "pitch_neutral"))


def test_write_rejects_empty_pose_bins(tmp_path):
    empty = PersonProfile(name="x", n_faces=0, pose_bin_centroids={})
    with pytest.raises(ValueError):
        write_profiles(tmp_path / "e.json", people=[empty])


def test_write_rejects_empty_roster(tmp_path):
    with pytest.raises(ValueError):
        write_profiles(tmp_path / "e.json", people=[])


def test_names_filter_selects_subset():
    # Only person_ids present in `names` are emitted (single-name policy).
    a, b = _basis(0), _basis(1)
    people = cluster_observations(
        [_obs("a.jpg", a, FRONT), _obs("b.jpg", b, FRONT)], match_threshold=1.10,
    )
    obs = [_obs("a.jpg", a, FRONT), _obs("b.jpg", b, FRONT)]
    profiles = build_person_profiles(
        people, obs, names={people[0].person_id: "only"},
    )
    assert [p.name for p in profiles] == ["only"]
