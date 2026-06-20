"""Pose-bin identity profiles and clustering.

Each person profile is a set of **pose-bin identity embeddings**: one
representative L2-normalized vector per head-pose bin (the running mean
direction of every embedding observed for that person in that bin). Faces are
clustered into people by a single tunable L2-distance threshold over
L2-normalized embeddings.

Matching compares **like-pose to like-pose** when possible: if a candidate
identity already has a centroid in the face's own pose bin, distance is measured
against that same-bin centroid (most reliable — ArcFace embeddings drift with
pose). Only when the identity has no centroid in that bin do we fall back to the
nearest centroid across its other bins (cross-pose), where the threshold's
tolerance does the work.

Clustering runs in two passes. **Pass 1** is greedy and order-dependent: each
face joins the nearest existing identity within threshold, else seeds a new one.
Greedy alone fragments a single person across poses — when a face arrives in a
pose bin the right identity has not populated yet, the only available comparison
is the cross-pose fallback, whose larger drift can exceed the threshold and spawn
a spurious parallel identity that then self-reinforces (every later same-pose
frame joins the fragment cheaply). **Pass 2** repairs this with an agglomerative
merge: any two identities whose profiles are within threshold are merged, using
**same-bin** comparison over the pose bins they share (cross-pose min only when
they share none). By merge time both identities carry rich multi-bin profiles, so
two fragments of one person compare like-pose and collapse, while genuinely
different people — well separated even at their nearest shared pose — stay apart.

Both passes enforce a **co-occurrence veto**: a face never joins (and two
identities never merge into) a cluster that already holds a face from the same
photo. Two faces in one frame are necessarily different people, so this is a hard
constraint, not a heuristic — it is what stops a crowd of low-quality background
faces from chaining into a single junk identity during the merge pass.

scan.py sorts inputs so runs are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PoseBin = Tuple[str, str]  # (yaw_label, pitch_label)


@dataclass
class FaceObservation:
    """One detected face: its source photo, bbox, L2-normalized embedding, and
    head-pose bin."""
    photo_path: Path
    bbox_xyxy: Tuple[int, int, int, int]
    embedding: np.ndarray  # (512,) float32, unit norm
    pose_bin: PoseBin


@dataclass
class Person:
    """A clustered identity: a stable id, the (sorted, de-duplicated) photos the
    person appears in, and the indices (into the clustered observation list) of
    the faces assigned to them — the latter lets a caller recover this person's
    embeddings (e.g. to emit an identity profile)."""
    person_id: str
    photo_paths: List[Path]
    n_faces: int
    member_indices: List[int] = field(default_factory=list)


class _Identity:
    """Mutable accumulator used during clustering. Holds a running SUM of unit
    embeddings per pose bin; the bin centroid is that sum re-normalized (the
    mean direction)."""

    def __init__(self, first_index: int) -> None:
        self.first_index = first_index  # tie-break for stable naming
        self._bin_sum: Dict[PoseBin, np.ndarray] = {}
        self._photo_paths: List[Path] = []  # insertion-ordered, de-duplicated
        self._photo_seen: set[Path] = set()
        self.member_indices: List[int] = []  # indices into the observation list
        self.n_faces = 0

    def add(self, obs: FaceObservation, index: int | None = None) -> None:
        prev = self._bin_sum.get(obs.pose_bin)
        self._bin_sum[obs.pose_bin] = (
            obs.embedding.copy() if prev is None else prev + obs.embedding
        )
        self.n_faces += 1
        if index is not None:
            self.member_indices.append(index)
        if obs.photo_path not in self._photo_seen:
            self._photo_seen.add(obs.photo_path)
            self._photo_paths.append(obs.photo_path)

    def has_photo(self, photo_path: Path) -> bool:
        """Whether this identity already holds a face from `photo_path`."""
        return photo_path in self._photo_seen

    def co_occurs_with(self, other: "_Identity") -> bool:
        """Whether the two identities both appear in some common photo. Two faces
        in one frame are necessarily different people, so a True here means they
        must not be the same identity (the co-occurrence veto)."""
        return not self._photo_seen.isdisjoint(other._photo_seen)

    def _centroid(self, vec_sum: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec_sum))
        # A bin sum of unit vectors is non-zero unless they perfectly cancel,
        # which face embeddings of one person never do; guard anyway.
        if norm < 1e-12:
            return vec_sum
        return (vec_sum / norm).astype(np.float32, copy=False)

    def pose_bin_centroids(self) -> Dict[PoseBin, np.ndarray]:
        """This identity's profile: the L2-normalized mean-direction vector per
        occupied pose bin. The pose-bin identity embeddings an emitted profile
        carries (and what `distance` compares against)."""
        return {pb: self._centroid(s) for pb, s in self._bin_sum.items()}

    def distance(self, obs: FaceObservation) -> float:
        """L2 distance from this face to the identity. Same-bin centroid when
        available (like-pose); otherwise the nearest centroid across all bins."""
        same_bin = self._bin_sum.get(obs.pose_bin)
        if same_bin is not None:
            return float(np.linalg.norm(obs.embedding - self._centroid(same_bin)))
        return min(
            float(np.linalg.norm(obs.embedding - self._centroid(s)))
            for s in self._bin_sum.values()
        )

    def merge_distance(self, other: "_Identity") -> float:
        """L2 distance between two identities for the agglomerative pass.

        Mirrors `distance`'s like-pose preference: when the two share pose bins,
        it is the min over those shared bins of their same-bin centroid distance
        (the most reliable signal). Only when they share no pose bin does it fall
        back to the cross-pose min over every centroid pair.
        """
        shared = self._bin_sum.keys() & other._bin_sum.keys()
        if shared:
            return min(
                float(np.linalg.norm(
                    self._centroid(self._bin_sum[pb])
                    - other._centroid(other._bin_sum[pb])
                ))
                for pb in shared
            )
        return min(
            float(np.linalg.norm(self._centroid(a) - other._centroid(b)))
            for a in self._bin_sum.values()
            for b in other._bin_sum.values()
        )

    def absorb(self, other: "_Identity") -> None:
        """Fold `other`'s observations into this identity. Per-bin sums add
        directly (each is a sum of unit vectors, so the combined sum's direction
        is the combined mean); photos de-duplicate; the earliest first_index
        wins to keep naming tie-breaks stable."""
        for pose_bin, vec_sum in other._bin_sum.items():
            prev = self._bin_sum.get(pose_bin)
            self._bin_sum[pose_bin] = (
                vec_sum.copy() if prev is None else prev + vec_sum
            )
        self.n_faces += other.n_faces
        self.member_indices.extend(other.member_indices)
        for path in other._photo_paths:
            if path not in self._photo_seen:
                self._photo_seen.add(path)
                self._photo_paths.append(path)
        self.first_index = min(self.first_index, other.first_index)

    @property
    def photo_paths(self) -> List[Path]:
        return self._photo_paths


def _merge_identities(
    identities: List[_Identity], match_threshold: float,
) -> List[_Identity]:
    """Agglomeratively merge identities whose profiles are within threshold.

    Repeatedly finds the closest pair by `merge_distance` and folds one into the
    other while that distance is within `match_threshold`; stops at the first
    round with no in-threshold pair. Pairs that co-occur in any photo are vetoed
    (two faces in one frame are different people) — this is what stops a crowd of
    background extras from chaining into one junk identity. O(n^3) worst case, but
    n is the cluster count (tens), not the face count. Mutates and returns a
    reduced list.
    """
    merged = list(identities)
    while len(merged) > 1:
        best_pair: Tuple[int, int] | None = None
        best_dist = float("inf")
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if merged[i].co_occurs_with(merged[j]):
                    continue
                d = merged[i].merge_distance(merged[j])
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
        if best_pair is None or best_dist > match_threshold:
            break
        i, j = best_pair
        merged[i].absorb(merged[j])
        del merged[j]
    return merged


def cluster_observations(
    observations: List[FaceObservation], match_threshold: float,
) -> List[Person]:
    """Cluster face observations into people (greedy pass + agglomerative merge).

    Pass 1 (greedy): for each face, find the nearest existing identity; if that
    distance is within `match_threshold`, join it, else start a new identity.
    Pass 2 (merge): agglomeratively fold together identities whose profiles are
    within `match_threshold` (same-bin comparison over shared poses), repairing
    the pose-driven fragments greedy alone leaves behind. Both passes apply the
    co-occurrence veto (faces sharing a photo are different people). Identities
    are then named `person_NNN` by descending photo count (most-photographed
    first; first-seen order breaks ties), zero-padded to at least 3 digits.

    Returns an empty list when there are no observations.

    Raising:
        ValueError: match_threshold is not positive.
    """
    if not (match_threshold > 0.0):
        raise ValueError(
            f"cluster_observations: match_threshold must be > 0 "
            f"(got {match_threshold!r})"
        )

    identities: List[_Identity] = []
    for idx, obs in enumerate(observations):
        best: _Identity | None = None
        best_dist = float("inf")
        for ident in identities:
            # Co-occurrence veto: an identity already holding a face from this
            # photo is, by definition, a different person (two faces, one frame).
            if ident.has_photo(obs.photo_path):
                continue
            d = ident.distance(obs)
            if d < best_dist:
                best_dist = d
                best = ident
        if best is not None and best_dist <= match_threshold:
            best.add(obs, idx)
        else:
            fresh = _Identity(first_index=len(identities))
            fresh.add(obs, idx)
            identities.append(fresh)

    identities = _merge_identities(identities, match_threshold)

    # Name by descending photo count, then first-seen order for stability.
    ordered = sorted(
        identities, key=lambda i: (-len(i.photo_paths), i.first_index)
    )
    width = max(3, len(str(len(ordered))))
    people: List[Person] = []
    for rank, ident in enumerate(ordered, start=1):
        people.append(
            Person(
                person_id=f"person_{rank:0{width}d}",
                photo_paths=sorted(ident.photo_paths),
                n_faces=ident.n_faces,
                member_indices=list(ident.member_indices),
            )
        )
    return people
