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

The clustering is greedy and order-dependent — adequate for the MVP; scan.py
sorts inputs so runs are reproducible. A full distance-matrix agglomeration is a
later option.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    """A clustered identity: a stable id and the (sorted, de-duplicated) photos
    the person appears in."""
    person_id: str
    photo_paths: List[Path]
    n_faces: int


class _Identity:
    """Mutable accumulator used during clustering. Holds a running SUM of unit
    embeddings per pose bin; the bin centroid is that sum re-normalized (the
    mean direction)."""

    def __init__(self, first_index: int) -> None:
        self.first_index = first_index  # tie-break for stable naming
        self._bin_sum: Dict[PoseBin, np.ndarray] = {}
        self._photo_paths: List[Path] = []  # insertion-ordered, de-duplicated
        self._photo_seen: set[Path] = set()
        self.n_faces = 0

    def add(self, obs: FaceObservation) -> None:
        prev = self._bin_sum.get(obs.pose_bin)
        self._bin_sum[obs.pose_bin] = (
            obs.embedding.copy() if prev is None else prev + obs.embedding
        )
        self.n_faces += 1
        if obs.photo_path not in self._photo_seen:
            self._photo_seen.add(obs.photo_path)
            self._photo_paths.append(obs.photo_path)

    def _centroid(self, vec_sum: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec_sum))
        # A bin sum of unit vectors is non-zero unless they perfectly cancel,
        # which face embeddings of one person never do; guard anyway.
        if norm < 1e-12:
            return vec_sum
        return (vec_sum / norm).astype(np.float32, copy=False)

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

    @property
    def photo_paths(self) -> List[Path]:
        return self._photo_paths


def cluster_observations(
    observations: List[FaceObservation], match_threshold: float,
) -> List[Person]:
    """Greedily cluster face observations into people.

    For each face, find the nearest existing identity; if that distance is
    within `match_threshold`, join it, else start a new identity. Identities are
    then named `person_NNN` by descending photo count (most-photographed first;
    first-seen order breaks ties), zero-padded to at least 3 digits.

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
    for obs in observations:
        best: _Identity | None = None
        best_dist = float("inf")
        for ident in identities:
            d = ident.distance(obs)
            if d < best_dist:
                best_dist = d
                best = ident
        if best is not None and best_dist <= match_threshold:
            best.add(obs)
        else:
            fresh = _Identity(first_index=len(identities))
            fresh.add(obs)
            identities.append(fresh)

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
            )
        )
    return people
