"""Reusable per-person identity profiles — the producer side of the
Aivan-Identify ⇄ Aivan-Dataset-Prepper (ADP) contract.

A *profile* captures a known person as a **pose-bin distribution of ArcFace
embeddings**: per occupied head-pose bin, the L2-normalized mean-direction vector
(centroid) the same-pose-preferred matcher needs, plus — optionally — the raw
per-pose embeddings that formed it (for later re-tuning / re-clustering).

**Ownership:** Aivan-Identify owns this schema and is the canonical producer — we
already cluster photo dumps into per-person pose bins and compute these exact
centroids (`modules/profiler.py`). ADP CONSUMES profiles to extract a known
person's clips; it never imports us — its reader is parallel-defined against this
owned schema, and a committed golden fixture
(`tests/fixtures/identity_profile_v1.json`, byte-identical in both repos) guards
behavioral parity. The contract is transitional: when our identity stack is
absorbed into ADP, its reader becomes native.

This module is **write-only** (we emit; ADP validates + reads). The serialization
here mirrors ADP's `modules/identity/profile.py::write_profiles` byte-for-byte —
same key order, same `n = raw count or 1` rule — so the golden fixture round-trips
identically on both sides.

Schema v1 (roster of one-or-more people):
    {
      "schema_version": 1, "embedder": "antelopev2", "embedding_dim": 512,
      "normalization": "l2", "pose_vocab": "adp-9x7", "match_threshold_hint": 1.10,
      "people": [
        { "name": "sarah", "source": "aivan-identify", "n_faces": 42,
          "pose_bins": {
            "front view|pitch_neutral": {
              "centroid": [<512 floats>], "n": 12,
              "embeddings": [[<512 floats>], ...]   # optional raw distribution
            }
          } }
      ]
    }
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from modules.atomic_write import write_json_atomic
from modules.profiler import FaceObservation, Person, PoseBin

SCHEMA_VERSION = 1
EMBEDDER = "antelopev2"
EMBEDDING_DIM = 512
NORMALIZATION = "l2"
POSE_VOCAB = "adp-9x7"
DEFAULT_MATCH_THRESHOLD = 1.10
SOURCE = "aivan-identify"

_POSE_KEY_SEP = "|"


@dataclass
class PersonProfile:
    """One known person's pose-bin embedding profile.

    pose_bin_centroids: per occupied bin, an L2-normalized 512-d unit vector.
    pose_bin_raw:       optional per-bin raw embedding distribution (N×512).
    """
    name: str
    n_faces: int
    pose_bin_centroids: Dict[PoseBin, np.ndarray]
    pose_bin_raw: Optional[Dict[PoseBin, np.ndarray]] = None
    source: str = SOURCE


def _format_pose_key(pose_bin: PoseBin) -> str:
    yaw, pitch = pose_bin
    if _POSE_KEY_SEP in yaw or _POSE_KEY_SEP in pitch:
        raise ValueError(
            f"identity profile: pose label contains the reserved separator "
            f"{_POSE_KEY_SEP!r}: {pose_bin!r}"
        )
    return f"{yaw}{_POSE_KEY_SEP}{pitch}"


def _unit(vec: np.ndarray, *, where: str) -> np.ndarray:
    """Validate + L2-normalize a centroid (reject wrong dim / non-finite / zero)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"identity profile: {where} has dim {arr.shape[0]}, expected "
            f"{EMBEDDING_DIM}"
        )
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"identity profile: {where} has unusable norm ({norm})")
    return (arr / norm).astype(np.float32, copy=False)


def build_person_profiles(
    people: Sequence[Person],
    observations: Sequence[FaceObservation],
    *,
    names: Mapping[str, str],
    include_raw: bool = False,
) -> List[PersonProfile]:
    """Turn clustered people into `PersonProfile`s, in `people` order.

    Only people whose `person_id` is a key of `names` are emitted (the CLI's
    selection policy lives in that mapping). Each person's faces are recovered
    via `Person.member_indices` into `observations`, grouped by pose bin: the
    centroid is the L2-normalized mean direction of that bin's embeddings, and —
    when `include_raw` — the raw per-bin embeddings are carried too.
    """
    profiles: List[PersonProfile] = []
    for person in people:
        name = names.get(person.person_id)
        if name is None:
            continue
        sums: Dict[PoseBin, np.ndarray] = {}
        raw: Dict[PoseBin, List[np.ndarray]] = {}
        for i in person.member_indices:
            obs = observations[i]
            emb = obs.embedding.astype(np.float32, copy=False)
            prev = sums.get(obs.pose_bin)
            sums[obs.pose_bin] = emb.copy() if prev is None else prev + emb
            if include_raw:
                raw.setdefault(obs.pose_bin, []).append(emb)
        centroids = {
            pb: _unit(s, where=f"{name!r} bin {pb!r} centroid")
            for pb, s in sums.items()
        }
        pose_bin_raw = (
            {pb: np.stack(vs) for pb, vs in raw.items()} if include_raw else None
        )
        profiles.append(
            PersonProfile(
                name=name,
                n_faces=person.n_faces,
                pose_bin_centroids=centroids,
                pose_bin_raw=pose_bin_raw,
                source=SOURCE,
            )
        )
    return profiles


def write_profiles(
    path: Path,
    *,
    people: List[PersonProfile],
    match_threshold_hint: float = DEFAULT_MATCH_THRESHOLD,
    include_raw: bool = False,
) -> None:
    """Atomically write a roster the ADP consumer can load.

    Byte-identical to ADP's `write_profiles`: fixed key order, per-bin
    `n = raw.shape[0] if raw else 1`. Raises ValueError on a person with no pose
    bins (a profile the consumer would reject).
    """
    if not people:
        raise ValueError("write_profiles: roster is empty")
    rows = []
    for p in people:
        if not p.pose_bin_centroids:
            raise ValueError(f"write_profiles: person {p.name!r} has no pose bins")
        pose_bins = {}
        for pose_bin, centroid in p.pose_bin_centroids.items():
            entry = {
                "centroid": _unit(centroid, where=f"{p.name!r} centroid").tolist(),
                "n": int(
                    p.pose_bin_raw[pose_bin].shape[0]
                    if (p.pose_bin_raw and pose_bin in p.pose_bin_raw)
                    else 1
                ),
            }
            if include_raw and p.pose_bin_raw and pose_bin in p.pose_bin_raw:
                entry["embeddings"] = [v.tolist() for v in p.pose_bin_raw[pose_bin]]
            pose_bins[_format_pose_key(pose_bin)] = entry
        rows.append({
            "name": p.name,
            "source": p.source,
            "n_faces": int(p.n_faces),
            "pose_bins": pose_bins,
        })

    payload = {
        "schema_version": SCHEMA_VERSION,
        "embedder": EMBEDDER,
        "embedding_dim": EMBEDDING_DIM,
        "normalization": NORMALIZATION,
        "pose_vocab": POSE_VOCAB,
        "match_threshold_hint": float(match_threshold_hint),
        "people": rows,
    }
    write_json_atomic(Path(path), payload, tmp_prefix=".identity_profile_")
