"""Face identity (ArcFace) embeddings via InsightFace antelopev2.

One `FaceAnalysis` app does detection AND recognition: `app.get(img)` returns
every face with a bbox and an L2-normalized 512-d identity vector. InsightFace
aligns each face to ArcFace's canonical 112×112 internally (5-point landmarks)
before embedding, so embedding quality comes from that internal alignment — no
external face-canonization crop is needed; we run on the original photo pixels.

PORT from Aivan-Dataset-Prepper/modules/face/id_embed.py. (The formal §1
disposition table belongs in the landing commit body; this is the convenience
summary.)

Port-time disposition (§1 no-mechanical-port):
  - make_face_id_embedder() — VERIFIED-AND-KEPT. antelopev2 + CUDA-provider pin
    + no-silent-CPU-fallback RuntimeError are the embedder SoT; body unchanged.
  - embed_bgr (largest-face-only) — APPLIED. Generalized to detect_and_embed_all:
    a multi-person photo needs every face's (bbox, embedding), not just the
    biggest. Per-face L2-renormalize + finite-norm guard kept.
  - ModelHub import + ensure_face_id_registered — REJECTED. Identify has no
    ModelHub; the factory is called once by the runner. Dropping the import
    keeps this module dependency-clean.
  - save_id_sidecar + modules.prune.sidecar import — REJECTED. Embeddings stay
    in memory for the clustering pass; no .id.npy sidecars are written, so the
    sidecar path is out of scope.
  - bare except / silent CPU fallback — VERIFIED-AND-KEPT. No bare excepts on
    this path; the CUDA-provider check raises (no 50x-slower CPU run posing as
    success — §0 P2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np


FACE_ID_MODEL_NAME = "antelopev2"
_DEFAULT_DET_SIZE: Tuple[int, int] = (640, 640)
_CUDA_PROVIDER = "CUDAExecutionProvider"


@dataclass
class FaceIdEmbedder:
    """A loaded InsightFace FaceAnalysis app pinned to one model pack.

    Constructed by `make_face_id_embedder()`; the runner builds it once at
    startup and passes it into `detect_and_embed_all()` per photo.
    """
    app: Any
    model_name: str
    det_size: Tuple[int, int]


def make_face_id_embedder() -> FaceIdEmbedder:
    """Load InsightFace antelopev2 (detection + recognition), pinned to the
    CUDA provider.

    Failures propagate (no swallow): a missing insightface dependency raises
    ImportError; an unavailable CUDA provider raises RuntimeError — both
    surfaced at startup BEFORE any photo is processed. There is no silent CPU
    fallback (a 50x-slower CPU run masquerading as success is its own §0 P2
    violation).
    """
    import onnxruntime as ort  # noqa: PLC0415 (lazy — heavy dep)
    from insightface.app import FaceAnalysis  # noqa: PLC0415

    available = ort.get_available_providers()
    if _CUDA_PROVIDER not in available:
        raise RuntimeError(
            f"face_id: {_CUDA_PROVIDER} not available from onnxruntime "
            f"(have {available!r}). Install onnxruntime-gpu matching the "
            "operator's CUDA/cuDNN, or this run would silently fall back to CPU."
        )

    app = FaceAnalysis(
        name=FACE_ID_MODEL_NAME,
        allowed_modules=("detection", "recognition"),
        providers=[_CUDA_PROVIDER],
    )
    app.prepare(ctx_id=0, det_size=_DEFAULT_DET_SIZE)

    return FaceIdEmbedder(
        app=app,
        model_name=FACE_ID_MODEL_NAME,
        det_size=_DEFAULT_DET_SIZE,
    )


@dataclass
class FaceEmbedding:
    """One detected face in a photo: its bbox (image coords) and L2-normalized
    512-d ArcFace identity vector (float32, finite, unit norm)."""
    bbox_xyxy: Tuple[int, int, int, int]
    embedding: np.ndarray


def _normalize(emb: Any) -> Optional[np.ndarray]:
    """Defensive L2-normalize to a finite unit float32 vector, or None when the
    norm is degenerate (zero / non-finite)."""
    arr = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    return (arr / norm).astype(np.float32, copy=False)


def detect_and_embed_all(
    embedder: FaceIdEmbedder, img_bgr: np.ndarray,
) -> List[FaceEmbedding]:
    """Detect every face in a BGR photo and return each one's bbox + identity
    vector.

    Args:
        embedder: from make_face_id_embedder().
        img_bgr: non-empty HxWx3 uint8 BGR image (the original photo).

    Returns:
        A list of FaceEmbedding, one per recognized face (empty list when the
        photo has no detectable face — a legitimate outcome the caller routes
        to _unsorted, NOT an error). Each embedding is L2-normalized and never
        carries NaN/inf.

    Raising:
        ValueError on degenerate input (None / empty / wrong rank).
        Underlying InsightFace errors propagate unchanged.
    """
    if img_bgr is None:
        raise ValueError("detect_and_embed_all: img_bgr is None")
    if not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        raise ValueError(
            "detect_and_embed_all: img_bgr must be a non-empty ndarray "
            f"(got type={type(img_bgr).__name__}, "
            f"size={getattr(img_bgr, 'size', 'n/a')})",
        )
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(
            "detect_and_embed_all: img_bgr must be HxWx3 BGR "
            f"(got {img_bgr.shape!r})",
        )

    faces = embedder.app.get(img_bgr)
    out: List[FaceEmbedding] = []
    for f in faces:
        emb = getattr(f, "normed_embedding", None)
        if emb is None:
            emb = getattr(f, "embedding", None)
        if emb is None:
            continue
        vec = _normalize(emb)
        if vec is None:
            continue
        x0, y0, x1, y1 = (int(round(float(v))) for v in f.bbox)
        out.append(FaceEmbedding(bbox_xyxy=(x0, y0, x1, y1), embedding=vec))
    return out
