"""Head pose estimation for face crops via 6DRepNet (sixdrepnet package).

Behavior:
  - Optional 90°-step rotation of (image, bbox) so the pose model sees an
    upright frame. Convention: +90 = CW, -90 (≡ 270) = CCW.
  - Bbox-centered SQUARE crop with padding (clamped to image bounds):
        side = max(bw, bh) * (1 + 2 * pad_frac)
  - Final model input is resized to 224×224.
  - Returns continuous yaw/pitch/roll (degrees) plus coarse view labels via
    fixed bins (yaw → 9 buckets, pitch → 7 buckets). The (yaw_label, pitch_label)
    pair is Aivan-Identify's pose bin for per-pose identity embeddings.

PORT from Aivan-Dataset-Prepper/modules/face/pose_estimate.py. (The formal §1
disposition table belongs in the landing commit body; this is the convenience
summary.)

Port-time disposition (§1 no-mechanical-port):
  - _YAW_BINS / _PITCH_BINS vocabulary — VERIFIED-AND-KEPT. The bin vocabulary
    is the SoT for pose binning; copied verbatim. §0 P1 drift is covered by
    tests/test_drift.py (gated on AIVAN_DP_REPO).
  - predict_head_pose + crop/orientation helpers — VERIFIED-AND-KEPT. Core
    behavior; math unchanged.
  - make_head_pose_model() ModelHub-factory framing — APPLIED. Kept as a plain
    factory the runner calls once at startup; Identify has no ModelHub, so the
    registration docstring is rewritten, not the body.
  - pose_caption_tokens / _pitch_caption_phrase — REJECTED. Caption rendering is
    out-of-scope port residue; sorting consumes the bucket LABELS, not caption
    tokens (§1).
  - bare except / silent fallbacks — VERIFIED-AND-KEPT. The ADP source already
    has none on this path; predict propagates errors.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2

_INPUT_SIZE = 224  # SixDRepNet's ImageNet-style input

# Coarse yaw bins (view labels). Edge values are inclusive — _label_from_bins
# uses lo <= v <= hi. Adjacent bins overlap by epsilon to keep continuity.
_YAW_BINS: List[Tuple[float, float, str]] = [
    (-180.0, -70.0, "left profile"),
    (-69.9999, -45.0, "left three-quarter view"),
    (-44.9999, -26.0, "left half-profile"),
    (-25.9999, -15.0, "left quarter view"),
    (-14.9999, 14.9999, "front view"),
    (15.0, 25.9999, "right quarter view"),
    (26.0, 44.9999, "right half-profile"),
    (45.0, 69.9999, "right three-quarter view"),
    (70.0, 180.0, "right profile"),
]

# Coarse pitch bins. Down is negative, Up is positive.
_PITCH_BINS: List[Tuple[float, float, str]] = [
    (-180.0, -30.0, "pitch_down_high"),
    (-30.0, -15.0, "pitch_down_mid"),
    (-15.0, -7.5, "pitch_down_low"),
    (-7.5, 7.5, "pitch_neutral"),
    (7.5, 15.0, "pitch_up_low"),
    (15.0, 30.0, "pitch_up_mid"),
    (30.0, 180.0, "pitch_up_high"),
]

YAW_UNKNOWN = "yaw_unknown"
PITCH_UNKNOWN = "pitch_unknown"


# ---------------------------------------------------------------------------
# Model loader (plain factory; the runner calls it once at startup)
# ---------------------------------------------------------------------------


def make_head_pose_model() -> Any:
    """Build a fresh SixDRepNet detector instance.

    The runner calls this once at startup (eager load, fail-fast). SixDRepNet's
    ctor downloads / loads the 6DRepNet checkpoint, so a missing model file or
    unreachable upstream URL fails the run before any photo is processed.

    Raising:
        ImportError: sixdrepnet not installed (deps missing).
    """
    from sixdrepnet import SixDRepNet  # noqa: PLC0415 (lazy by design)

    return SixDRepNet()


# ---------------------------------------------------------------------------
# Pure-math helpers
# ---------------------------------------------------------------------------


def _resize_square_bgr(img_bgr: Any) -> Any:
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > _INPUT_SIZE else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (_INPUT_SIZE, _INPUT_SIZE), interpolation=interp)


def _square_crop_around_bbox(
    img_bgr: Any,
    bbox_xyxy: Tuple[int, int, int, int],
    pad_frac: float,
) -> Optional[Any]:
    """Bbox-centered SQUARE crop with padding, clamped to image bounds.

        side = max(bw, bh) * (1 + 2 * pad_frac)

    Returns None when the bbox is degenerate (zero/negative area or clamping
    leaves nothing inside the image).
    """
    x0, y0, x1, y1 = (int(v) for v in bbox_xyxy)
    h, w = img_bgr.shape[:2]
    bw, bh = (x1 - x0), (y1 - y0)
    if bw <= 0 or bh <= 0:
        return None

    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    s = max(bw, bh) * (1.0 + pad_frac * 2.0)

    x0p = int(max(0, round(cx - s * 0.5)))
    y0p = int(max(0, round(cy - s * 0.5)))
    x1p = int(min(w, round(cx + s * 0.5)))
    y1p = int(min(h, round(cy + s * 0.5)))

    if x1p <= x0p or y1p <= y0p:
        return None
    return img_bgr[y0p:y1p, x0p:x1p]


def _rot_bbox_ccw90(
    b: Optional[Tuple[int, int, int, int]], w: int, h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """CCW90: (x', y') = (y, W - x). Maps a bbox in original coords into the
    CCW-rotated image's coords (w/h are the original image dims)."""
    if b is None:
        return None
    x0, y0, x1, y1 = (int(v) for v in b)
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts2 = [(y, w - x) for (x, y) in pts]
    xs = [p[0] for p in pts2]
    ys = [p[1] for p in pts2]
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _rot_bbox_cw90(
    b: Optional[Tuple[int, int, int, int]], w: int, h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """CW90: (x', y') = (H - y, x)."""
    if b is None:
        return None
    x0, y0, x1, y1 = (int(v) for v in b)
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts2 = [(h - y, x) for (x, y) in pts]
    xs = [p[0] for p in pts2]
    ys = [p[1] for p in pts2]
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _rot_bbox_180(
    b: Optional[Tuple[int, int, int, int]], w: int, h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """180: (x', y') = (W - x, H - y)."""
    if b is None:
        return None
    x0, y0, x1, y1 = (int(v) for v in b)
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts2 = [(w - x, h - y) for (x, y) in pts]
    xs = [p[0] for p in pts2]
    ys = [p[1] for p in pts2]
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _apply_orientation(
    img_bgr: Any,
    bbox_xyxy: Optional[Tuple[int, int, int, int]],
    angle_deg: int,
) -> Tuple[Any, Optional[Tuple[int, int, int, int]]]:
    """Rotate (image, bbox) by a 90° step so pose angles are referenced to
    upright. Convention: +90 = CW, -90 (≡ 270) = CCW. angle_deg=0 is the
    no-op fast path."""
    ang = int(round(float(angle_deg))) % 360
    if ang == 0:
        return img_bgr, bbox_xyxy

    h, w = img_bgr.shape[:2]
    if ang == 90:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE), _rot_bbox_cw90(
            bbox_xyxy, w, h,
        )
    if ang == 180:
        return cv2.rotate(img_bgr, cv2.ROTATE_180), _rot_bbox_180(
            bbox_xyxy, w, h,
        )
    if ang == 270:
        return cv2.rotate(
            img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE,
        ), _rot_bbox_ccw90(bbox_xyxy, w, h)

    # Non-90° steps aren't supported here. Fail loud — caller passed an angle
    # that wasn't snapped to a canonical step (caller's bug).
    raise ValueError(
        "_apply_orientation: angle_deg must be a 90° step "
        f"(0/90/180/270 mod 360); got {angle_deg!r} → {ang}"
    )


def _label_from_bins(
    value_deg: float,
    bins: List[Tuple[float, float, str]],
    unknown: str,
) -> str:
    v = float(value_deg)
    for lo, hi, label in bins:
        if lo <= v <= hi:
            return label
    return unknown


# ---------------------------------------------------------------------------
# Public predict
# ---------------------------------------------------------------------------


def predict_head_pose(
    model: Any,
    img_bgr: Any,
    *,
    bbox_xyxy: Tuple[int, int, int, int],
    pad_frac: float,
    angle_deg: int = 0,
) -> Dict[str, Any]:
    """Estimate head pose from a BGR image with a known face bbox.

    The bbox must be in `img_bgr`'s coordinate frame. `pad_frac` is the fraction
    by which the bbox-centered square is expanded before resize-to-224×224; the
    default Identify value is 0.4, tuned for 6DRepNet's head-and-shoulders
    framing (matches ADP's FACE_POSE_PAD_FRAC_ROI).

    Returns:
        {
          "yaw":          float (degrees),
          "pitch":        float (degrees),
          "roll":         float (degrees),
          "yaw_label":    str  (one of _YAW_BINS labels or "yaw_unknown"),
          "pitch_label":  str  (one of _PITCH_BINS labels or "pitch_unknown"),
        }

    Raising:
        ValueError: bbox_xyxy is degenerate after orientation step OR angle_deg
                    isn't a 90° step.
    """
    img_bgr, bbox_xyxy = _apply_orientation(img_bgr, bbox_xyxy, angle_deg)

    sq = _square_crop_around_bbox(img_bgr, bbox_xyxy, pad_frac)
    if sq is None:
        raise ValueError(
            "predict_head_pose: bbox_xyxy is degenerate after orientation "
            f"(post-rotate bbox={bbox_xyxy!r}, image shape="
            f"{tuple(img_bgr.shape[:2])!r}); cannot produce a pose-input crop"
        )

    img_proc = _resize_square_bgr(sq)
    pitch, yaw, roll = model.predict(img_proc)

    yaw_f = float(yaw)
    pitch_f = float(pitch)
    roll_f = float(roll)

    return {
        "yaw": yaw_f,
        "pitch": pitch_f,
        "roll": roll_f,
        "yaw_label": _label_from_bins(yaw_f, _YAW_BINS, YAW_UNKNOWN),
        "pitch_label": _label_from_bins(pitch_f, _PITCH_BINS, PITCH_UNKNOWN),
    }
