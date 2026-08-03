"""Draw per-person bounding-box overlays into the sort folders (--draw-bbox).

Instead of linking the original photo into each matched person's folder, write an
annotated COPY with that person's face boxed and labeled with the `person_id`.
The box is person-specific: a group photo yields a different annotated copy in
each member's folder, so the output shows exactly which face is whom.

This re-reads each source image at draw time (the decoded pixels from the
detection pass are long gone by sort time) — opt-in, since it is slower and
writes full-size copies rather than cheap links.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from modules.profiler import FaceObservation, Person

_BOX_COLOR = (0, 255, 0)  # BGR green
_TEXT_COLOR = (0, 0, 0)  # black on the green label background
_JPEG_QUALITY = 95


def _box_thickness(long_side: int) -> int:
    """Line thickness scaled to image size (~0.18% of the long side, min 2)."""
    return max(2, round(0.0018 * long_side))


def _dest_name(dest_dir: Path, src: Path) -> Path:
    """A non-colliding destination path inside `dest_dir` for `src` (disambiguate
    a shared basename from a different source with a `__N` suffix)."""
    out = dest_dir / src.name
    n = 1
    while out.exists():
        out = dest_dir / f"{src.stem}__{n}{src.suffix}"
        n += 1
    return out


def _annotate(
    img: np.ndarray, bbox: Tuple[int, int, int, int], label: str,
) -> np.ndarray:
    """Draw the bbox + a `label` chip on `img` in place; return it."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    thick = _box_thickness(max(h, w))
    cv2.rectangle(img, (x0, y0), (x1, y1), _BOX_COLOR, thick)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, max(h, w) / 2000.0)
    t_thick = max(1, thick // 2)
    (tw, tht), base = cv2.getTextSize(label, font, scale, t_thick)
    # Prefer the label just above the box; if it would clip the top, put it
    # just inside the box instead.
    top = y0 - tht - base
    if top < 0:
        chip_top, text_base = y0, y0 + tht
    else:
        chip_top, text_base = top, y0 - base
    cv2.rectangle(img, (x0, chip_top), (x0 + tw, chip_top + tht + base),
                  _BOX_COLOR, -1)
    cv2.putText(img, label, (x0, text_base), font, scale, _TEXT_COLOR,
                t_thick, cv2.LINE_AA)
    return img


def draw_people(
    people: Sequence[Person],
    observations: Sequence[FaceObservation],
    sort_dir: Path,
) -> Tuple[int, List[Path]]:
    """Write one annotated copy per (person, member face) into SORT_DIR/<person_id>/.

    Returns (number written, list of source paths that could not be decoded).
    Each person has at most one face per photo (the co-occurrence veto), so this
    is one annotated image per source photo per person.
    """
    written = 0
    failed: List[Path] = []
    for person in people:
        dest = sort_dir / person.person_id
        dest.mkdir(parents=True, exist_ok=True)
        for idx in person.member_indices:
            obs = observations[idx]
            img = cv2.imread(str(obs.photo_path), cv2.IMREAD_COLOR)
            if img is None:
                failed.append(obs.photo_path)
                continue
            _annotate(img, obs.bbox_xyxy, person.person_id)
            out = _dest_name(dest, obs.photo_path)
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
            written += 1
    return written, failed
