"""Walk a target folder for image files to identify."""
from __future__ import annotations

from pathlib import Path
from typing import List

# Extensions OpenCV's imread decodes that we treat as photos. Lowercased; the
# scan matches case-insensitively.
IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)


def scan_images(target_dir: Path) -> List[Path]:
    """Return a sorted list of image files under `target_dir` (recursive).

    Sorted for deterministic ordering — the greedy clustering in profiler.py is
    order-dependent, so a stable scan keeps runs reproducible.

    Raising:
        NotADirectoryError: target_dir does not exist or is not a directory
            (fail loud — an empty result from a typo'd path is a §0 P2 hazard).
    """
    if not target_dir.is_dir():
        raise NotADirectoryError(
            f"scan_images: target is not a directory: {target_dir}"
        )
    images = [
        p
        for p in target_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images)
