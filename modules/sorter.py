"""Symlink photos into per-person folders under the sort directory.

Layout (SoT: CLAUDE.md §3):
    SORT_DIR/<person_id>/  -> symlinks to every photo that person appears in
    SORT_DIR/_unsorted/    -> symlinks to photos with no detectable face

A group photo is linked into each matched person's folder (the same source is
referenced from multiple folders). Re-running is idempotent: a link that already
points at the same source is left untouched; a name collision from a different
source is disambiguated with a `__N` suffix rather than overwritten (§0 P2 — we
never clobber an existing file/link silently).
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from modules.profiler import Person

UNSORTED_DIRNAME = "_unsorted"


def _symlink_into(dest_dir: Path, src: Path) -> bool:
    """Create a symlink to `src` inside `dest_dir`. Returns True when a new link
    was created, False when an equivalent link already existed (idempotent)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_abs = src.resolve()

    link = dest_dir / src.name
    n = 1
    while link.is_symlink() or link.exists():
        # `is_symlink()` also catches a broken (dangling) link that exists()
        # would report as absent.
        if link.is_symlink() and link.resolve() == src_abs:
            return False  # already linked this exact source — nothing to do
        link = dest_dir / f"{src.stem}__{n}{src.suffix}"
        n += 1

    link.symlink_to(src_abs)
    return True


def link_people(people: List[Person], sort_dir: Path) -> int:
    """Symlink each person's photos into SORT_DIR/<person_id>/. Returns the
    number of new links created."""
    created = 0
    for person in people:
        dest = sort_dir / person.person_id
        for photo in person.photo_paths:
            if _symlink_into(dest, photo):
                created += 1
    return created


def link_unsorted(photos: List[Path], sort_dir: Path) -> int:
    """Symlink faceless photos into SORT_DIR/_unsorted/. Returns the number of
    new links created."""
    created = 0
    dest = sort_dir / UNSORTED_DIRNAME
    for photo in photos:
        if _symlink_into(dest, photo):
            created += 1
    return created
