"""Link photos into per-person folders under the sort directory.

Layout (SoT: CLAUDE.md §3):
    SORT_DIR/<person_id>/  -> links to every photo that person appears in
    SORT_DIR/_unsorted/    -> links to photos with no detectable face

A group photo is linked into each matched person's folder (the same source is
referenced from multiple folders). Re-running is idempotent: a link that already
references the same source is left untouched; a name collision from a different
source is disambiguated with a `__N` suffix rather than overwritten (§0 P2 — we
never clobber an existing file/link silently).

Two link modes:
  - **hardlink** (default): a second directory entry for the same inode. Windows
    (over `\\\\wsl.localhost`) and its image viewers open these as real files,
    whereas they cannot follow a WSL symlink's Linux target — so hardlinks are the
    workable default for the operator's WSL→Windows workflow. Requires SORT_DIR and
    the photos to live on the same filesystem (fail-loud otherwise).
  - **symlink**: a symbolic link to the absolute source path. Works across
    filesystems, but a Windows viewer cannot resolve the Linux target.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import List

from modules.profiler import Person

UNSORTED_DIRNAME = "_unsorted"

LinkMode = str  # "hardlink" | "symlink"


def _same_source(link: Path, src_abs: Path, link_mode: LinkMode) -> bool:
    """Whether `link` already references `src_abs` in the given mode (idempotency)."""
    try:
        if link_mode == "symlink":
            return link.is_symlink() and link.resolve() == src_abs
        # hardlink: a non-symlink entry sharing the source's inode + device
        return (not link.is_symlink()) and link.samefile(src_abs)
    except OSError:
        return False


def _link_into(dest_dir: Path, src: Path, link_mode: LinkMode) -> bool:
    """Link `src` into `dest_dir` using `link_mode`. Returns True when a new link
    was created, False when an equivalent link already existed (idempotent).

    Raising:
        ValueError: hardlink mode across filesystems (cross-device link).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_abs = src.resolve()

    link = dest_dir / src.name
    n = 1
    while link.is_symlink() or link.exists():
        # `is_symlink()` also catches a broken (dangling) link that exists()
        # would report as absent.
        if _same_source(link, src_abs, link_mode):
            return False  # already linked this exact source — nothing to do
        link = dest_dir / f"{src.stem}__{n}{src.suffix}"
        n += 1

    if link_mode == "symlink":
        link.symlink_to(src_abs)
    else:  # hardlink
        try:
            os.link(src_abs, link)
        except OSError as e:
            if e.errno == errno.EXDEV:
                raise ValueError(
                    f"--link-mode hardlink needs SORT_DIR and the photos on the "
                    f"same filesystem, but {link} and {src_abs} are on different "
                    f"devices. Re-run with --link-mode symlink for a cross-"
                    f"filesystem sort."
                ) from e
            raise
    return True


def link_people(
    people: List[Person], sort_dir: Path, *, link_mode: LinkMode = "hardlink",
) -> int:
    """Link each person's photos into SORT_DIR/<person_id>/. Returns the number
    of new links created."""
    created = 0
    for person in people:
        dest = sort_dir / person.person_id
        for photo in person.photo_paths:
            if _link_into(dest, photo, link_mode):
                created += 1
    return created


def link_unsorted(
    photos: List[Path], sort_dir: Path, *, link_mode: LinkMode = "hardlink",
) -> int:
    """Link faceless photos into SORT_DIR/_unsorted/. Returns the number of new
    links created."""
    created = 0
    dest = sort_dir / UNSORTED_DIRNAME
    for photo in photos:
        if _link_into(dest, photo, link_mode):
            created += 1
    return created
