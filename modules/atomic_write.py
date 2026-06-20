"""Atomic file write — temp file in same dir + os.replace.

Either the rename succeeds and the consumer sees the full payload, or it does
not and the destination path is unchanged; there is never a half-written file.
Failures raise (the leftover temp file is unlinked first).

Parallel-defined with Aivan-Dataset-Prepper's `modules/atomic_write.py`: the
identity-profile contract requires both repos to serialize byte-for-byte
identically, so `write_json_atomic` here mirrors its JSON shape exactly
(`json.dump(..., ensure_ascii=False, indent=2)` + a trailing newline). The
golden fixture round-tripped by both repos guards that parity.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import IO, Any, Callable, Mapping


def write_atomic(
    out_path: Path,
    write_fn: Callable[[IO[str]], None],
    *,
    tmp_prefix: str = ".tmp_",
) -> None:
    """Write to `out_path` atomically via a temp file (same dir) + os.replace.

    `write_fn` is invoked with an open utf-8 text handle. On any failure
    (write_fn raise, fdopen raise, rename raise) the leftover temp file is
    unlinked and the exception propagates unchanged.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_str = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=tmp_prefix, suffix=".tmp",
    )
    tmp_path = Path(tmp_str)
    replaced = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            write_fn(f)
        os.replace(str(tmp_path), str(out_path))
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()


def write_json_atomic(
    out_path: Path,
    payload: Mapping[str, Any],
    *,
    tmp_prefix: str = ".tmp_",
) -> None:
    """Write `payload` atomically as indented UTF-8 JSON (insertion-order keys,
    trailing newline) — the exact shape the identity-profile contract pins."""

    def _dump_json(f: IO[str]) -> None:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    write_atomic(out_path, _dump_json, tmp_prefix=tmp_prefix)
