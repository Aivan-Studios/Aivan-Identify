"""Sort-folder linking: hardlink (default) vs symlink, idempotency, collisions,
and the cross-filesystem fail-loud guard."""
import errno
import os
from pathlib import Path

import pytest

from modules import sorter
from modules.profiler import Person


def _photo(dirpath: Path, name: str, body: bytes = b"x") -> Path:
    p = dirpath / name
    p.write_bytes(body)
    return p


def test_hardlink_creates_real_file_same_inode(tmp_path):
    src = _photo(tmp_path, "a.jpg")
    person = Person("person_001", [src], 1)
    n = sorter.link_people([person], tmp_path / "sort", link_mode="hardlink")
    assert n == 1
    link = tmp_path / "sort" / "person_001" / "a.jpg"
    assert link.exists() and not link.is_symlink()
    assert link.samefile(src)  # same inode → a true hardlink


def test_symlink_mode_points_at_source(tmp_path):
    src = _photo(tmp_path, "a.jpg")
    person = Person("person_001", [src], 1)
    sorter.link_people([person], tmp_path / "sort", link_mode="symlink")
    link = tmp_path / "sort" / "person_001" / "a.jpg"
    assert link.is_symlink() and link.resolve() == src.resolve()


def test_idempotent_rerun_creates_no_duplicates(tmp_path):
    src = _photo(tmp_path, "a.jpg")
    person = Person("person_001", [src], 1)
    sort = tmp_path / "sort"
    assert sorter.link_people([person], sort, link_mode="hardlink") == 1
    assert sorter.link_people([person], sort, link_mode="hardlink") == 0  # no dup
    assert list((sort / "person_001").iterdir()) == [sort / "person_001" / "a.jpg"]


def test_name_collision_from_different_source_disambiguates(tmp_path):
    # Two different photos that share a basename must not clobber each other.
    d1 = tmp_path / "d1"
    d1.mkdir()
    d2 = tmp_path / "d2"
    d2.mkdir()
    a1 = _photo(d1, "a.jpg", b"one")
    a2 = _photo(d2, "a.jpg", b"two")
    person = Person("person_001", [a1, a2], 2)
    sorter.link_people([person], tmp_path / "sort", link_mode="hardlink")
    dest = tmp_path / "sort" / "person_001"
    names = sorted(p.name for p in dest.iterdir())
    assert names == ["a.jpg", "a__1.jpg"]


def test_unsorted_links(tmp_path):
    faceless = [_photo(tmp_path, "f1.jpg"), _photo(tmp_path, "f2.jpg")]
    n = sorter.link_unsorted(faceless, tmp_path / "sort", link_mode="hardlink")
    assert n == 2
    assert (tmp_path / "sort" / sorter.UNSORTED_DIRNAME / "f1.jpg").exists()


def test_hardlink_cross_filesystem_fails_loud(tmp_path, monkeypatch):
    src = _photo(tmp_path, "a.jpg")
    person = Person("person_001", [src], 1)

    def _fake_link(a, b):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", _fake_link)
    with pytest.raises(ValueError, match="same filesystem"):
        sorter.link_people([person], tmp_path / "sort", link_mode="hardlink")
