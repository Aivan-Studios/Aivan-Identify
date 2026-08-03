"""Bounding-box overlay: annotated copies written per (person, face)."""
from pathlib import Path

import cv2
import numpy as np

from modules.overlay import draw_people
from modules.profiler import FaceObservation, Person


def _img(path: Path, color=(40, 40, 40)) -> Path:
    canvas = np.full((200, 300, 3), color, np.uint8)
    cv2.imwrite(str(path), canvas)
    return path


def _obs(photo: Path, bbox) -> FaceObservation:
    return FaceObservation(
        photo_path=photo, bbox_xyxy=bbox,
        embedding=np.zeros(512, np.float32), pose_bin=("front view", "pitch_neutral"),
    )


def test_draw_writes_annotated_copy(tmp_path):
    src = _img(tmp_path / "a.jpg")
    obs = [_obs(src, (50, 60, 150, 160))]
    person = Person("person_001", [src], 1, member_indices=[0])
    written, failed = draw_people([person], obs, tmp_path / "sort")
    assert written == 1 and failed == []
    out = tmp_path / "sort" / "person_001" / "a.jpg"
    assert out.exists() and not out.is_symlink()
    drawn = cv2.imread(str(out))
    assert drawn is not None and drawn.shape == (200, 300, 3)
    # the green box changed pixels vs the flat source
    assert np.any(drawn[:, :, 1] > 200)


def test_group_photo_boxes_each_person_separately(tmp_path):
    src = _img(tmp_path / "group.jpg")
    obs = [_obs(src, (10, 10, 80, 80)), _obs(src, (200, 100, 280, 180))]
    p1 = Person("person_001", [src], 1, member_indices=[0])
    p2 = Person("person_002", [src], 1, member_indices=[1])
    written, _ = draw_people([p1, p2], obs, tmp_path / "sort")
    assert written == 2
    a = cv2.imread(str(tmp_path / "sort" / "person_001" / "group.jpg"))
    b = cv2.imread(str(tmp_path / "sort" / "person_002" / "group.jpg"))
    # different boxes → the two annotated copies differ
    assert not np.array_equal(a, b)


def test_basename_collision_disambiguates(tmp_path):
    d1 = tmp_path / "d1"
    d1.mkdir()
    d2 = tmp_path / "d2"
    d2.mkdir()
    s1, s2 = _img(d1 / "a.jpg"), _img(d2 / "a.jpg")
    obs = [_obs(s1, (5, 5, 50, 50)), _obs(s2, (5, 5, 50, 50))]
    person = Person("person_001", [s1, s2], 2, member_indices=[0, 1])
    draw_people([person], obs, tmp_path / "sort")
    names = sorted(p.name for p in (tmp_path / "sort" / "person_001").iterdir())
    assert names == ["a.jpg", "a__1.jpg"]


def test_undecodable_source_reported(tmp_path):
    missing = tmp_path / "gone.jpg"  # never created
    obs = [_obs(missing, (5, 5, 50, 50))]
    person = Person("person_001", [missing], 1, member_indices=[0])
    written, failed = draw_people([person], obs, tmp_path / "sort")
    assert written == 0 and failed == [missing]
