"""Pose-bin boundary spec. The bin tuples are hardcoded here as the SPEC
(§0 carve-out: test fixtures/assertions stay hardcoded); drift between this and
the implementation surfaces as a loud failure."""
from modules.pose_estimate import (
    _PITCH_BINS,
    _YAW_BINS,
    PITCH_UNKNOWN,
    YAW_UNKNOWN,
    _label_from_bins,
)


def test_yaw_front_view_at_zero():
    assert _label_from_bins(0.0, _YAW_BINS, YAW_UNKNOWN) == "front view"


def test_yaw_left_profile():
    assert _label_from_bins(-90.0, _YAW_BINS, YAW_UNKNOWN) == "left profile"


def test_yaw_right_profile():
    assert _label_from_bins(90.0, _YAW_BINS, YAW_UNKNOWN) == "right profile"


def test_yaw_right_quarter_view():
    assert _label_from_bins(20.0, _YAW_BINS, YAW_UNKNOWN) == "right quarter view"


def test_pitch_neutral_at_zero():
    assert _label_from_bins(0.0, _PITCH_BINS, PITCH_UNKNOWN) == "pitch_neutral"


def test_pitch_down_high():
    assert _label_from_bins(-90.0, _PITCH_BINS, PITCH_UNKNOWN) == "pitch_down_high"


def test_pitch_up_mid():
    assert _label_from_bins(20.0, _PITCH_BINS, PITCH_UNKNOWN) == "pitch_up_mid"


def test_yaw_out_of_range_is_unknown():
    # Values can only fall outside [-180, 180] if the model returns garbage;
    # the bins cover the full range, so this exercises the unknown fallback.
    assert _label_from_bins(999.0, _YAW_BINS, YAW_UNKNOWN) == YAW_UNKNOWN


def test_bin_counts():
    assert len(_YAW_BINS) == 9
    assert len(_PITCH_BINS) == 7
