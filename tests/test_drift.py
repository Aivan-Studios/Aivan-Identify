"""§0 P1 drift guard: the pose-bin vocabulary is parallel-defined here and in
Aivan-Dataset-Prepper. When AIVAN_DP_REPO points at an ADP checkout, assert the
yaw/pitch bins are identical; skip cleanly when the var is unset (§5.3 style)."""
import importlib.util
import os
from pathlib import Path

import pytest

import modules.pose_estimate as ours

_ADP_REPO = os.environ.get("AIVAN_DP_REPO")


def _load_adp_pose_estimate():
    adp_path = Path(_ADP_REPO) / "modules" / "face" / "pose_estimate.py"
    if not adp_path.is_file():
        pytest.skip(f"ADP pose_estimate.py not found at {adp_path}")
    spec = importlib.util.spec_from_file_location("adp_pose_estimate", adp_path)
    if spec is None or spec.loader is None:
        pytest.skip(f"could not build import spec for {adp_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not _ADP_REPO, reason="AIVAN_DP_REPO unset")
def test_yaw_bins_match_adp():
    adp = _load_adp_pose_estimate()
    assert ours._YAW_BINS == adp._YAW_BINS


@pytest.mark.skipif(not _ADP_REPO, reason="AIVAN_DP_REPO unset")
def test_pitch_bins_match_adp():
    adp = _load_adp_pose_estimate()
    assert ours._PITCH_BINS == adp._PITCH_BINS
