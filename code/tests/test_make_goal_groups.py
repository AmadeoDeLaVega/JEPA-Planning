"""Verify alignment between Meta-World photos, target IDs and encoder inputs."""

import sys

import numpy as np
import pytest

from experiments.make_goal_groups import image_arrays, main


def test_shared_visual_key_preserves_frames_and_seed_order():
    frames = [np.full((2, 2, 3), v, dtype=np.uint8) for v in (8, 1)]
    data = image_arrays({"frames": frames, "target_seed": [14, 11], "proprio": [[1.5], [2.5]]})
    assert data["visual"] is data["frames"]
    np.testing.assert_array_equal(data["visual"], frames)
    np.testing.assert_array_equal(data["target_seed"], [14, 11])
    assert data["proprio"].dtype == np.float32
    assert data["visual"].dtype == np.uint8


def test_existing_split_is_rejected_before_simulator_setup(tmp_path, monkeypatch):
    marker = tmp_path / "images.npz"
    marker.write_bytes(b"existing")
    monkeypatch.setattr(sys, "argv", ["render", "--split", "train", "--output", str(tmp_path)])
    with pytest.raises(FileExistsError, match="choose a new"):
        main()
    assert marker.read_bytes() == b"existing"
