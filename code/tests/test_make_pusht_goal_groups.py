"""Check that accepted PushT photos stay paired with the correct object and agent."""

import sys

import numpy as np
import pytest

from experiments.make_pusht_goal_groups import image_arrays, main


def test_stack_keeps_short_groups_and_agent_indices_in_input_order():
    data = image_arrays({"group": [0, 0, 2], "slot": [0, 1, 0], "agent_bank_index": [6, 4, 9],
                         "object_pose": [[1, 2, 3], [1, 2, 3], [4, 5, 6]], "proprio": [[1], [2], [3]]})
    assert data["proprio"].dtype == np.float32
    np.testing.assert_array_equal(data["object_pose"][2], [4, 5, 6])
    np.testing.assert_array_equal(np.column_stack([data["group"], data["slot"], data["agent_bank_index"]]),
                                  [[0, 0, 6], [0, 1, 4], [2, 0, 9]])


def test_existing_split_is_rejected_before_simulator_setup(tmp_path, monkeypatch):
    marker = tmp_path / "images.npz"
    marker.write_bytes(b"existing")
    monkeypatch.setattr(sys, "argv", ["render", "--split", "train", "--output", str(tmp_path)])
    with pytest.raises(FileExistsError, match="choose a new"):
        main()
    assert marker.read_bytes() == b"existing"
