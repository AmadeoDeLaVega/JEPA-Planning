"""Simulator-free checks for goal-group seeds and the hand bank."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from jepa_planning import ROOT
from jepa_planning import goal_groups as gg
from jepa_planning import metaworld_push as mp


@pytest.fixture
def cfg():
    return yaml.safe_load((ROOT / "code/configs/goal_groups.yaml").read_text())


def test_default_config_is_valid(cfg):
    gg.validate_config(cfg)


def test_calibrated_metaworld_config_is_valid():
    calibrated = yaml.safe_load((ROOT / "code/configs/metaworld_goal_groups_calibrated.yaml").read_text())
    gg.validate_config(calibrated)
    assert calibrated["hand_bank"]["size"] == 320
    assert calibrated["hand_bank"]["low"] == [-0.20, 0.58]
    assert calibrated["hand_bank"]["high"] == [0.20, 0.86]
    assert calibrated["max_reach_error"] == pytest.approx(0.03)
    assert calibrated["min_hand_puck_distance"] == pytest.approx(0.06)
    assert calibrated["hands_per_target"] == {"train": 4, "val": 4, "test": 4}
    assert calibrated["num_targets"] == {"train": 160, "val": 24, "test": 24}


def test_target_seeds_are_disjoint_and_test_matches_baseline(cfg):
    seeds = {split: set(gg.target_seeds(cfg, split)) for split in gg.SPLITS}
    assert not seeds["train"] & seeds["val"] and not seeds["train"] & seeds["test"]
    assert not seeds["val"] & seeds["test"]
    baseline = yaml.safe_load((ROOT / "code/configs/baseline.yaml").read_text())
    assert seeds["test"] == set(range(baseline["first_seed"], baseline["first_seed"] + baseline["num_tasks"]))
    assert (cfg["warmup_steps"], cfg["goal_steps"]) == (baseline["warmup_steps"], baseline["goal_steps"])


def test_hand_bank_is_split_disjoint_inside_box_and_seeded(cfg):
    bank = gg.hand_bank(cfg)
    assert sum(len(v) for v in bank.values()) == cfg["hand_bank"]["size"]
    stacked = np.concatenate(list(bank.values()))
    assert len(np.unique(stacked, axis=0)) == len(stacked)
    assert np.all(stacked >= cfg["hand_bank"]["low"]) and np.all(stacked <= cfg["hand_bank"]["high"])
    np.testing.assert_array_equal(gg.hand_bank(cfg)["train"], bank["train"])


def test_hand_order_depends_on_target(cfg):
    first, second = gg.hand_order(cfg, 100000, 32), gg.hand_order(cfg, 100001, 32)
    assert sorted(first) == list(range(32))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("edit", [
    lambda c: c["first_seed"].update(val=100100),
    lambda c: c["hands_per_target"].update(train=1),
    lambda c: c["hands_per_target"].update(val=17),
    lambda c: c["hand_bank"]["fractions"].update(train=0.6),
    lambda c: c.update(extra=1),
])
def test_invalid_configs(cfg, edit):
    cfg = copy.deepcopy(cfg)
    edit(cfg)
    with pytest.raises(ValueError):
        gg.validate_config(cfg)


def test_target_runs_expert_in_two_phases_before_snapshot(cfg, monkeypatch):
    monkeypatch.setattr(mp, "reset_task", lambda env, seed: seed)
    steps = []

    def push(env, obs, count):
        steps.append(count)
        return obs + count, []

    monkeypatch.setattr(mp, "run_expert", push)
    monkeypatch.setattr(mp, "snapshot", lambda env: tuple(steps))
    monkeypatch.setattr(mp, "puck_pose", lambda env: sum(steps))
    snapshot, pose = gg.make_target(None, 45, cfg)
    assert snapshot == (cfg["warmup_steps"], cfg["goal_steps"])
    assert pose == sum(snapshot)


def test_render_filters_unsafe_or_inaccurate_hand_positions_before_saving(cfg, monkeypatch):
    # The first hand is too close to simulate. Of the remaining three,
    # one moves the puck, one misses the hand target, and only one is valid.
    pose = np.zeros(7)
    bank = np.array([[0., 0.], [.1, 0.], [.2, 0.], [.3, 0.]])
    restore = Mock()
    monkeypatch.setattr(mp, "restore", restore)
    monkeypatch.setattr(mp, "move_hand_keep_puck", lambda env, offset: None)
    monkeypatch.setattr(mp, "puck_pose", Mock(side_effect=[pose + 1, pose, pose]))
    hand = np.array([.3, 0., .1])
    monkeypatch.setattr(mp, "hand_pos", lambda env: hand)
    robot = SimpleNamespace(_get_curr_obs_combined_no_goal=lambda: np.arange(6))
    env = SimpleNamespace(unwrapped=robot, render=Mock(return_value=np.zeros((1, 1, 3))))
    photos, rejected = gg.render_group(env, {}, pose, bank, np.arange(4), 2, cfg)
    assert rejected == {"near_puck": 1, "puck_moved": 1, "unreached": 1}
    assert restore.call_count == 3 and env.render.call_count == 1
    assert [photo["hand_bank_index"] for photo in photos] == [3]
    np.testing.assert_array_equal(photos[0]["proprio"], [0, 1, 2, 3])
