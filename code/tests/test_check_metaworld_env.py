"""Check replay determinism even when the simulator reuses observation storage."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_metaworld_env as check


def test_same_snapshot_is_restored_before_each_sequence(monkeypatch):
    calls = []
    monkeypatch.setattr(check.metaworld_push, "restore", lambda env, state: calls.append(state))
    env = SimpleNamespace(step=lambda action: (np.array([action]),))
    check.check_replay(env, {"steps": 1}, np.array([2, 3]))
    assert calls == [{"steps": 1}] * 2


def test_shared_observation_buffer_cannot_hide_replay_drift(monkeypatch):
    monkeypatch.setattr(check.metaworld_push, "restore", lambda *args: None)
    buffer = np.zeros(1)

    def step(action):
        buffer[0] += action
        return (buffer,)

    with pytest.raises(AssertionError, match="not deterministic"):
        check.check_replay(SimpleNamespace(step=step), {}, np.array([1]))


def test_empty_replay_is_rejected_before_restoring_state():
    with pytest.raises(ValueError, match="at least one action"):
        check.check_replay(None, {}, np.empty((0, 4)))
