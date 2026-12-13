"""Unit tests of the smoke utility's observation and predictor adapters."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from jepa_planning import metaworld_push as mp
from scripts import checkpoint_smoke as smoke


@pytest.mark.parametrize("width", [10, 20])
def test_one_step_uses_checkpoint_action_width_and_no_gradients(width):
    start = {"visual": torch.tensor(1.)}
    encoded = {"visual": torch.tensor(2.)}

    def encode(obs):
        assert obs is start and not torch.is_grad_enabled()
        return encoded

    def unroll(state, actions):
        assert state is encoded and not torch.is_grad_enabled()
        torch.testing.assert_close(actions, torch.zeros(1, 1, width))
        return {"visual": torch.tensor(3.)}

    model = SimpleNamespace(device="cpu", action_dim=width, encode=encode, unroll=unroll)
    state, predicted = smoke.predict_one_step(model, start)
    assert state is encoded and predicted["visual"].item() == 3


def test_metaworld_observation_uses_fixed_task_seed(monkeypatch):
    env = object()
    reset = Mock()
    monkeypatch.setattr(mp, "make_push_env", lambda: env)
    monkeypatch.setattr(mp, "reset_task", reset)
    monkeypatch.setattr(mp, "observe", lambda target: {"env": target})
    assert smoke.metaworld_observation()["env"] is env
    reset.assert_called_once_with(env, seed=7)
