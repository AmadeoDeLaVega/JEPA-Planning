"""Check image layout, batch boundaries and cached feature precision."""

import numpy as np
import pytest
import torch

from experiments.encode_goal_groups import encode


def test_encode_keeps_last_step_and_patch_order_across_partial_batch():
    class Encoder:
        def encode(self, obs):
            frames = obs["visual"]
            assert frames.shape[1:] == (1, 3, 2, 2)
            assert obs["proprio"].dtype == torch.float32
            assert not torch.is_grad_enabled()
            patches = frames.permute(0, 1, 3, 4, 2).float()
            patches += obs["proprio"][:, :, None, None, :]
            return {"visual": torch.cat([torch.zeros_like(patches), patches], dim=1)}

    images = np.arange(36, dtype=np.uint8).reshape(3, 2, 2, 3)
    states = np.array([[1], [10], [20]])
    result = encode(Encoder(), images, states, batch_size=2)
    expected = images.reshape(3, 4, 3) + states[:, None]
    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.float16))


@pytest.mark.parametrize("frames,states,size", [(0, 0, 2), (2, 1, 2), (1, 1, 0)])
def test_invalid_batch_rejected_before_encoding(frames, states, size):
    with pytest.raises(ValueError, match="batch"):
        encode(None, np.empty(frames), np.empty(states), size)
