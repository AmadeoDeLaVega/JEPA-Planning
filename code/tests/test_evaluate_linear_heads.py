"""Check held-out scoring independently of checkpoint discovery and training."""

import sys

import numpy as np
import pytest
import torch

from experiments.evaluate_linear_heads import main, score_catalog


def test_each_result_keeps_its_head_and_uses_the_projected_channel():
    # Only the first channel identifies the two targets.
    data = {"groups": np.array([0, 0, 1, 1]),
            "features": torch.tensor([[0., 0.], [1., 8.], [8., 1.], [9., 9.]])[:, None]}
    catalog = [({"head": "signal", "rank": 1}, torch.tensor([[1., 0.]])),
               ({"head": "noise", "rank": 1}, torch.tensor([[0., 1.]]))]
    rows = score_catalog(catalog, data)
    assert [(r["head"], r["rank"], r["top1"]) for r in rows] == [("signal", 1, 1.), ("noise", 1, 0.)]
    assert catalog[0][0] == {"head": "signal", "rank": 1}


def test_scoring_refuses_existing_report_before_reading_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--runs", "run", "--test", "test", "--output", str(tmp_path)])
    with pytest.raises(FileExistsError, match="choose a new"):
        main()
