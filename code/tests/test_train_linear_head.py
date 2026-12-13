"""Unit tests for training data alignment and per-perturbation evaluation."""

import csv

import numpy as np
import pytest
import torch

from experiments.train_linear_head import evaluate, load_groups, write_csv


def test_short_groups_are_removed_without_reordering_images(tmp_path):
    np.savez(tmp_path / "images.npz", group=[7, 2, 7, 4, 4])
    features = torch.arange(5).half().reshape(5, 1, 1)
    torch.save({"groups": features}, tmp_path / "features.pt")
    data = load_groups(tmp_path, "cpu", min_images=2)
    assert data["dropped_groups"] == 1
    np.testing.assert_array_equal(data["groups"], [7, 7, 4, 4])
    torch.testing.assert_close(data["features"], features[[0, 2, 3, 4]])


def test_cache_length_must_match_image_count(tmp_path):
    np.savez(tmp_path / "images.npz", group=[0, 0])
    torch.save({"groups": torch.zeros(1, 1, 1)}, tmp_path / "features.pt")
    with pytest.raises(ValueError, match="1 features for 2 images"):
        load_groups(tmp_path, "cpu")


def test_sensitivity_uses_first_photo_per_group_and_ignores_missing_groups():
    # Each group has within-group squared distance 1. The two usable shifts
    # have squared distances 4 and 16 from their own first photos.
    data = {
        "groups": np.array([7, 3, 7, 3]),
        "features": torch.tensor([0., 10., 1., 11.]).view(4, 1, 1),
        "sensitivity": {
            "group": np.array([3, 7, 99]),
            "kind": np.array(["shift_px"] * 3),
            "amount": np.array([5, 5, 5]),
            "features": torch.tensor([12., 4., 100.]).view(3, 1, 1),
        },
    }
    assert evaluate(torch.ones(1, 1), data)["sensitivity_shift_px_5"] == pytest.approx(10)


def test_csv_includes_fields_only_present_in_later_controls(tmp_path):
    path = tmp_path / "scores.csv"
    write_csv(path, [{"head": "identity"}, {"head": "fit", "rank": 4}])
    with path.open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"head": "identity", "rank": ""}, {"head": "fit", "rank": "4"}]


@pytest.mark.parametrize("group", [[], [99]])
def test_no_matching_sensitivity_references_still_reports_retrieval(group):
    data = {"groups": np.array([0, 0, 1, 1]), "features": torch.tensor([0., 1., 8., 9.]).view(4, 1, 1),
            "sensitivity": {"group": np.array(group), "features": torch.zeros(len(group), 1, 1),
                            "kind": np.array(["shift_px"] * len(group)), "amount": np.ones(len(group))}}
    result = evaluate(torch.ones(1, 1), data)
    assert result["top1"] == 1.
    assert not any(name.startswith("sensitivity_") for name in result)
