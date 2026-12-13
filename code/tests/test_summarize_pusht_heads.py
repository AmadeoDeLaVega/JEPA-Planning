"""Verify the task, photo pair and reference units used for inference."""

import numpy as np
import pandas as pd

from experiments.summarize_pusht_heads import add_photo_changes, bootstrap, iqm, summarize


def test_iqm_trims_each_column_independently_and_keeps_singletons():
    np.testing.assert_array_equal(iqm(np.array([[1, 80], [2, 3], [4, 1], [90, 5]]), axis=0), [3, 4])
    assert iqm(np.array([7.])) == 7


def test_constant_tasks_have_degenerate_intervals():
    stats = bootstrap(np.full(5, 2.5), draws=50, rng=np.random.default_rng(1))
    assert set(stats.values()) == {2.5}
    assert set(stats) == {"mean", "mean_lo", "mean_hi", "iqm", "iqm_lo", "iqm_hi"}


def test_photo_swap_distinguishes_candidate_change_from_success_change():
    data = pd.DataFrame({"source": ["predicted"] * 2 + ["actual"] * 2, "head": ["h"] * 4,
                         "task": [3] * 4, "photo": [1, 0, 0, 1], "selected": [1, 2, 0, 2],
                         "native_success": [1, 1, 0, 1]})
    changed = add_photo_changes(data).groupby("source").first()
    assert changed.photo_selection_changed.to_dict() == {"actual": 1, "predicted": 1}
    assert changed.photo_native_changed.to_dict() == {"actual": 1, "predicted": 0}


def test_summary_pairs_by_task_and_source_after_averaging_resamples():
    frame = pd.DataFrame([
        ("actual", "plain_mse", "identity", 1, 100),
        ("predicted", "plain_mse", "identity", 1, 8),
        ("predicted", "plain_mse", "identity", 0, 4),
        ("predicted", "linear_head", "h1", 0, 1),
        ("predicted", "linear_head", "h2", 0, 3),
        ("predicted", "linear_head", "h1", 1, 6),
    ], columns=["source", "method", "head", "task", "regret"])
    result = summarize(frame, ["regret"], ["regret"], ["source"], draws=50, seed=42)
    head = result[result.method == "linear_head"].iloc[0]
    assert (head.tasks, head.heads, head.regret_mean) == (2, 2, 4)
    assert (head.regret_vs_mse, head.regret_vs_mse_lo, head.regret_vs_mse_hi) == (-2, -2, -2)
