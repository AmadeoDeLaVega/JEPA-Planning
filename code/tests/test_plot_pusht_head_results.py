"""Verify statistical weighting and interval placement without writing figures."""

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from experiments.plot_pusht_head_results import dot, task_ci


def test_task_interval_weights_tasks_equally_with_unequal_photo_counts():
    data = pd.DataFrame({"task": [1, 1, 1, 2], "error": [1, 2, 3, 10]})
    ci = task_ci(data, "error", draws=100)
    assert (ci["mean"], ci["mean_lo"], ci["mean_hi"]) == (6, 2, 10)


@pytest.mark.parametrize("horizontal,expected", [(True, [[1, 3], [5, 3]]), (False, [[2, 1], [2, 5]])])
def test_interval_orientation_does_not_move_point(horizontal, expected):
    ax = Figure().subplots()
    dot(ax, 2, 3, 1, 5, "blue", horizontal=horizontal)
    np.testing.assert_array_equal(ax.lines[0].get_xydata(), expected)
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[2, 3]])
