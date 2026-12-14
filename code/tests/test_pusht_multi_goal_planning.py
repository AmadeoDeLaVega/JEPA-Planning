"""Planner, pairing and statistics tests for goal photograph averaging.

These tests replace DINO-WM and the PushT simulator with small CPU stand-ins,
so they check the logic of the closed-loop comparison without a checkpoint:

* ``terminal_costs`` and ``cem_plan`` score and refine CEM populations,
* ``run_paired_episodes`` gives the one- and four-photo planners the same
  start state and the same random draws, so the goal cost is the only
  difference between the two runs,
* ``selection_record`` breaks ties and reports regret as documented,
* ``sample_initial_state`` stays on the board, and
* ``hierarchical_interval`` behaves correctly on degenerate inputs.

Run from the repository root::

    .venv/bin/python -m pytest code/tests/test_pusht_multi_goal_planning.py -q
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import experiments.run_pusht_multi_goal_closed_loop as closed_loop
from experiments.summarize_pusht_multi_goal import hierarchical_interval
from jepa_planning.goal_costs import mean_multi_goal_distance
from jepa_planning.pusht_multi_goal import (
    sample_initial_state,
    selection_record,
)

CONTROLS = 5
ACTION_DIM = 2 * CONTROLS


class LinearWorldModel:
    """Stand-in world model whose final feature is the sum of the actions.

    ``unroll`` receives actions shaped ``[horizon, batch, action_dim]`` like
    the real model and returns one feature vector per sequence, so the
    multi-goal cost is a simple quadratic in the action sum.
    """

    action_dim = ACTION_DIM
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.preprocessor = SimpleNamespace(
            action_mean=torch.zeros(2), action_std=torch.ones(2)
        )

    def encode(self, observation: dict) -> dict:
        return {"visual": torch.zeros(1, 1, ACTION_DIM)}

    def unroll(self, encoded: dict, actions: torch.Tensor) -> dict:
        return {"visual": [actions.sum(dim=0)]}


def planner_config(**overrides) -> dict:
    config = {
        "seed": 7,
        "episodes": 2,
        "goals_per_episode": 4,
        "controls_per_chunk": CONTROLS,
        "cem_horizon": 2,
        "replans": 3,
        "cem_samples": 64,
        "cem_elites": 8,
        "cem_iterations": 3,
        "batch_size": 16,
        "action_clip": 2.0,
    }
    config.update(overrides)
    return config


def observation() -> dict:
    return {
        "visual": np.zeros((4, 4, 3), dtype=np.uint8),
        "proprio": np.zeros(4, dtype=np.float32),
    }


def test_terminal_costs_match_direct_average_for_any_batch_size():
    model = LinearWorldModel()
    rng = np.random.default_rng(0)
    actions = rng.normal(size=(9, 2, ACTION_DIM)).astype(np.float32)
    goals = torch.from_numpy(rng.normal(size=(3, ACTION_DIM)).astype(np.float32))
    expected = mean_multi_goal_distance(torch.from_numpy(actions.sum(axis=1)), goals).numpy()

    for batch_size in (1, 4, 9, 32):
        costs = closed_loop.terminal_costs(model, {}, actions, goals, batch_size)
        np.testing.assert_allclose(costs, expected, rtol=1e-5, atol=1e-6)


def test_cem_plan_moves_toward_the_goal_and_is_repeatable():
    model = LinearWorldModel()
    config = planner_config()
    target = np.full(ACTION_DIM, 1.5, dtype=np.float32)
    goals = torch.from_numpy(target[None])
    normals = np.random.default_rng(1).standard_normal(
        (config["cem_iterations"], config["cem_samples"], config["cem_horizon"], ACTION_DIM)
    ).astype(np.float32)

    first, cost = closed_loop.cem_plan(model, observation(), goals, normals, config)
    again, cost_again = closed_loop.cem_plan(model, observation(), goals, normals, config)

    assert first.shape == (ACTION_DIM,)
    assert np.all(np.abs(first) <= config["action_clip"])
    np.testing.assert_array_equal(first, again)
    assert cost == cost_again
    # The unplanned mean (all zeros) has cost mean(target**2) = 2.25.
    assert cost < 2.25


def test_cem_plan_rejects_a_model_with_the_wrong_action_size():
    model = LinearWorldModel()
    config = planner_config(controls_per_chunk=CONTROLS + 1)
    normals = np.zeros((1, 4, 2, ACTION_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="action_dim"):
        closed_loop.cem_plan(model, observation(), torch.zeros(1, ACTION_DIM), normals, config)


class RecordingEnvironment:
    """PushT stand-in that records resets and moves the T by each control."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.reset_to_state = None
        self.state = None

    def seed(self, seed: int) -> None:
        pass

    def reset(self):
        self.state = np.asarray(self.reset_to_state, dtype=np.float64).copy()
        self.log.append(("reset", self.state.copy()))
        return observation(), self.state.copy()

    def step(self, action):
        self.state[2:4] += np.asarray(action)
        return observation(), 0.0, False, {"state": self.state.copy()}

    def close(self) -> None:
        pass


def test_paired_episodes_share_start_states_and_random_draws(monkeypatch):
    config = planner_config()
    resets: list = []
    calls: list = []

    def fake_cem_plan(model, obs, goal_features, normals, cfg):
        calls.append((goal_features.clone(), normals.copy()))
        return np.full(ACTION_DIM, 0.1, dtype=np.float32), 0.0

    monkeypatch.setattr(closed_loop, "_make_environment", lambda: RecordingEnvironment(resets))
    monkeypatch.setattr(closed_loop, "cem_plan", fake_cem_plan)

    initial_states = np.array(
        [[100, 100, 250, 250, 0.5, 0, 0], [300, 300, 200, 220, 1.0, 0, 0]], dtype=np.float32
    )
    tasks = {
        "initial_states": initial_states,
        "goal_poses": np.array([[260, 250, 0.5], [210, 230, 1.0]], dtype=np.float32),
    }
    goals = torch.arange(
        config["episodes"] * config["goals_per_episode"] * 3, dtype=torch.float32
    ).reshape(-1, 3)

    _, episodes = closed_loop.run_paired_episodes(config, LinearWorldModel(), tasks, goals)

    # Each episode resets once per method, both times to the same task state.
    assert len(resets) == 2 * config["episodes"]
    for episode in range(config["episodes"]):
        for _, state in resets[2 * episode : 2 * episode + 2]:
            np.testing.assert_array_equal(state, initial_states[episode])

    # Calls are ordered episode -> method (g1, g4) -> replan.
    replans = config["replans"]
    assert len(calls) == 2 * config["episodes"] * replans
    for episode in range(config["episodes"]):
        block = calls[2 * episode * replans : 2 * (episode + 1) * replans]
        one_goal, four_goals = block[:replans], block[replans:]
        episode_goals = goals[episode * 4 : episode * 4 + 4]
        for replan in range(replans):
            torch.testing.assert_close(one_goal[replan][0], episode_goals[:1])
            torch.testing.assert_close(four_goals[replan][0], episode_goals)
            np.testing.assert_array_equal(one_goal[replan][1], four_goals[replan][1])
        # Different replanning rounds draw different numbers.
        assert not np.array_equal(one_goal[0][1], one_goal[1][1])

    # With identical actions, both methods must end in identical states.
    by_method = {(row["episode"], row["method"]): row for row in episodes}
    for episode in range(config["episodes"]):
        assert by_method[(episode, "l2_g1")]["final_error"] == pytest.approx(
            by_method[(episode, "l2_g4")]["final_error"]
        )


def test_selection_record_takes_the_first_tied_candidate():
    poses = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    record = selection_record(np.array([1.0, 1.0, 2.0]), poses, np.zeros(3))

    assert record["selected"] == 0
    assert record["combined_error"] == pytest.approx(10.0)
    assert record["regret"] == pytest.approx(10.0)
    assert record["oracle_success_available"] == 1


def test_selection_record_reports_zero_correlation_for_constant_costs():
    poses = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    record = selection_record(np.zeros(2), poses, np.zeros(3))
    assert record["rank_correlation"] == 0.0


def test_selection_record_rejects_non_finite_costs():
    poses = np.zeros((2, 3))
    with pytest.raises(ValueError, match="finite"):
        selection_record(np.array([0.0, np.nan]), poses, np.zeros(3))


def test_initial_states_keep_the_agent_on_the_board_near_the_t():
    rng = np.random.default_rng(3)
    for _ in range(500):
        state = sample_initial_state(rng)
        agent, obj = state[:2], state[2:4]
        assert state.shape == (7,)
        assert np.all((obj >= 180.0) & (obj <= 332.0))
        assert np.all((agent >= 35.0) & (agent <= 477.0))
        # The object stays far enough from the edge that clipping never applies.
        assert np.linalg.norm(agent - obj) == pytest.approx(65.0, abs=1e-3)


def test_hierarchical_interval_collapses_for_constant_values():
    rows = [{"seed": seed, "value": 2.5} for seed in range(5) for _ in range(4)]
    mean, low, high = hierarchical_interval(rows, "value", np.random.default_rng(0), 200)
    assert (mean, low, high) == pytest.approx((2.5, 2.5, 2.5))


def test_hierarchical_interval_pools_units_and_brackets_the_mean():
    rows = [{"seed": 0, "value": 0.0}, {"seed": 0, "value": 0.0}, {"seed": 1, "value": 3.0}]
    mean, low, high = hierarchical_interval(rows, "value", np.random.default_rng(0), 2000)
    assert mean == pytest.approx(1.0)
    assert 0.0 <= low <= mean <= high <= 3.0


def test_hierarchical_interval_rejects_empty_input():
    with pytest.raises(ValueError):
        hierarchical_interval([], "value", np.random.default_rng(0), 10)
