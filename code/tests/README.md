# Tests

Add fast unit tests for reusable modules and small smoke tests for experiment
entry points. Substantive GPU validation must run through Slurm.

Run the complete suite from the repository root with pytest in the project
environment (install `pytest` first):

```bash
.venv/bin/python -m pytest code/tests -q
```

The goal-feature cost tests also use the standard-library test runner and can
be run independently without pytest:

```bash
.venv/bin/python -m unittest code/tests/test_goal_costs.py -v
```

Baseline tests use CPU toy dynamics; see `docs/reproduction.md` for the
checkpoint-backed smoke run.


## Goal-photo and linear-head test guide

This index covers the Python and shell sources added or modified by
`Lukash02` in `0578743`, `cd8b550`, `cf130c3`, `dc03719` and `7a69b22`.
Commit `9d72770` only edited the report. For shared files, the table identifies
the relevant behavior. The integration merge brought in other contributors'
work and is excluded from this attribution.

Run these modules from the repository root in Bash or Zsh. The tests use
small CPU tensors, temporary files and stand-ins for external services.
The MPS device-copy test runs only when PyTorch exposes that device.

```bash
.venv/bin/python -m pytest -q -rs \
  code/tests/test_{check_env,check_metaworld_env,checkpoint_smoke,download_checkpoint,setup_env}.py \
  code/tests/test_{model,model_device_copy,metaworld_push,goal_photo_sensitivity,goal_costs}.py \
  code/tests/test_{goal_groups,pusht_goal_groups,make_goal_groups,make_pusht_goal_groups,encode_goal_groups}.py \
  code/tests/test_{linear_head,linear_head_evaluation,train_linear_head,evaluate_linear_heads}.py \
  code/tests/test_{pusht_head_planning,run_pusht_head_bank,run_pusht_head_closed_loop}.py \
  code/tests/test_{summarize_pusht_heads,plot_pusht_head_results}.py \
  code/tests/test_{run_pusht_linear_head_local,run_pusht_head_closed_loop_night}.py
```

### Reusable code

| Source in `code/jepa_planning/` | Test modules | What the checks establish |
| --- | --- | --- |
| `__init__.py` | `test_check_env.py` | Explicit cache locations survive initialization and the upstream path is added once. |
| `model.py` | `test_model.py`, `test_model_device_copy.py` | Hub cache selection, restoration on failure, checkpoint paths, model arguments and device copies. |
| `metaworld_push.py` | `test_metaworld_push.py` | Seeding, expert action clipping, snapshot independence, puck restoration and observation layout. |
| `goal_groups.py` | `test_goal_groups.py` | Disjoint target seeds, hand sampling, target construction and rejection of invalid photos. |
| `pusht_goal_groups.py` | `test_pusht_goal_groups.py` | Seed streams, farthest targets, agent clearance, rejected poses and perturbation sizes. |
| `goal_costs.py` | `test_linear_head.py`, `test_goal_costs.py` | Linear distance against explicit projection and the plain MSE reference, including invalid inputs. |
| `linear_head.py` | `test_linear_head.py`, `test_linear_head_evaluation.py` | Normalization, contrastive loss, allocation sampling, fitting, retrieval and sensitivity. |
| `pusht_head_planning.py` | `test_pusht_head_planning.py` | Polygon coverage, physical success, selection regret and identity-head costs. |

### Experiment entry points

| Source in `code/experiments/` | Test module | What the checks establish |
| --- | --- | --- |
| `goal_photo_sensitivity.py` | `test_goal_photo_sensitivity.py` | Candidate choice, success and physical regret are measured separately across paired goals. |
| `make_goal_groups.py` | `test_make_goal_groups.py` | Meta-World image aliases, seed order, state precision and overwrite protection. |
| `make_pusht_goal_groups.py` | `test_make_pusht_goal_groups.py` | Object poses, slots and agent indices remain aligned when a group is short. |
| `encode_goal_groups.py` | `test_encode_goal_groups.py` | Patch order, time selection, partial batches and invalid input lengths. |
| `train_linear_head.py` | `test_train_linear_head.py` | Short-group filtering, feature counts, sensitivity references and CSV columns. |
| `evaluate_linear_heads.py` | `test_evaluate_linear_heads.py` | Held-out scores stay associated with the right head and existing reports are protected. |
| `run_pusht_head_bank.py` | `test_run_pusht_head_bank.py` | Task reconstruction, action scaling, state resets and prediction order. |
| `run_pusht_head_closed_loop.py` | `test_run_pusht_head_closed_loop.py` | CEM elite averaging, clipping, first-chunk execution, paired noise and initial success. |
| `summarize_pusht_heads.py` | `test_summarize_pusht_heads.py` | Interquartile mean, bootstrap intervals, photo changes and paired within-task differences. |
| `plot_pusht_head_results.py` | `test_plot_pusht_head_results.py` | Task weighting and the coordinates of point estimates and confidence intervals. |

### Environment and launch scripts

| Source in `code/scripts/` | Test module | What the checks establish |
| --- | --- | --- |
| `check_env.py` | `test_check_env.py` | Both checkpoints, shared lockfile and upstream source are required. |
| `check_metaworld_env.py` | `test_check_metaworld_env.py` | Replay detects drift even if the simulator reuses an observation array. |
| `checkpoint_smoke.py` | `test_checkpoint_smoke.py` | A single zero-action prediction uses the checkpoint's action width without gradients. |
| `download_checkpoint.py` | `test_download_checkpoint.py` | Hashing, existing-file protection, corrupt responses and interrupted downloads. |
| `setup_env.sh` | `test_setup_env.py` | Interpreter, lockfile and hash options, backend forwarding and failure handling. |
| `run_pusht_linear_head_local.sh` | `test_run_pusht_linear_head_local.py` | Skip completed stages, preserve a partial run and stop on rendering errors. |
| `run_pusht_head_closed_loop_night.sh` | `test_run_pusht_head_closed_loop_night.py` | Preserve head order and resume only when output exists. |

The shell tests copy each launcher into a temporary workspace and substitute
small executables for installation and training. The smoke commands in
[the reproduction guide](../../docs/reproduction.md) separately check the
installed simulators and released checkpoints.
