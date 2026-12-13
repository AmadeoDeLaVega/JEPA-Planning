"""Check head ordering and resume selection without launching a real planner."""

import subprocess

import pytest


@pytest.mark.parametrize("existing", [True, False])
def test_resume_only_for_existing_output_and_preserve_head_order(tmp_path, launcher_workspace, existing):
    script = launcher_workspace("run_pusht_head_closed_loop_night.sh", 'echo "$*" >> calls')
    (tmp_path / "code/configs/pusht_head_closed_loop_order.txt").write_text("identity\nrank4\nrank32\n")
    if existing:
        (tmp_path / "results/pusht_head_closed_loop/test").mkdir(parents=True)
    subprocess.run(["bash", script], cwd=tmp_path, check=True, timeout=10)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 1
    assert "--heads identity rank4 rank32 --output" in calls[0]
    assert ("--resume" in calls[0].split()) == existing
