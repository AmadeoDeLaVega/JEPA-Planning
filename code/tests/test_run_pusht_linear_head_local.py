"""Check the overnight training launcher's restart logic with a fake interpreter."""

import subprocess


def test_skips_finished_splits_and_preserves_partial_rank(tmp_path, launcher_workspace):
    # Only the rank query and one fit should run. The fake fit records its
    # arguments and leaves the filesystem untouched.
    script = launcher_workspace("run_pusht_linear_head_local.sh", """
if [[ "$1" == "-c" ]]; then
    echo "4 32"
else
    echo "$*" >> calls
fi
""")
    for split in ("train", "val", "test"):
        directory = tmp_path / "results/pusht_goal_groups" / split
        directory.mkdir(parents=True)
        (directory / "summary.json").touch()
        (directory / "features.pt").touch()
    out = tmp_path / "results/pusht_linear_head_mac"
    (out / "rank4").mkdir(parents=True)
    (out / "rank4/metadata.json").touch()
    (out / "rank32").mkdir()
    (out / "rank32/partial").write_text("old")
    subprocess.run(["bash", script], cwd=tmp_path, check=True, timeout=10)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 1 and "--ranks 32 " in calls[0]
    assert [p.read_text() for p in out.glob("rank32.failed-*/partial")] == ["old"]
    assert (out / "rank4/metadata.json").exists()


def test_render_failure_stops_before_encoding(tmp_path, launcher_workspace):
    script = launcher_workspace("run_pusht_linear_head_local.sh", 'echo "$1" >> calls\nexit 1')
    proc = subprocess.run(["bash", script], cwd=tmp_path, timeout=10)
    assert proc.returncode != 0
    assert (tmp_path / "calls").read_text().splitlines() == ["code/experiments/make_pusht_goal_groups.py"]
