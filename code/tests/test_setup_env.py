"""Check launcher choices without installing Python or contacting a registry."""

import os
import shutil
import subprocess


def test_uv_override_uses_shared_lock_and_project_interpreter(tmp_path, launcher_workspace):
    script = launcher_workspace("setup_env.sh", 'echo "$MUJOCO_GL $*" >> checks')
    uv = tmp_path / "fake-uv"
    uv.write_text('#!/usr/bin/env bash\necho "$*" >> uv_calls\n')
    uv.chmod(0o755)
    subprocess.run(["bash", script], cwd=tmp_path, check=True,
                   env={**os.environ, "UV_BIN": str(uv), "MUJOCO_GL": "glfw"})
    commands = (tmp_path / "uv_calls").read_text().splitlines()
    install = next(cmd for cmd in commands if "--requirements" in cmd)
    assert f"--requirements {tmp_path}/requirements/project.lock" in install
    assert f"--python {tmp_path}/.venv/bin/python" in install
    assert "--require-hashes" in install
    checks = (tmp_path / "checks").read_text().splitlines()
    assert checks == [f"glfw {tmp_path}/code/scripts/check_{task}_env.py" for task in ("pusht", "metaworld")]


def test_failed_uv_install_stops_before_environment_checks(tmp_path, launcher_workspace):
    script = launcher_workspace("setup_env.sh", "touch unexpected")
    proc = subprocess.run(["bash", script], cwd=tmp_path, env={**os.environ, "UV_BIN": shutil.which("false")})
    assert proc.returncode != 0 and not (tmp_path / "unexpected").exists()
