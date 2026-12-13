"""Shared imports and an isolated workspace for testing shell launcher decisions."""

from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def launcher_workspace(tmp_path):
    """Copy a launcher to a temporary repo and replace heavy commands with local stubs."""
    scripts = tmp_path / "code/scripts"
    scripts.mkdir(parents=True)
    (tmp_path / "code/configs").mkdir()
    (tmp_path / ".venv/bin").mkdir(parents=True)

    def prepare(name, python_body):
        """Install a fake interpreter and return the copied script's path."""
        launcher = scripts / name
        shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / name, launcher)
        python = tmp_path / ".venv/bin/python"
        python.write_text('#!/usr/bin/env bash\n' + python_body + '\n')
        python.chmod(0o755)
        return launcher

    return prepare
