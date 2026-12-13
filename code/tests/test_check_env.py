"""Check shared installation requirements independently of platform and CUDA."""

import os
import runpy
import sys

from jepa_planning import ROOT, UPSTREAM
from scripts.check_env import missing_paths


def test_empty_installation_lists_both_checkpoints_and_shared_inputs(tmp_path):
    expected = {"requirements/project.lock", "third_party/jepa-wms",
                "checkpoints/dino_wm_pusht.pth.tar", "checkpoints/dino_wm_metaworld.pth.tar"}
    assert {str(path.relative_to(tmp_path)) for path in missing_paths(tmp_path)} == expected


def test_pusht_alone_cannot_satisfy_metaworld_requirement(tmp_path):
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements/project.lock").touch()
    (tmp_path / "third_party/jepa-wms").mkdir(parents=True)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/dino_wm_pusht.pth.tar").touch()
    missing = tmp_path / "checkpoints/dino_wm_metaworld.pth.tar"
    assert missing_paths(tmp_path) == [missing]
    missing.touch()
    assert missing_paths(tmp_path) == []


def test_package_defaults_keep_explicit_cache_and_add_upstream_once(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(UPSTREAM)])
    for _ in range(2):
        runpy.run_path(str(ROOT / "code/jepa_planning/__init__.py"))
    assert sys.path[0] == str(UPSTREAM) and sys.path.count(str(UPSTREAM)) == 1
    assert os.environ["TORCH_HOME"] == str(tmp_path)
    assert os.environ["MPLCONFIGDIR"] == str(ROOT / ".tools/matplotlib")
