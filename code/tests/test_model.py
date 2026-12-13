"""Test upstream initialization and offline cache selection without network access."""

from unittest.mock import Mock

import pytest
import torch

from jepa_planning import model


@pytest.mark.parametrize("cached", [True, False])
def test_hub_redirect_only_uses_an_existing_dinov2_cache(tmp_path, monkeypatch, cached):
    directory = tmp_path / "facebookresearch_dinov2_main"
    if cached:
        directory.mkdir()
    loader = Mock()
    monkeypatch.setattr(torch.hub, "load", loader)
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with model._offline_dinov2_hub():
        torch.hub.load("facebookresearch/dinov2", "small")
        if cached:
            loader.assert_called_with(str(directory), "small", source="local")
        else:
            loader.assert_called_with("facebookresearch/dinov2", "small")
        torch.hub.load("facebookresearch/dinov2", "small", source="github")
        loader.assert_called_with("facebookresearch/dinov2", "small", source="github")
        torch.hub.load("another/repo", "other")
        loader.assert_called_with("another/repo", "other")
    assert torch.hub.load is loader


def test_offline_patch_restores_hub_on_exception():
    before = torch.hub.load
    with pytest.raises(RuntimeError, match="failed"):
        with model._offline_dinov2_hub():
            raise RuntimeError("failed")
    assert torch.hub.load is before


def test_initializer_passes_checkpoint_and_environment_dimensions(tmp_path, monkeypatch):
    module = Mock()
    importer = Mock(return_value=module)
    monkeypatch.setattr(model.importlib, "import_module", importer)
    cfg = {"module_name": "example", "wrapper_kwargs": {"context": 2}}
    result = model._init_module(cfg, tmp_path / "weights.tar", {"depth": 2}, {"env": "pusht"},
                                "cpu", {"action_dim": 10, "proprio_dim": 4}, "pre")
    importer.assert_called_once_with("example")
    module.init_module.assert_called_once_with(
        folder=str(tmp_path), checkpoint="weights.tar", model_kwargs={"depth": 2},
        wrapper_kwargs={"context": 2}, cfgs_data={"env": "pusht"}, device=torch.device("cpu"),
        action_dim=10, proprio_dim=4, preprocessor="pre")
    assert result is module.init_module.return_value


@pytest.mark.parametrize("env", ["pusht", "metaworld"])
def test_missing_checkpoint_reports_environment_specific_path(tmp_path, monkeypatch, env):
    monkeypatch.setattr(model, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        model.load_world_model(env)
    assert exc.value.args[0] == tmp_path / "checkpoints" / f"dino_wm_{env}.pth.tar"
