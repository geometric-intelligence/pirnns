"""Execution must not silently create run artifacts in a fresh local checkout."""
import pytest
from learning_dynamics import paths


def test_unconfigured_storage_fails_without_creating_local_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'PROJECT_ROOT', tmp_path)
    monkeypatch.delenv('LEARNING_DYNAMICS_RUNS', raising=False)
    with pytest.raises(RuntimeError, match='not configured'):
        paths.require_runs_root()
    assert not (tmp_path / 'runs').exists()


def test_existing_directory_without_link_does_not_enable_training(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'PROJECT_ROOT', tmp_path)
    monkeypatch.delenv('LEARNING_DYNAMICS_RUNS', raising=False)
    (tmp_path / 'runs').mkdir()
    with pytest.raises(RuntimeError, match='not configured'):
        paths.require_runs_root()


def test_linked_storage_resolves_existing_target(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'; workspace.mkdir()
    storage = tmp_path / 'data-disk'; storage.mkdir()
    (workspace / 'runs').symlink_to(storage, target_is_directory=True)
    monkeypatch.setattr(paths, 'PROJECT_ROOT', workspace)
    monkeypatch.delenv('LEARNING_DYNAMICS_RUNS', raising=False)
    assert paths.require_runs_root() == storage.resolve()


def test_missing_explicit_storage_is_not_created(tmp_path, monkeypatch):
    destination = tmp_path / 'missing-storage'
    monkeypatch.setenv('LEARNING_DYNAMICS_RUNS', str(destination))
    with pytest.raises(RuntimeError, match='already exist'):
        paths.require_runs_root()
    assert not destination.exists()
