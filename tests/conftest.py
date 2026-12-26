import pytest


@pytest.fixture(autouse=True)
def checkpoints_in_tmp(tmp_path, monkeypatch):
    """Keep test checkpoints out of the project's .harness/ folder."""
    monkeypatch.setattr("harness.supervisor.CHECKPOINT_ROOT", tmp_path / "checkpoints")
