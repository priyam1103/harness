import pytest


@pytest.fixture(autouse=True)
def threads_in_tmp(tmp_path, monkeypatch):
    """Each test gets its own empty thread store, outside the project's .harness/ folder."""
    monkeypatch.setattr("harness.store.THREADS_ROOT", tmp_path / "threads")
    monkeypatch.setattr("harness.store._current", None)


@pytest.fixture(autouse=True)
def registry_snapshot():
    """Tools a test registers don't leak into the next test."""
    from harness.registry import REGISTRY
    saved = dict(REGISTRY.specs)
    yield
    REGISTRY.specs = saved


@pytest.fixture(autouse=True)
def terminal_prompts():
    """A test that starts an Engine switches prompts to the UI; switch them back afterwards."""
    from harness import interaction
    saved = interaction.BACKEND
    yield
    interaction.set_backend(saved)
