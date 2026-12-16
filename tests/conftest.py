"""Keeps tests away from the running Studio: their own folder for files, and a fresh session each time."""
import os, tempfile
os.environ.setdefault("STUDIO_RUN", tempfile.mkdtemp(prefix="studio-test-"))
import pytest


@pytest.fixture(autouse=True)
def fresh():
    import weather
    from weather import classic
    weather.clear(); classic._windows.clear(); classic._grids.clear(); classic._told.clear(); yield
    weather.clear()


def pytest_collection_modifyitems(config, items):
    """On CI a missing browser or engine is a failure, not something to skip quietly."""
    from pathlib import Path
    if os.environ.get("NEEDS_BROWSER"):
        import playwright  # noqa: F401
        assert (Path(__file__).resolve().parent.parent / "studio" / "static" / "main.js").exists(), "build the page first"
    if os.environ.get("NEEDS_ENGINE"):
        from weather.engine import engine
        assert engine.ready(), "no McIDAS-V build was found"
