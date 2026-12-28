import pytest


@pytest.fixture(autouse=True)
def isolated_files(tmp_path, monkeypatch):
    """Tests must never read or write the real report cache or peer sets."""
    monkeypatch.setenv("FUNDAMENTALS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FUNDAMENTALS_PEER_SETS", str(tmp_path / "peer_sets.json"))
