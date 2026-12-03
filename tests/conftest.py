import pytest

from jarvis.config import Config
from jarvis.memory import MemoryStore
from jarvis.tools import ToolContext, default_registry


@pytest.fixture
def config(tmp_path):
    cfg = Config(data_dir=tmp_path)
    return cfg


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def registry():
    return default_registry()


@pytest.fixture
def ctx(config, store):
    return ToolContext(
        config=config, memory=store, confirm=lambda _p: False, notify=lambda _t: None
    )
