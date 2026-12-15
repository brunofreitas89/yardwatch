import shutil
from pathlib import Path

import pytest

from yardwatch.config import save_area

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "config.example.yaml"
YARD = [(0.1, 0.4), (0.9, 0.4), (0.9, 0.95), (0.1, 0.95)]


def make_user_config(dst: Path) -> Path:
    """A user's config: the stock example plus a drawn alarm area 'yard'."""
    shutil.copy(EXAMPLE, dst)
    save_area(dst, "yard", YARD, alarm=True)
    return dst


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Recognition models are never fetched by tests; it then runs without them."""
    from yardwatch import features

    def refuse(model, folder, timeout=0):
        raise OSError(f"{model.name}: no downloads in tests")

    monkeypatch.setattr(features, "fetch", refuse)
