import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from cp_measure import examples


def test_load_demo_concurrent_first_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ready = Barrier(2)
    fixture = Path(__file__).resolve().parents[1] / "docs/_static/cpm_demo_v1.npz"

    def download(url, timeout):
        ready.wait(timeout=10)
        return fixture.open("rb")

    monkeypatch.setattr(examples.urllib.request, "urlopen", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(examples.load_demo) for _ in range(2)]
        results = [call.result() for call in calls]
    monkeypatch.setattr(
        examples.urllib.request, "urlopen", lambda *_, **__: pytest.fail("cache miss")
    )
    cached = examples.load_demo()
    for image, masks in results:
        np.testing.assert_array_equal(image, cached[0])
        np.testing.assert_array_equal(masks, cached[1])


def test_load_demo_failed_download_leaves_cache_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    class Interrupted(io.BytesIO):
        def read(self, *args):
            raise OSError("interrupted")

    monkeypatch.setattr(
        examples.urllib.request, "urlopen", lambda *_, **__: Interrupted()
    )
    with pytest.raises(OSError, match="interrupted"):
        examples.load_demo()
    assert not list((tmp_path / ".cache/cp_measure").iterdir())
