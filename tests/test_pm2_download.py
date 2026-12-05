"""Public release transfer must preserve bytes across an interrupted HTTP range."""
import io
import runpy
import time
import urllib.request
from pathlib import Path

import pytest

download = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "fetch_pm2_dev.py"))["download"]


class RangeResponse(io.BytesIO):
    status = 206

    def __init__(self, data, content_range):
        super().__init__(data)
        self.headers = {"Content-Range": content_range}


def test_resume_at_last_written_byte(tmp_path, monkeypatch):
    responses = [
        ("bytes=0-5", RangeResponse(b"ab", "bytes 0-5/6")),
        ("bytes=2-5", RangeResponse(b"cdef", "bytes 2-5/6")),
    ]

    def open_range(request, timeout):
        expected, response = responses.pop(0)
        assert request.get_header("Range") == expected
        return response

    monkeypatch.setattr(urllib.request, "urlopen", open_range)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    path = tmp_path / "asset.zip"
    download("https://example.org/asset", path, 6)
    assert path.read_bytes() == b"abcdef"
    assert not responses


def test_reject_wrong_http_offset(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: RangeResponse(b"bad", "bytes 1-3/4"))
    with pytest.raises(ValueError, match="Content-Range"):
        download("https://example.org/asset", tmp_path / "asset.zip", 4)
