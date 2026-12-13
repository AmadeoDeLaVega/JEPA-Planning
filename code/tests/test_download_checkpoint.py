"""Verify checkpoint integrity and cleanup using an in-memory HTTP response."""

import hashlib
import io
from unittest.mock import Mock

import pytest

from scripts import download_checkpoint as checkpoints


@pytest.fixture
def release(monkeypatch):
    payload = b"known model weights"
    monkeypatch.setitem(checkpoints.CHECKPOINTS, "test",
                        ("https://example.org/model", hashlib.sha256(payload).hexdigest(), len(payload)))
    request = Mock(return_value=io.BytesIO(payload))
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", request)
    return payload, request


def test_hash_covers_bytes_after_first_block(tmp_path):
    path = tmp_path / "model"
    payload = b"x" * (1024 * 1024) + b"last"
    path.write_bytes(payload)
    assert checkpoints.sha256(path) == hashlib.sha256(payload).hexdigest()


def test_installs_once_and_skips_verified_file(tmp_path, release):
    payload, request = release
    path = tmp_path / "weights" / "model"
    checkpoints.download("test", path)
    assert path.read_bytes() == payload
    assert not path.with_suffix(".partial").exists()
    checkpoints.download("test", path)
    request.assert_called_once()


def test_existing_mismatched_file_is_preserved(tmp_path, release):
    path = tmp_path / "model"
    path.write_bytes(b"unrelated")
    with pytest.raises(RuntimeError, match="Refusing to replace"):
        checkpoints.download("test", path)
    assert path.read_bytes() == b"unrelated"
    release[1].assert_not_called()


@pytest.mark.parametrize("truncated", [True, False])
def test_rejects_short_and_same_length_corrupt_responses(tmp_path, release, truncated):
    payload, request = release
    request.return_value = io.BytesIO(payload[:-1] if truncated else b"x" * len(payload))
    with pytest.raises(RuntimeError, match="verification failed"):
        checkpoints.download("test", tmp_path / "model")
    assert list(tmp_path.iterdir()) == []


def test_interruption_removes_partial_download(tmp_path, release):
    _, request = release

    class BrokenStream(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise ConnectionError("interrupted")
            return super().read(size)

    request.return_value = BrokenStream(b"first bytes")
    with pytest.raises(ConnectionError, match="interrupted"):
        checkpoints.download("test", tmp_path / "model")
    assert list(tmp_path.iterdir()) == []
