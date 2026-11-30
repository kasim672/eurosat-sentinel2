"""Unit tests for the downloader, using file:// URLs and a local HTTP server."""
import hashlib
import http.server
import os
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from common.download import DownloadError, download  # noqa: E402

PAYLOAD = b"satellite" * 1000


@pytest.fixture()
def source(tmp_path):
    path = tmp_path / "source.bin"
    path.write_bytes(PAYLOAD)
    return path.as_uri()


def test_download_checks_size_and_sha256(tmp_path, source):
    dest = download(source, tmp_path / "out" / "a.bin", expected_size=len(PAYLOAD),
                    sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "out" / "a.bin.part").exists()


def test_download_md5_match(tmp_path, source):
    dest = download(source, tmp_path / "a.bin", md5=hashlib.md5(PAYLOAD).hexdigest())
    assert dest.exists()


def test_checksum_mismatch_removes_part_file(tmp_path, source):
    with pytest.raises(DownloadError, match="sha256 mismatch"):
        download(source, tmp_path / "a.bin", sha256="0" * 64)
    assert not (tmp_path / "a.bin").exists()
    assert not (tmp_path / "a.bin.part").exists()


def test_size_mismatch(tmp_path, source):
    with pytest.raises(DownloadError, match="expected 5 bytes"):
        download(source, tmp_path / "a.bin", expected_size=5)
    assert not (tmp_path / "a.bin").exists()


def test_size_cap(tmp_path, source):
    with pytest.raises(DownloadError, match="limit"):
        download(source, tmp_path / "a.bin", max_bytes=100)
    assert not (tmp_path / "a.bin.part").exists()


def test_existing_file_is_verified_not_refetched(tmp_path, source):
    dest = tmp_path / "a.bin"
    dest.write_bytes(b"other")
    with pytest.raises(DownloadError):
        download(source, dest, expected_size=len(PAYLOAD))
    assert dest.read_bytes() == b"other"
    download(source, dest, expected_size=len(PAYLOAD), overwrite=True)
    assert dest.read_bytes() == PAYLOAD


def test_provenance_log_only_when_env_set(tmp_path, source, monkeypatch):
    log = tmp_path / "prov.tsv"
    monkeypatch.delenv("DOWNLOAD_LOG", raising=False)
    download(source, tmp_path / "a.bin")
    assert not log.exists()
    monkeypatch.setenv("DOWNLOAD_LOG", str(log))
    download(source, tmp_path / "b.bin")
    fields = log.read_text().strip().split("\t")
    assert fields[1] == source and fields[3] == str(len(PAYLOAD))
    assert fields[4] == hashlib.sha256(PAYLOAD).hexdigest()


def test_http_server_and_user_agent(tmp_path):
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen["ua"] = self.headers.get("User-Agent")
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            self.wfile.write(PAYLOAD)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/f.bin"
        download(url, tmp_path / "a.bin", expected_size=len(PAYLOAD))
        assert seen["ua"] == "curl/8.5.0"
        with pytest.raises(DownloadError, match="exceeds limit"):
            download(url, tmp_path / "b.bin", max_bytes=10)
    finally:
        server.shutdown()
        server.server_close()
