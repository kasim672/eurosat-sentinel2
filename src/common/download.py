"""Small, dependency-free file downloader with integrity checks.

The file is streamed to ``<dest>.part``. When the transfer is complete the byte
count and, if given, the MD5 or SHA-256 checksum are verified and the part file
is renamed atomically to ``dest``. On any mismatch the part file is removed and
``DownloadError`` is raised.

A provenance line (UTC time, URL, destination, size, SHA-256) is appended to the
file named by the environment variable ``DOWNLOAD_LOG`` when it is set. Nothing
is logged by default.
"""
from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path

DEFAULT_USER_AGENT = "curl/8.5.0"
LOG_ENV_VAR = "DOWNLOAD_LOG"
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a download fails or does not match the expected size or checksum."""


def file_digest(path: str | os.PathLike, algorithm: str = "sha256") -> str:
    """Return the hex digest of a file."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _checksum_algorithm(md5: str | None, sha256: str | None) -> tuple[str, str] | None:
    if md5 and sha256:
        raise ValueError("give either md5 or sha256, not both")
    if sha256:
        return "sha256", sha256.lower()
    if md5:
        return "md5", md5.lower()
    return None


def _log_provenance(url: str, dest: Path, size: int, sha256: str) -> None:
    log_path = os.environ.get(LOG_ENV_VAR)
    if not log_path:
        return
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\t".join([stamp, url, str(dest), str(size), sha256]) + "\n")


def download(
    url: str,
    dest: str | os.PathLike,
    *,
    expected_size: int | None = None,
    md5: str | None = None,
    sha256: str | None = None,
    max_bytes: int | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    timeout: float = 60.0,
    overwrite: bool = False,
) -> Path:
    """Download ``url`` to ``dest`` and return the destination path.

    An existing ``dest`` is verified and reused unless ``overwrite`` is True; if
    it fails verification a ``DownloadError`` is raised and the file is kept.
    ``max_bytes`` aborts the transfer as soon as more bytes than allowed arrive
    (and, when the server announces a length, before any data is read).
    """
    algo = _checksum_algorithm(md5, sha256)
    dest = Path(dest)
    if dest.exists() and not overwrite:
        _verify(dest, expected_size, algo)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    sha = hashlib.sha256()
    check = hashlib.new(algo[0]) if algo and algo[0] != "sha256" else None
    size = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
            announced = resp.headers.get("Content-Length")
            if max_bytes is not None and announced and int(announced) > max_bytes:
                raise DownloadError(f"{url}: announced size {announced} exceeds limit {max_bytes}")
            for block in iter(lambda: resp.read(CHUNK), b""):
                size += len(block)
                if max_bytes is not None and size > max_bytes:
                    raise DownloadError(f"{url}: more than {max_bytes} bytes received")
                sha.update(block)
                if check is not None:
                    check.update(block)
                out.write(block)
        if expected_size is not None and size != expected_size:
            raise DownloadError(f"{url}: expected {expected_size} bytes, received {size}")
        if algo:
            got = (check or sha).hexdigest()
            if got != algo[1]:
                raise DownloadError(f"{url}: {algo[0]} mismatch, expected {algo[1]}, got {got}")
        os.replace(part, dest)
    except DownloadError:
        part.unlink(missing_ok=True)
        raise
    except Exception as err:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{url}: {type(err).__name__}: {err}") from err
    _log_provenance(url, dest, size, sha.hexdigest())
    return dest


def _verify(path: Path, expected_size: int | None, algo: tuple[str, str] | None) -> None:
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise DownloadError(f"{path}: expected {expected_size} bytes, found {size}")
    if algo:
        got = file_digest(path, algo[0])
        if got != algo[1]:
            raise DownloadError(f"{path}: {algo[0]} mismatch, expected {algo[1]}, got {got}")
