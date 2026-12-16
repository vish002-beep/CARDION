"""Hashing utilities.

Two distinct jobs:

* ``sha256_file`` - per-file content hash, stored in the manifest so a
  recording can be proven unchanged.
* ``tree_signature`` - an aggregate signature of an entire directory tree,
  used to prove that the dataset was not modified by a pipeline run.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

_CHUNK = 1 << 20


def sha256_file(path: Path, chunk_size: int = _CHUNK) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tree_signature(root: Path, include_content: bool = True) -> dict:
    """Compute a deterministic signature over every file below ``root``.

    The signature covers relative path, size and (optionally) content hash.
    Directories are counted but not hashed.
    """
    root = Path(root)
    files: list[tuple[str, int, str]] = []
    n_dirs = 0
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        n_dirs += len(dirnames)
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            try:
                size = full.stat().st_size
            except OSError:
                size = -1
            content = sha256_file(full) if include_content and size > 0 else ""
            files.append((rel, size, content))
            total_bytes += max(size, 0)

    files.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for rel, size, content in files:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(content.encode("ascii"))
        digest.update(b"\n")

    return {
        "root": str(root),
        "n_files": len(files),
        "n_dirs": n_dirs,
        "total_bytes": total_bytes,
        "include_content": include_content,
        "digest": digest.hexdigest(),
    }


def digest_pairs(pairs: list[tuple[str, str]]) -> str:
    """Hash a sorted list of ``(key, value)`` pairs."""
    digest = hashlib.sha256()
    for key, value in sorted(pairs):
        digest.update(key.encode("utf-8"))
        digest.update(b"=")
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
