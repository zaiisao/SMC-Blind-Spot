"""Small shared SHA-256 helpers for BeatLab provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object, *, compact: bool = False, allow_nan: bool = True) -> str:
    import json

    options = {"sort_keys": True, "allow_nan": allow_nan}
    if compact:
        options["separators"] = (",", ":")
    return sha256_bytes(json.dumps(value, **options).encode())
