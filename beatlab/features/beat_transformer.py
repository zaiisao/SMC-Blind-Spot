"""Recording-level Beat Transformer feature cache and coverage inventory."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

NATIVE_SHAPE = (5, 128)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_id(recording_id: str) -> str:
    return recording_id.replace("/", "__")


def _registry_feature(recording):
    path = Path(recording.feature_path) if recording.feature_path else None
    if not path or not path.is_file():
        return None
    try:
        if path.suffix == ".npz":
            key = f"{recording.identity}/track"
            import zipfile

            with zipfile.ZipFile(path) as archive:
                member = key + ".npy"
                if member not in archive.namelist():
                    return None
                # Beat Transformer requires (T,5,128); inspect NPY header only.
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
                if len(shape) != 3 or tuple(shape[1:]) != NATIVE_SHAPE:
                    return None
                return {
                    "path": str(path.resolve()),
                    "member": key,
                    "shape": list(shape),
                    "dtype": str(dtype),
                    "verified": True,
                }
        elif path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r")
        else:
            return None
        if arr.ndim != 3 or arr.shape[1:] != NATIVE_SHAPE:
            return None
        return {
            "path": str(path.resolve()),
            "member": f"{recording.identity}/track" if path.suffix == ".npz" else None,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "verified": True,
        }
    except (OSError, ValueError, KeyError):
        return None


def _normalized_identity(value: str) -> str:
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def resolve_original(recording, roots: list[Path], indexes=None, aliases=None) -> Path | None:
    candidates = []
    if recording.audio_path:
        candidates.append(Path(recording.audio_path))
    if aliases:
        alias = aliases.get(recording.recording_id)
        if alias:
            candidates.append(Path(alias))
    for root in roots:
        if indexes is not None:
            index = indexes.get(root, {})
            path = index.get((recording.dataset_id, _normalized_identity(recording.identity)))
            if path is None:
                path = index.get(
                    (
                        recording.dataset_id,
                        _normalized_identity(recording.recording_id.split("/", 1)[-1]),
                    )
                )
            if path:
                candidates.append(path)
        else:
            for ext in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
                candidates.append(root / recording.dataset_id / f"{recording.identity}{ext}")
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def inventory(records, cache_root: Path, audio_roots: list[Path], aliases=None):
    result = []
    cache_index = {}
    if cache_root.is_dir():
        for meta_path in cache_root.glob("*/demixed.json"):
            try:
                meta = json.loads(meta_path.read_text())
                cache_index[meta["recording_id"]] = (meta_path.with_suffix(".npy"), meta)
            except (OSError, KeyError, json.JSONDecodeError):
                continue
    indexes = {}
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    wanted = {}
    for record in records:
        wanted.setdefault(record.dataset_id, set()).add(record.identity.casefold())
    for root in audio_roots:
        index = {}
        if root.is_dir():
            for dataset, identities in wanted.items():
                directory = root / dataset
                try:
                    for path in directory.iterdir():
                        if path.suffix.lower() in exts and path.stem.casefold() in identities:
                            index[(dataset, _normalized_identity(path.stem))] = path
                except OSError:
                    continue
        indexes[root] = index
    for record in records:
        native = _registry_feature(record)
        cached, indexed_meta = cache_index.get(
            record.recording_id, (cache_root / safe_id(record.recording_id) / "demixed.npy", None)
        )
        cached_meta = cached.with_suffix(".json")
        if cached.is_file() and cached_meta.is_file():
            try:
                meta = indexed_meta or json.loads(cached_meta.read_text())
                arr = np.load(cached, mmap_mode="r")
                if (
                    arr.ndim == 3
                    and arr.shape[1:] == NATIVE_SHAPE
                    and meta.get("feature_sha256") == sha256_file(cached)
                ):
                    native = {
                        "path": str(cached),
                        "member": None,
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "verified": True,
                        "cache": True,
                        "provenance": meta,
                    }
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        original = resolve_original(record, audio_roots, indexes, aliases)
        if native:
            source, source_path = "verified_native_features", native["path"]
        elif original:
            source, source_path = "original_audio_demix", str(original)
        elif record.feature_path and Path(record.feature_path).is_file():
            source, source_path = "beat_this_reconstruction", record.feature_path
        else:
            source, source_path = "unavailable", None
        result.append(
            {
                "recording_id": record.recording_id,
                "dataset_id": record.dataset_id,
                "duration_seconds": None,
                "native_feature": native,
                "original_audio": str(original) if original else None,
                "beat_this_feature": record.feature_path,
                "preferred_source": source,
                "source_path": source_path,
                "downbeat_available": record.downbeat_available,
            }
        )
    return result


def write_inventory(rows, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")


def atomic_save_feature(output: Path, features: np.ndarray, provenance: dict):
    if features.ndim != 3 or features.shape[1:] != NATIVE_SHAPE:
        raise ValueError(f"expected native (frames,5,128) features, got {features.shape}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npy", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.save(tmp, np.asarray(features, dtype=np.float32), allow_pickle=False)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    metadata = dict(provenance)
    metadata["feature_sha256"] = sha256_file(output)
    metadata["shape"] = list(features.shape)
    metadata["dtype"] = "float32"
    metadata["created_unix"] = time.time()
    meta_path = output.with_suffix(".json")
    temporary = meta_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, meta_path)
