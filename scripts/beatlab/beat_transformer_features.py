#!/usr/bin/env python3
"""Inventory, reconstruct and demix one recording at a time for Beat Transformer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEATURE_PIPELINE_VERSION = "beatlab.bt-demix.v2"
sys.path.insert(0, str(ROOT))
from beatlab.datasets.registry import read_registry  # noqa: E402 - repository-relative import path is configured above.
from beatlab.features.beat_transformer import (  # noqa: E402 - repository-relative import path is configured above.
    atomic_save_feature,
    inventory,
    safe_id,
    write_inventory,
)


def _native_extract(audio: Path):
    sys.path.insert(0, str(ROOT / "scripts/paper"))
    sys.path.insert(0, str(ROOT / "third-party/Beat-Transformer/code"))
    from run_beat_transformer import audio_to_demixed_mel

    return audio_to_demixed_mel(audio)


def _archive_member_identity(archive_path: Path, member_key: str):
    import zipfile

    stat = archive_path.stat()
    with zipfile.ZipFile(archive_path) as archive:
        member = member_key + ".npy"
        info = archive.getinfo(member)
        central_dir = archive.start_dir
        member_hash = hashlib.sha256()
        with archive.open(member) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                member_hash.update(chunk)
        return {
            "archive": str(archive_path.resolve()),
            "archive_size": stat.st_size,
            "archive_mtime_ns": stat.st_mtime_ns,
            "archive_central_directory_offset": central_dir,
            "member": member_key,
            "member_crc32": f"{info.CRC:08x}",
            "member_size": info.file_size,
            "member_sha256": member_hash.hexdigest(),
        }


def _pipeline_implementation_identity():
    from beatlab.features.beat_transformer import sha256_file

    paths = (
        Path(__file__).resolve(),
        ROOT / "scripts/beatlab/reconstruct_beat_this.py",
        ROOT / "scripts/beatlab/beat_transformer_infer.py",
        ROOT / "scripts/paper/run_beat_transformer.py",
    )
    fingerprints = {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}
    return hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _spleeter_weights_fingerprint(cache_root: Path):
    cache_root.mkdir(parents=True, exist_ok=True)
    import tensorflow as tf
    from spleeter.model.provider import ModelProvider

    model_dir = ModelProvider.default().get("5stems")
    latest = tf.train.latest_checkpoint(model_dir)
    if not latest:
        raise FileNotFoundError(f"Spleeter 5-stem checkpoint missing in {model_dir}")
    files = sorted(Path(model_dir).glob(Path(latest).name + ".*"))
    files = [p for p in files if p.is_file()]
    signature = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in files]
    sidecar = cache_root / ".spleeter-weights.json"
    if sidecar.is_file():
        try:
            cached = json.loads(sidecar.read_text())
            if cached.get("signature") == signature:
                return cached["fingerprint"]
        except (OSError, KeyError, json.JSONDecodeError):
            pass
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if not hashes:
        raise FileNotFoundError(f"Spleeter checkpoint shards missing for {latest}")
    fingerprint = {
        "model_dir": str(model_dir),
        "checkpoint_prefix": latest,
        "weight_sha256": hashes,
    }
    sidecar.write_text(
        json.dumps({"signature": signature, "fingerprint": fingerprint}, sort_keys=True, indent=2)
        + "\n"
    )
    return fingerprint


def _reconstruct(record, output: Path, args):
    started = time.monotonic()
    sys.path.insert(0, str(ROOT / "scripts/beatlab"))
    from reconstruct_beat_this import reconstruct

    path = Path(record.feature_path)
    key = f"{record.identity}/track"
    import zipfile

    with zipfile.ZipFile(path) as archive:
        logged = np.load(archive.open(key + ".npy"), allow_pickle=False)
    wav = reconstruct(
        logged,
        seed=args.reconstruction_seed,
        gl_iterations=args.gl_iterations,
        mel_iterations=args.mel_iterations,
        device=args.device,
    )
    import soundfile as sf

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".wav", delete=False) as f:
        tmp = Path(f.name)
    try:
        sf.write(tmp, wav, 22050, subtype="PCM_24")
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "source": "beat_this_spectrogram_reconstruction",
        "beat_this_archive": str(path),
        "spectrogram_identity": _archive_member_identity(path, key),
        "member": key,
        "reconstruction": {
            "seed": args.reconstruction_seed,
            "griffin_lim_iterations": args.gl_iterations,
            "mel_inverse_iterations": args.mel_iterations,
            "sample_rate": 22050,
            "device": args.device,
        },
        "reconstruction_seconds": time.monotonic() - started,
    }


def process_one(record, cache_root: Path, args):
    path = Path(record.feature_path) if record.feature_path else None
    out = cache_root / safe_id(record.recording_id) / "demixed.npy"
    meta = out.with_suffix(".json")
    source = args.source
    original = Path(record.audio_path) if record.audio_path else None
    if original is None and args.audio_root:
        from beatlab.features.beat_transformer import resolve_original

        original = resolve_original(record, args.audio_root, aliases=args.audio_aliases)
    if source == "auto":
        source = "original" if original and original.is_file() else "reconstructed"
    provenance = {
        "recording_id": record.recording_id,
        "source": source,
        "pipeline_version": FEATURE_PIPELINE_VERSION,
        "beat_transformer_revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD:third-party/Beat-Transformer"], text=True
        ).strip(),
        "spleeter_weights": _spleeter_weights_fingerprint(cache_root),
        "preprocessing": {
            "sample_rate": 44100,
            "channels": 2,
            "n_fft": 4096,
            "hop_length": 1024,
            "mel_bins": 128,
            "f_min": 30,
            "f_max": 11000,
            "power": 2,
            "stem_order": ["vocals", "piano", "drums", "bass", "other"],
            "implementation_revision": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            "implementation_sha256": _pipeline_implementation_identity(),
            "dependency_versions": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "librosa", "spleeter", "tensorflow")
            },
        },
    }
    if source == "reconstructed":
        if not path or not path.is_file():
            raise FileNotFoundError(
                f"Beat This spectrogram archive missing for {record.recording_id}: {path}"
            )
        provenance["spectrogram_identity"] = _archive_member_identity(
            path, f"{record.identity}/track"
        )
        provenance["reconstruction"] = {
            "seed": args.reconstruction_seed,
            "griffin_lim_iterations": args.gl_iterations,
            "mel_inverse_iterations": args.mel_iterations,
            "sample_rate": 22050,
            "implementation_revision": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
        }
    else:
        if not original or not original.is_file():
            raise FileNotFoundError(f"original audio missing for {record.recording_id}")
        provenance["audio_path"] = str(original.resolve())
        provenance["audio_sha256"] = hashlib.sha256(original.read_bytes()).hexdigest()
    profile = (
        "production"
        if (source == "original" or (args.gl_iterations == 64 and args.mel_iterations == 80))
        else "smoke"
    )
    identity_payload = {
        k: provenance[k]
        for k in (
            "pipeline_version",
            "source",
            "audio_sha256",
            "spectrogram_identity",
            "reconstruction",
            "preprocessing",
            "spleeter_weights",
            "beat_transformer_revision",
        )
        if k in provenance
    }
    identity_payload["profile"] = profile
    cache_identity = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    provenance["cache_identity"] = cache_identity
    provenance["cache_profile"] = profile
    old_meta = json.loads(meta.read_text()) if meta.is_file() else {}
    if (
        out.is_file()
        and not args.force
        and old_meta.get("cache_identity") == cache_identity
        and old_meta.get("feature_sha256") == hashlib.sha256(out.read_bytes()).hexdigest()
    ):
        print(
            json.dumps(
                {
                    "recording_id": record.recording_id,
                    "status": "cached",
                    "cache_identity": cache_identity,
                    "path": str(out),
                }
            )
        )
        return
    start = time.monotonic()
    reconstruction_seconds = 0.0
    if source == "original":
        if not original or not original.is_file():
            raise FileNotFoundError(
                f"original audio missing for {record.recording_id}: {record.audio_path}"
            )
        features = _native_extract(original)
    elif source == "reconstructed":
        recon = cache_root / safe_id(record.recording_id) / "reconstructed.wav"
        provenance.update(_reconstruct(record, recon, args))
        reconstruction_seconds = provenance["reconstruction_seconds"]
        provenance["audio_path"] = str(recon)
        provenance["audio_sha256"] = __import__("hashlib").sha256(recon.read_bytes()).hexdigest()
        features = _native_extract(recon)
    else:
        raise ValueError("source must be auto, original or reconstructed")
    provenance["elapsed_seconds"] = time.monotonic() - start
    provenance["reconstruction_seconds"] = reconstruction_seconds
    provenance["demixing_seconds"] = provenance["elapsed_seconds"] - reconstruction_seconds
    provenance["device"] = args.device
    provenance["feature_cache_schema"] = "beatlab.beat-transformer-demix.v1"
    atomic_save_feature(out, features, provenance)
    print(
        json.dumps(
            {
                "recording_id": record.recording_id,
                "status": "created",
                "shape": list(features.shape),
                "elapsed_seconds": provenance["elapsed_seconds"],
                "path": str(out),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inventory", "process"))
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path)
    parser.add_argument("--audio-root", type=Path, action="append", default=[])
    parser.add_argument(
        "--audio-manifest",
        type=Path,
        default=ROOT / "experiments/beatlab/beat_this_bt_reconstruction_v1/recordings.json",
    )
    parser.add_argument("--recording-id")
    parser.add_argument("--source", choices=("auto", "original", "reconstructed"), default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reconstruction-seed", type=int, default=1729)
    parser.add_argument("--gl-iterations", type=int, default=64)
    parser.add_argument("--mel-iterations", type=int, default=80)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    records = read_registry(args.registry)
    aliases = {}
    if args.audio_manifest.is_file():
        frozen = json.loads(args.audio_manifest.read_text())
        aliases = {
            row["recording_id"]: row["audio_path"]
            for row in frozen.get("recordings", [])
            if row.get("audio_path") and Path(row["audio_path"]).is_file()
        }
    if args.command == "inventory":
        rows = inventory(records, args.cache_root, args.audio_root, aliases)
        if args.inventory_output:
            write_inventory(rows, args.inventory_output)
        print(
            json.dumps(
                {
                    "eligible": len(rows),
                    "sources": {
                        s: sum(r["preferred_source"] == s for r in rows)
                        for s in sorted({r["preferred_source"] for r in rows})
                    },
                    "inventory_output": str(args.inventory_output)
                    if args.inventory_output
                    else None,
                },
                indent=2,
            )
        )
        return
    if not args.recording_id:
        parser.error("process requires --recording-id")
    by_id = {r.recording_id: r for r in records}
    if args.recording_id not in by_id:
        raise KeyError(f"unknown registry recording: {args.recording_id}")
    record = by_id[args.recording_id]
    if record.recording_id in aliases and not record.audio_path:
        from dataclasses import replace

        record = replace(record, audio_path=aliases[record.recording_id])
    args.audio_aliases = aliases
    process_one(record, args.cache_root, args)


if __name__ == "__main__":
    main()
