#!/usr/bin/env python3
"""Inventory, reconstruct and demix one recording at a time for Beat Transformer."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from beatlab.datasets.registry import read_registry
from beatlab.features.beat_transformer import EXCLUDED_DATASETS, atomic_save_feature, inventory, safe_id, write_inventory


def _native_extract(audio: Path):
    sys.path.insert(0, str(ROOT / "scripts/paper"))
    sys.path.insert(0, str(ROOT / "third-party/Beat-Transformer/code"))
    from run_beat_transformer import audio_to_demixed_mel
    return audio_to_demixed_mel(audio)


def _reconstruct(record, output: Path, args):
    sys.path.insert(0, str(ROOT / "scripts/beatlab"))
    from reconstruct_beat_this import reconstruct
    path = Path(record.feature_path)
    key = f"{record.identity}/track"
    prepared = output.with_name("reconstructed_mel.npy")
    if prepared.is_file():
        logged = np.load(prepared, mmap_mode="r", allow_pickle=False)
    else:
        import zipfile
        with zipfile.ZipFile(path) as archive:
            logged = np.load(archive.open(key + ".npy"), allow_pickle=False)
    wav = reconstruct(logged, seed=args.reconstruction_seed, gl_iterations=args.gl_iterations,
                      mel_iterations=args.mel_iterations, device=args.device)
    import soundfile as sf
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".wav", delete=False) as f: tmp=Path(f.name)
    try:
        sf.write(tmp, wav, 22050, subtype="PCM_24")
        os.replace(tmp, output)
    finally: tmp.unlink(missing_ok=True)
    return {"source": "beat_this_spectrogram_reconstruction", "beat_this_archive": str(path),
            "beat_this_archive_sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            "member": key, "reconstruction": {"seed": args.reconstruction_seed, "griffin_lim_iterations": args.gl_iterations,
            "mel_inverse_iterations": args.mel_iterations, "sample_rate": 22050, "device": args.device}}


def process_one(record, cache_root: Path, args):
    if record.dataset_id in EXCLUDED_DATASETS:
        raise ValueError(f"SMC and GTZAN are excluded from controlled feature generation: {record.recording_id}")
    out = cache_root / safe_id(record.recording_id) / "demixed.npy"
    meta = out.with_suffix(".json")
    if out.is_file() and meta.is_file() and not args.force:
        try:
            old = json.loads(meta.read_text())
            arr = np.load(out, mmap_mode="r", allow_pickle=False)
            digest = __import__("hashlib").sha256(out.read_bytes()).hexdigest()
            if arr.ndim == 3 and arr.shape[1:] == (5, 128) and old.get("feature_sha256") == digest:
                print(json.dumps({"recording_id": record.recording_id, "status": "cached", "path": str(out)})); return
        except Exception:
            pass
    source = args.source
    original = Path(record.audio_path) if record.audio_path else None
    if original is None and args.audio_root:
        from beatlab.features.beat_transformer import resolve_original
        original = resolve_original(record, args.audio_root)
    if source == "auto":
        source = "original" if original and original.is_file() else "reconstructed"
    provenance = {"recording_id": record.recording_id, "source": source,
                  "beat_transformer_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD:third-party/Beat-Transformer"], text=True).strip(),
                  "spleeter_model": "/home/sogang/mnt/db_2/anaconda3/envs/analyze-smc/lib/python3.10/site-packages/spleeter/resources/5stems.json",
                  "spleeter_model_sha256": None,
                  "preprocessing": {"sample_rate": 44100, "channels": 2, "n_fft": 4096, "hop_length": 1024,
                                    "mel_bins": 128, "f_min": 30, "f_max": 11000, "power": 2,
                                    "stem_order": ["vocals", "piano", "drums", "bass", "other"]}}
    start = time.monotonic()
    if source == "original":
        if not original or not original.is_file(): raise FileNotFoundError(f"original audio missing for {record.recording_id}: {record.audio_path}")
        provenance["audio_path"] = str(original.resolve())
        provenance["audio_sha256"] = __import__("hashlib").sha256(original.read_bytes()).hexdigest()
        features = _native_extract(original)
    elif source == "reconstructed":
        recon = cache_root / safe_id(record.recording_id) / "reconstructed.wav"
        provenance.update(_reconstruct(record, recon, args))
        provenance["audio_path"] = str(recon)
        provenance["audio_sha256"] = __import__("hashlib").sha256(recon.read_bytes()).hexdigest()
        features = _native_extract(recon)
    else:
        raise ValueError("source must be auto, original or reconstructed")
    provenance["elapsed_seconds"] = time.monotonic() - start
    provenance["device"] = args.device
    model_file=Path(provenance["spleeter_model"])
    if model_file.is_file(): provenance["spleeter_model_sha256"] = __import__("hashlib").sha256(model_file.read_bytes()).hexdigest()
    provenance["feature_cache_schema"] = "beatlab.beat-transformer-demix.v1"
    atomic_save_feature(out, features, provenance)
    print(json.dumps({"recording_id": record.recording_id, "status": "created", "shape": list(features.shape),
                      "elapsed_seconds": provenance["elapsed_seconds"], "path": str(out)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inventory", "process"))
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path)
    parser.add_argument("--audio-root", type=Path, action="append", default=[])
    parser.add_argument("--recording-id")
    parser.add_argument("--source", choices=("auto", "original", "reconstructed"), default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reconstruction-seed", type=int, default=1729)
    parser.add_argument("--gl-iterations", type=int, default=64)
    parser.add_argument("--mel-iterations", type=int, default=80)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    records = read_registry(args.registry)
    if args.command == "inventory":
        rows = inventory(records, args.cache_root, args.audio_root)
        if args.inventory_output: write_inventory(rows, args.inventory_output)
        print(json.dumps({"eligible": len(rows), "sources": {s: sum(r["preferred_source"] == s for r in rows) for s in sorted({r["preferred_source"] for r in rows})},
                          "inventory_output": str(args.inventory_output) if args.inventory_output else None}, indent=2))
        return
    if not args.recording_id: parser.error("process requires --recording-id")
    by_id = {r.recording_id: r for r in records}
    if args.recording_id not in by_id: raise KeyError(f"unknown registry recording: {args.recording_id}")
    process_one(by_id[args.recording_id], args.cache_root, args)


if __name__ == "__main__": main()
