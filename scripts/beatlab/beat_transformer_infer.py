#!/usr/bin/env python3
"""Small reusable wrapper around the pinned native Beat Transformer inference.

It intentionally imports the repository's existing inference functions so the
model, Spleeter masked-STFT path, feature transform, normalization and decoders
remain native. Input audio is materialized at 44.1 kHz before calling it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch


def materialize_44100(source: Path, output: Path, force_mono_22050: bool = False):
    wave, sr = sf.read(source, dtype="float32", always_2d=True)
    if force_mono_22050:
        wave = wave.mean(axis=1, keepdims=True)
        if sr != 22050:
            wave = soxr.resample(wave, sr, 22050)
        sr = 22050
    if sr != 44100:
        wave = soxr.resample(wave, sr, 44100)
        sr = 44100
    if wave.shape[1] == 1:
        wave = np.repeat(wave, 2, axis=1)
    elif wave.shape[1] > 2:
        wave = wave[:, :2]
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, wave, sr, subtype="PCM_24")
    return output


def run(audio: Path, fold: int, device: str, repo_root: Path, include_specs: bool = False):
    sys.path.insert(0, str(repo_root / "scripts/paper"))
    sys.path.insert(0, str(repo_root / "third-party/Beat-Transformer/code"))
    import run_beat_transformer as native

    native.DEVICE = torch.device(device)
    if native.DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device} requested but PyTorch cannot see CUDA")
    return native.run_beat_transformer(audio, fold, return_specs=include_specs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    beat, downbeat, tempo_logits, tempo = run(args.audio, args.fold, args.device, args.repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        beat_activation=beat,
        downbeat_activation=downbeat,
        tempo_logits=tempo_logits,
        tempo_bpm=tempo,
    )
    print(json.dumps({"frames": len(beat), "tempo_bpm": tempo, "device": args.device}))


if __name__ == "__main__":
    main()
