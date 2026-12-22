#!/usr/bin/env python3
"""Invert pinned Beat This LogMelSpect archives with matching torchaudio conventions.

The source mel values are magnitude (power=1), not power spectra. Mel inversion
uses the exact Slaney-scale, unnormalized torchaudio filter bank, followed by
nonnegative least squares iterations and deterministic Griffin-Lim.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 22050
N_FFT = 1024
HOP = 441
N_MELS = 128
F_MIN, F_MAX = 30.0, 11000.0
LOG_MULTIPLIER = 1000.0


def _transforms(device: torch.device):
    spec = torchaudio.transforms.Spectrogram(
        n_fft=N_FFT,
        win_length=N_FFT,
        hop_length=HOP,
        window_fn=torch.hann_window,
        power=None,
        normalized="frame_length",
        center=True,
        pad_mode="reflect",
    ).to(device)
    mel = torchaudio.transforms.MelScale(
        n_mels=N_MELS,
        sample_rate=SR,
        f_min=F_MIN,
        f_max=F_MAX,
        n_stft=N_FFT // 2 + 1,
        norm=None,
        mel_scale="slaney",
    ).to(device)
    return spec, mel


def _nnls_mel_inverse(target: torch.Tensor, fb: torch.Tensor, iterations: int) -> torch.Tensor:
    """Multiplicative nonnegative least-squares approximation: target = fb @ mag."""
    # torchaudio MelScale stores [n_mels, n_stft].
    matrix = fb.T.to(dtype=target.dtype)
    numerator = matrix.T @ target
    gram = matrix.T @ matrix
    estimate = numerator.clamp_min(1e-10)
    for _ in range(iterations):
        estimate *= numerator.clamp_min(1e-10) / (gram @ estimate).clamp_min(1e-10)
    return estimate.clamp_min(0)


def reconstruct(
    log_mel: np.ndarray,
    seed: int = 1729,
    gl_iterations: int = 64,
    mel_iterations: int = 80,
    device: str = "cpu",
) -> np.ndarray:
    dev = torch.device(device)
    spec_transform, mel_transform = _transforms(dev)
    logged = torch.as_tensor(np.asarray(log_mel, dtype=np.float32), device=dev)
    if logged.ndim != 2 or logged.shape[-1] != N_MELS:
        raise ValueError(f"expected (frames, {N_MELS}) log-mel array, got {tuple(logged.shape)}")
    target_mel = torch.expm1(logged).clamp_min(0) / LOG_MULTIPLIER
    target_mel = target_mel.T.contiguous()
    magnitude = _nnls_mel_inverse(target_mel, mel_transform.fb, mel_iterations)
    generator = torch.Generator(device=dev).manual_seed(seed)
    phase = torch.rand(magnitude.shape, generator=generator, device=dev) * (2 * torch.pi)
    complex_spec = torch.polar(magnitude, phase)
    window = torch.hann_window(N_FFT, device=dev)
    # Invert normalized STFT, using the same centered reflect-padded analysis.
    for _ in range(gl_iterations):
        wav = torch.istft(
            complex_spec * (N_FFT**0.5),
            n_fft=N_FFT,
            hop_length=HOP,
            win_length=N_FFT,
            window=window,
            center=True,
            normalized=False,
            length=max(1, (logged.shape[0] - 1) * HOP),
        )
        rebuilt = spec_transform(wav)
        unit = rebuilt / rebuilt.abs().clamp_min(1e-10)
        complex_spec = magnitude * unit
    wav = torch.istft(
        complex_spec * (N_FFT**0.5),
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=window,
        center=True,
        normalized=False,
        length=max(1, (logged.shape[0] - 1) * HOP),
    )
    return wav.detach().cpu().numpy().astype(np.float32)


def roundtrip_error(
    reference: np.ndarray, waveform: np.ndarray, device: str = "cpu"
) -> dict[str, float]:
    dev = torch.device(device)
    _, mel = _transforms(dev)
    analysis = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=N_FFT,
        win_length=N_FFT,
        hop_length=HOP,
        f_min=F_MIN,
        f_max=F_MAX,
        n_mels=N_MELS,
        mel_scale="slaney",
        normalized="frame_length",
        power=1,
    ).to(dev)
    with torch.no_grad():
        encoded = torch.log1p(LOG_MULTIPLIER * analysis(torch.as_tensor(waveform, device=dev))).T
        ref = torch.as_tensor(reference, dtype=encoded.dtype, device=dev)
        frames = min(encoded.shape[0], ref.shape[0])
        delta = encoded[:frames] - ref[:frames]
        return {
            "frames_compared": int(frames),
            "logmel_mae": float(delta.abs().mean()),
            "logmel_rmse": float(delta.square().mean().sqrt()),
            "logmel_max_abs": float(delta.abs().max()),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("recording_id", help="archive key prefix, e.g. trackname/track")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--gl-iterations", type=int, default=64)
    parser.add_argument("--mel-iterations", type=int, default=80)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with np.load(args.archive) as archive:
        logged = archive[args.recording_id]
    wave = reconstruct(logged, args.seed, args.gl_iterations, args.mel_iterations, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wave, SR, subtype="PCM_24")
    print(roundtrip_error(logged, wave, args.device))


if __name__ == "__main__":
    main()
