#!/usr/bin/env python3
"""Run a pinned native-family checkpoint on one Beat This feature recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional


def load_feature(path: Path, recording_id: str) -> np.ndarray:
    if path.suffix == ".npz":
        member = f"{recording_id.split('/', 1)[1]}/track"
        with np.load(path, allow_pickle=False) as archive:
            if member not in archive:
                raise KeyError(f"feature archive {path} has no member {member}")
            feature = archive[member]
    else:
        feature = np.load(path, allow_pickle=False)
    if feature.ndim != 2 or feature.shape[1] != 128:
        raise ValueError(f"expected a (frames, 128) feature array, got {feature.shape}")
    return np.asarray(feature, dtype=np.float32)


def verify_configuration(checkpoint: dict, configured: dict) -> None:
    saved = checkpoint.get("hyper_parameters", {})
    for key in ("spect_dim", "fps", "transformer_dim", "n_layers", "sum_head"):
        if key in configured and key in saved and configured[key] != saved[key]:
            raise ValueError(
                f"configured {key}={configured[key]!r} conflicts with checkpoint {key}={saved[key]!r}"
            )


def minimal_decode(
    beat: torch.Tensor, downbeat: torch.Tensor, fps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the pinned Beat This minimal peak and downbeat alignment rule."""
    results = []
    for activation in (beat, downbeat):
        peaks = (
            activation.masked_fill(
                activation != functional.max_pool1d(activation[None, None, :], 7, 1, 3)[0, 0],
                -1000,
            )
            > 0
        )
        frames = torch.nonzero(peaks, as_tuple=False).flatten().cpu().numpy().astype(float)
        deduplicated: list[float] = []
        for frame in frames:
            if deduplicated and frame - deduplicated[-1] <= 1:
                deduplicated[-1] = (deduplicated[-1] + frame) / 2
            else:
                deduplicated.append(float(frame))
        results.append(np.asarray(deduplicated, dtype=float) / fps)
    beats, downbeats = results
    if len(beats):
        downbeats = np.asarray([beats[np.argmin(np.abs(beats - time))] for time in downbeats])
    return beats, np.unique(downbeats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=("beat_this", "explore_this", "alignbeat"), required=True
    )
    parser.add_argument("--feature-path", type=Path, required=True)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decoder", choices=("minimal", "dbn", "native"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hyperparameters", default="{}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"inference checkpoint missing: {args.checkpoint}")
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("native BeatLab inference requires an explicitly visible CUDA device")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    verify_configuration(checkpoint, json.loads(args.hyperparameters))
    torch.serialization.add_safe_globals([type(Path())])
    spect = torch.as_tensor(load_feature(args.feature_path, args.recording_id), device=device)
    raw: dict[str, np.ndarray]

    if args.model == "beat_this":
        from beat_this.inference import Spect2Frames
        from beat_this.model.postprocessor import Postprocessor

        model = Spect2Frames(str(args.checkpoint), device=str(device), float16=False)
        beat, downbeat = model(spect)
        beats, downbeats = Postprocessor(type=args.decoder, fps=50)(beat, downbeat)
        raw = {"beat": beat.cpu().numpy(), "downbeat": downbeat.cpu().numpy()}
    elif args.model == "explore_this":
        if args.decoder == "native":
            raise ValueError("Explore This uses the minimal or DBN frame decoder")
        from explore_this.inference import load_model, split_predict_aggregate

        model = load_model(str(args.checkpoint), device=device)
        with torch.inference_mode():
            prediction = split_predict_aggregate(
                spect, chunk_size=1500, overlap_mode="keep_first", model=model
            )
        beat = prediction.beat_activation.float()
        downbeat = prediction.downbeat_activation.float()
        if args.decoder == "minimal":
            beats, downbeats = minimal_decode(beat, downbeat, 50)
        else:
            from madmom.features.downbeats import DBNDownBeatTrackingProcessor

            beat_probability = beat.double().sigmoid().cpu().numpy()
            downbeat_probability = downbeat.double().sigmoid().cpu().numpy()
            epsilon = 1e-5
            beat_probability = beat_probability * (1 - epsilon) + epsilon / 2
            downbeat_probability = downbeat_probability * (1 - epsilon) + epsilon / 2
            events = DBNDownBeatTrackingProcessor(
                beats_per_bar=[3, 4],
                min_bpm=55.0,
                max_bpm=215.0,
                fps=50,
                transition_lambda=100,
            )(
                np.column_stack(
                    (
                        np.maximum(beat_probability - downbeat_probability, epsilon / 2),
                        downbeat_probability,
                    )
                )
            )
            beats = events[:, 0]
            downbeats = events[events[:, 1] == 1, 0]
        raw = {"beat": beat.cpu().numpy(), "downbeat": downbeat.cpu().numpy()}
    else:
        if args.decoder != "native":
            raise ValueError("AlignBeat only supports its checkpoint-configured native decoder")
        from alignbeat.integration.subset import subset_predict_piece
        from beat_this.model.pl_module import PLBeatThis

        module = PLBeatThis.load_from_checkpoint(
            str(args.checkpoint), map_location=device, weights_only=False
        )
        module.eval()
        with torch.inference_mode():
            beats, downbeats = subset_predict_piece(
                module.model,
                module.subset_criterion,
                {"spect": spect.unsqueeze(0)},
                1500,
                module.fps,
                **module.decode_kwargs,
            )
        beats, downbeats = beats[0], downbeats[0]
        raw = {}

    result = {
        "recording_id": args.recording_id,
        "status": "ok",
        "beat_times_seconds": np.asarray(beats, dtype=float).tolist(),
        "downbeat_times_seconds": np.asarray(downbeats, dtype=float).tolist(),
        "supported_outputs": ["beat", "downbeat"],
        "decoder": args.decoder,
        "native_fps": 50.0,
        "raw_activations": {key: value.astype(float).tolist() for key, value in raw.items()},
        "device": str(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
