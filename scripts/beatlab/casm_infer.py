#!/usr/bin/env python3
"""Audio-to-logits inference for BeatLab CASM backbones."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CASM = ROOT / "third-party/casm-beat-tracking"
BEATTHIS = CASM / "mirex2026/third_party/beat_this"
sys.path.insert(0, str(BEATTHIS))
sys.path.insert(0, str(CASM / "mirex2026"))
sys.path.insert(0, str(CASM / "casm/src"))

from casm_train import build_model  # noqa: E402 - repository-relative import path is configured above.


def patch_madmom_ragged_candidate_selection():
    """Keep madmom's first-maximum tie rule under NumPy's ragged-array behavior."""
    import madmom.features.downbeats as downbeats

    cls = downbeats.DBNDownBeatTrackingProcessor
    source = inspect.getsource(cls.process)
    old = "best = np.argmax(np.asarray(results)[:, 1])"
    new = "best = max(range(len(results)), key=lambda index: results[index][1])"
    if old not in source:
        raise RuntimeError(
            "madmom DBN process implementation changed; update the compatibility patch"
        )
    namespace = vars(downbeats)
    exec(
        compile(textwrap.dedent(source).replace(old, new), inspect.getsourcefile(cls), "exec"),
        namespace,
    )
    cls.process = namespace["process"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=("mscnn", "tcn"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audio")
    parser.add_argument("--feature-path")
    parser.add_argument("--feature-key")
    parser.add_argument("--output", required=True)
    parser.add_argument("--decoder", choices=("direct", "dbn", "casm"), default="direct")
    parser.add_argument("--hyperparameters", default="{}")
    args = parser.parse_args()
    if bool(args.audio) == bool(args.feature_path):
        parser.error("provide exactly one of --audio or --feature-path")
    if not torch.cuda.is_available():
        raise RuntimeError("CASM inference requires CUDA; CPU fallback is disabled")
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_architecture = checkpoint.get("architecture")
    if checkpoint_architecture is None:
        released_arch = checkpoint.get("hyper_parameters", {}).get("architecture")
        checkpoint_architecture = {"multiscale_cnn": "mscnn", "tcn": "tcn"}.get(released_arch)
    if checkpoint_architecture != args.architecture:
        raise ValueError("checkpoint architecture does not match requested adapter")
    model_hyper = checkpoint.get("model_hyperparameters", {})
    supplied = json.loads(args.hyperparameters)
    model_hyper = supplied.get("model", model_hyper)
    if checkpoint.get("schema") != "beatlab.casm-checkpoint.v1":
        hp = checkpoint.get("hyper_parameters", {})
        if args.architecture == "mscnn":
            dropout = hp.get("dropout", {})
            model_hyper = {
                "spect_dim": int(hp.get("spect_dim", 128)),
                "channels": int(hp.get("multiscale_channels", 128)),
                "n_layers": int(hp.get("multiscale_layers", 8)),
                "kernel_sizes": tuple(hp.get("multiscale_kernel_sizes", (3, 5, 9, 17))),
                "dilation_cycle": tuple(hp.get("multiscale_dilation_cycle", (1, 2, 4, 8))),
                "dropout": float(dropout.get("cnn", 0.2))
                if isinstance(dropout, dict)
                else float(dropout),
                "sum_head": bool(hp.get("sum_head", True)),
            }
            if hp.get("architecture") != "multiscale_cnn":
                raise ValueError("external MSCNN checkpoint architecture metadata does not match")
        else:
            model_hyper = {
                "spect_dim": int(hp.get("spect_dim", 128)),
                "channels": int(hp.get("tcn_channels", 20)),
                "kernel_size": int(hp.get("tcn_kernel_size", 5)),
                "dilations": tuple(
                    hp.get("tcn_dilations", (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024))
                ),
                "dropout": float(hp.get("tcn_dropout", 0.15)),
                "sum_head": bool(hp.get("sum_head", False)),
                "frequency_adapter": hp.get("frequency_adapter", "madmom_74"),
                "original_spect_dim": int(hp.get("original_spect_dim", 74)),
            }
            if hp.get("architecture") != "tcn":
                raise ValueError("external TCN checkpoint architecture metadata does not match")
    model = build_model(args.architecture, model_hyper)
    if checkpoint.get("schema") == "beatlab.casm-checkpoint.v1":
        weights = checkpoint["model_state"]
    else:
        weights = {
            key.removeprefix("model."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()

    if args.feature_path:
        feature_path = Path(args.feature_path)
        if feature_path.suffix == ".npz":
            if not args.feature_key:
                parser.error("NPZ feature input requires --feature-key")
            with np.load(feature_path, allow_pickle=False) as archive:
                spect_array = archive[args.feature_key]
        else:
            spect_array = np.load(feature_path, allow_pickle=False)
        if spect_array.ndim != 2 or spect_array.shape[1] != 128:
            raise ValueError(f"CASM feature must have shape (frames, 128), got {spect_array.shape}")
        spect = torch.as_tensor(spect_array, dtype=torch.float32, device=device)
    else:
        import soundfile as sf
        import soxr
        from beat_this.preprocessing import LogMelSpect

        wave, sr = sf.read(args.audio, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if sr != 22050:
            wave = soxr.resample(wave, in_rate=sr, out_rate=22050)
        spect = LogMelSpect(device=device)(torch.as_tensor(wave, device=device))
    from beat_this.inference import split_predict_aggregate

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        prediction = split_predict_aggregate(
            spect, chunk_size=1500, border_size=6, overlap_mode="keep_first", model=model
        )
    beat = prediction["beat"].float().cpu().numpy()
    downbeat = prediction["downbeat"].float().cpu().numpy()
    if args.decoder == "direct":
        from beat_this.model.postprocessor import Postprocessor

        beats, downbeats = Postprocessor(type="minimal", fps=50)(
            torch.from_numpy(beat), torch.from_numpy(downbeat)
        )
        beats, downbeats = np.asarray(beats), np.asarray(downbeats)
    elif args.decoder == "dbn":
        patch_madmom_ragged_candidate_selection()
        from beat_this.model.postprocessor import Postprocessor

        beats, downbeats = Postprocessor(type="dbn", fps=50)(
            torch.from_numpy(beat), torch.from_numpy(downbeat)
        )
        beats, downbeats = np.asarray(beats), np.asarray(downbeats)
    else:
        from casm_beat_tracking.processors import CASMDownBeatTrackingProcessor

        events = CASMDownBeatTrackingProcessor(input_type="logits", fps=50)(
            np.column_stack((beat, downbeat))
        )
        beats = events[:, 0]
        downbeats = events[events[:, 1] == 1, 0]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        beat_logits=beat,
        downbeat_logits=downbeat,
        beat_times=np.asarray(beats),
        downbeat_times=np.asarray(downbeats),
        fps=np.asarray(50.0),
        architecture=np.asarray(args.architecture),
        decoder=np.asarray(args.decoder),
    )
    print(
        json.dumps(
            {
                "architecture": args.architecture,
                "decoder": args.decoder,
                "frames": len(beat),
                "beats": len(beats),
                "downbeats": len(downbeats),
                "device": str(device),
            }
        )
    )


if __name__ == "__main__":
    main()
